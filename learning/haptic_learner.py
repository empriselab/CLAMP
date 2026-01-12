import os
import sys
import wandb
import torch
import hydra
import numpy as np
import sklearn.metrics as skm
import matplotlib.pyplot as plt
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf

from tsai.all import cfg, my_setup, TSDatasets, TSDataLoader, TSDataLoaders, TSStandardize, InceptionTime, Learner, Categorize, LabelSmoothingCrossEntropyFlat, accuracy, F1Score, F1_multi
from fastai.callback.all import ShowGraphCallback, EarlyStoppingCallback, SaveModelCallback

from common.util import nan_checker, material_distribution, fix_seed
from util import plot_confusion_matrix, split_by_objects, split_by_materials
from fastai.callback.wandb import WandbCallback

# Register a custom resolver for environment variables
OmegaConf.register_new_resolver("env", lambda key, default="": os.getenv(key, default))

class HapticLearner():
    
    def __init__(self, 
                 dataset_name, 
                 experiment_name, 
                 lr=1e-5, 
                 wd=0, 
                 nf=256, 
                 bs=64, 
                 epochs=100, 
                 threshold_unknown=0.5, 
                 threshold_uncertain=0.2,
                 unseen_objects=False, 
                 encoder_fusion="Early", 
                 seed=1, 
                 modality_remove=None):                                                             # Constructor 
       
        # Empty the cache
        torch.cuda.empty_cache()
        
        wandb.init(project="large-haptic-model",
                   config=cfg,                     # Pass the entire Hydra config
                   reinit=True,
                   resume="never",
                   settings=wandb.Settings(_disable_stats=True)
                   )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.dataset_name = dataset_name
        self.save_path = os.getcwd()
        
        self.lr = lr
        self.wd = wd
        self.bs = bs
        self.nf = nf
        self.epochs = epochs
        self.experiment_name = experiment_name
        self.threshold_unknown = threshold_unknown
        self.threshold_uncertain = threshold_uncertain
        self.unseen_objects = unseen_objects
        self.encoder_fusion = encoder_fusion
        
        self.seed = seed
        fix_seed(seed)
        
        # Initialize the 'epoch' key in wandb summary to 0 if it doesn't exist.
        if wandb.run.summary.get("epoch") is None:
            wandb.run.summary.update({"epoch": 0})

        # Define metrics explicitly
        wandb.define_metric("epoch")  # Tracks "epoch" separately
        wandb.define_metric("*", step_metric="epoch")  # All metrics use "epoch" as ste
        
        run_name = f"{self.experiment_name}_lr_{self.lr}_nf_{self.nf}_bs_{self.bs}"
        wandb.run.name = run_name

    def my_setup(self):                                         # Setup the environment
        
        #run my_setup from tsai
        my_setup()
        
    def load_dataset(self):
        
        """Loads the dataset from an .npz file located relative to the original working directory."""
        
        # Construct the full dataset path.
        print("Current working directory:", get_original_cwd())
        dataset_path = os.path.join(get_original_cwd(), "data/datasets", self.dataset_name)
        print("Loading dataset from:", dataset_path)

        try:
            data = np.load(dataset_path, allow_pickle=True)
        except FileNotFoundError:
            print(f"Dataset file not found: {dataset_path}")
            return

        # Load the stored arrays and objects.
        self.dataset = data['dataset'].astype(np.float32)
        self.feature_key = dict(data['feature_key'].item())
        
        self.material_labels = data['material_labels'].astype(np.str_)
        
        self.obj_material_labels = data['obj_material_labels'].astype(np.str_)
        self.obj_contact_lookup = data['obj_contact_lookup']
        
        self.label_encoding = data['label_encoding']
        
        print("Dataset shape:", self.dataset.shape)
        print("Material labels shape:", self.material_labels.shape)
        
    def set_dataloader(self):
        
        ''' Set the dataloaders for the training, validation and test sets '''
        
        print("Unseen objects: ", self.unseen_objects)
        if self.unseen_objects:
            train_idx, valid_idx, test_idx = split_by_objects(self.obj_material_labels, self.obj_contact_lookup, trainval_test_split=0.1, train_val_split=0.111, seed=self.seed)
            np.savez(f'unseen_objs_indices_seed_{self.seed}.npz', train_idx=train_idx, val_idx=valid_idx, test_idx=test_idx)         
            print("Saved unseen object indices to unseen_objs_indices_seed_{self.seed}.npz")
        else:
            train_idx, valid_idx, test_idx = split_by_materials(self.material_labels, trainval_test_split=0.1, train_val_split=0.111, seed=self.seed)
            save_path = os.path.join(get_original_cwd(), f'indices_seed_{self.seed}.npz')
            np.savez(save_path, train_idx=train_idx, val_idx=valid_idx, test_idx=test_idx)         
        
        self.splits = (train_idx, valid_idx)
        self.test_idx = test_idx
        dsets = TSDatasets(self.dataset, 
                           self.material_labels, 
                           tfms=[None, [Categorize()]], 
                           splits=self.splits, 
                           inplace=True)
        
        test_ds = TSDatasets(self.dataset[test_idx], 
                             self.material_labels[test_idx], 
                             tfms=[None, [Categorize()]], 
                             splits=None, 
                             inplace=True)
        
        ts_std = TSStandardize(by_var=True, use_single_batch=False)
        
        # Create a training DataLoader to get training set statistics
        self.dls = TSDataLoaders.from_dsets(dsets.train, 
                                            dsets.valid, 
                                            bs=self.bs, 
                                            vocab=self.label_encoding,
                                            batch_tfms=ts_std)
        
        # reusing the TSStandardize instance makes it use the same mean and std from before
        self.test_dl = TSDataLoader(test_ds, 
                                    bs=self.bs, 
                                    shuffle=False, 
                                    drop_last=False, 
                                    vocab=self.label_encoding,
                                    batch_tfms=ts_std
                                    )      
        
        self.dls.to(self.device)
        self.test_dl.to(self.device)     

    def set_model(self):
        
        ''' Sets the model for the learner '''
        
        self.model = InceptionTime(c_in=self.dls.vars,    # Number of input features
                                   c_out=self.dls.c,      # Number of output classes
                                   nf=self.nf).to(self.device)
        
    def set_loss(self):

        ''' Sets the loss function for the model '''
        
        _, counts, total = material_distribution(self.material_labels)
        
        # Loss function : Cross 
        dataset_proportion_inv = 1 / (counts / total)
        label_weights = torch.Tensor((dataset_proportion_inv/np.max(dataset_proportion_inv))).to(self.device)
        print("Label weights: ", label_weights)

        self.loss = LabelSmoothingCrossEntropyFlat(weight=label_weights)
        
    def train(self):
        
        ''' Trainer function for the model '''
        
        # set loss function
        self.set_loss()
        
        # Create the learner
        self.learner = Learner(self.dls, 
                               self.model, 
                               lr=self.lr, 
                               loss_func = self.loss, 
                               metrics=[accuracy, F1Score(average='weighted')], 
                               cbs=[ShowGraphCallback(), 
                                    EarlyStoppingCallback(monitor='f1_score', patience=12),
                                    SaveModelCallback(monitor='f1_score', fname='best_model'),
                                    WandbCallback(log_preds=False, log_model=False, log='all')],
                               model_dir=self.save_path)  
        
        if self.epochs > 0:
            
            print("Epochs:", self.epochs)
        
            # wandb.watch(self.model, log='all', log_freq=1000)
            self.learner.summary()

            # train the model
            self.learner.fit_one_cycle(self.epochs)

            # Save the model weights after training
            self.learner.save(self.save_path + "/model_weights")

            self.learner.plot_metrics()
            plt.savefig(self.save_path + "/loss_curves.png")
            # wandb.log({"loss_curves": wandb.Image(f"{self.save_path}/loss_curves.png")})
            
    def evaluate(self):
        
        self.model.eval()
        
        self.metrics(dl_passed=self.dls.valid, ds_type="val")
        self.metrics(dl_passed=self.test_dl, ds_type="test")
        
        # Log metrics files to WandB
        wandb.save(f"{self.save_path}/val_metrics.txt")
        wandb.save(f"{self.save_path}/test_metrics.txt")

        # Log the confusion matrices to WandB
        wandb.log({"validation_confusion_matrix": wandb.Image(f"{self.save_path}/val_confusion_matrix.png")})
        wandb.log({"test_confusion_matrix": wandb.Image(f"{self.save_path}/test_confusion_matrix.png")})

        # Reset standard output to default
        sys.stdout = sys.__stdout__
        
    def split_unknown_uncertain(self, preds, true_labels):
            
        print("Unknown threshold: ", self.threshold_unknown)
        print("Uncertain threshold: ", self.threshold_uncertain)
        
        # neither : 0
        # unknown : 1
        # uncertain : 2
        
        # preds = F.softmax(preds, dim=1)
        
        status = torch.zeros(len(true_labels))
        
        with torch.no_grad():
                
            # Get the top two class logits and their indices
            top2_preds, _ = torch.topk(preds, 2, dim=1)

            for i in range(len(true_labels)):

                if top2_preds[i,0] < self.threshold_unknown:
                    status[i] = 1

                elif (top2_preds[i,0] - top2_preds[i,1][i]) < self.threshold_uncertain:
                    status[i] = 2
                        
                else:
                    status[i] = 0
            
        unknown_preds = preds[status == 1]
        unknown_labels = true_labels[status == 1]
        uncertain_preds = preds[status == 2]
        uncertain_labels = true_labels[status == 2]
        preds = preds[status == 0]
        true_labels = true_labels[status == 0]
        
        print(unknown_labels.shape)
        print(uncertain_labels.shape)
        print(true_labels.shape)
        
        return unknown_preds, unknown_labels, uncertain_preds, uncertain_labels, preds, true_labels
                        
    def metrics(self, dl_passed, ds_type, unknown_uncertain=False):
        
        if unknown_uncertain:
            filename = f"{self.save_path}/{ds_type}_unknown_uncertain_metrics.txt"
        else:
            filename = f"{self.save_path}/{ds_type}_metrics.txt"
        
        with open(filename, 'w') as f:
            sys.stdout = f
            
            print(f"Evaluating on {ds_type} set: {len(dl_passed.items)} samples")
        
            preds, true_labels =self.learner.get_preds(dl=dl_passed)

            if unknown_uncertain:
                unknown_preds, unknown_labels, uncertain_preds, uncertain_labels, preds, true_labels = self.split_unknown_uncertain(preds, true_labels)

            # Convert the probabilities to predicted class labels
            pred_labels = preds.argmax(dim=1)

            Fbeta = F1_multi(true_labels, pred_labels)
            print(Fbeta)

            # Print the predicted and true labels
            cm = skm.confusion_matrix(true_labels, pred_labels)
            accuracy = cm.diagonal()/cm.sum(axis=1)
            mcc = skm.matthews_corrcoef(true_labels, pred_labels)
            nmcc = (1 + mcc)/2
            f1 = skm.f1_score(true_labels, pred_labels, average = None)
            
            print(skm.classification_report(true_labels, pred_labels))
            
            print("Accuracy: ", accuracy)
            print("F1 Scores: ", f1)
            print("nMCC: ", nmcc)
            print(cm)
            
            # wandb.log({
            # f"{ds_type}_mcc": mcc,
            # f"{ds_type}_nmcc": nmcc,
            # f"{ds_type}_f1_scores": f1,})

            if unknown_uncertain:
                plot_confusion_matrix(true_labels, pred_labels, f"{self.save_path}/{ds_type}_confusion_matrix_unknown_uncertain.png")
            else:
                plot_confusion_matrix(true_labels, pred_labels, f"{self.save_path}/{ds_type}_confusion_matrix.png")

@hydra.main(config_path="config", config_name="haptic_learner.yaml")
def main(cfg: DictConfig):
    # Hydra automatically changes the working directory to a new output directory.
    # You might need to convert relative paths in your config to absolute paths if necessary.
    print("Current working directory:", os.getcwd())
    print("Loaded configuration:", cfg)

    # Instantiate HapticLearner with the configuration values.
    learner = HapticLearner(
        dataset_name=cfg.dataset_name,
        experiment_name=cfg.experiment_name,
        lr=cfg.lr,
        wd=cfg.wd,
        nf=cfg.nf,
        bs=cfg.bs,
        epochs=cfg.epochs,
        threshold_unknown=cfg.threshold_unknown,
        threshold_uncertain=cfg.threshold_uncertain,
        unseen_objects=cfg.unseen_objects,
        seed=cfg.seed,
    )

    # Call your learner methods.
    learner.my_setup()
    learner.load_dataset()
    nan_checker(learner.dataset)
    material_distribution(learner.material_labels)
    learner.set_dataloader()
    learner.set_model()
    learner.train()
    learner.evaluate()
    wandb.finish()

if __name__ == "__main__":
    main()

