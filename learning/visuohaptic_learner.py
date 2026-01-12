import os
import sys
import pickle as pkl
import time

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import wandb
from tqdm import tqdm

import sklearn.metrics as skm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score 

from tsai.all import *  
from fastai.callback.all import ShowGraphCallback
from fastai.data.transforms import IndexSplitter

from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR
from torch import optim

from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd

from models.inception_time_with_mlp import InceptionTimeWithMLP        
from common.util import fix_seed, nan_checker, material_distribution
from util import *                                                         

from scipy.stats import wilcoxon
import numpy as np

# Register a custom resolver for environment variables
OmegaConf.register_new_resolver("env", lambda key, default="": os.getenv(key, default))

def paired_wilcoxon_test(y_true, y_pred_A, y_pred_B,
                         zero_method: str = 'wilcox',
                         alternative: str = 'two-sided'):
    """
    Compute the Wilcoxon signed-rank test on two paired binary outcome arrays.

    Parameters
    ----------
    y_true : array-like of shape (N,)
        Ground-truth labels.
    y_pred_A : array-like of shape (N,)
        Predictions from Model A.
    y_pred_B : array-like of shape (N,)
        Predictions from Model B.
    zero_method : {'wilcox', 'pratt', 'zsplit'}, optional
        How to treat zero differences (see SciPy docs).
    alternative : {'two-sided', 'greater', 'less'}, optional
        Type of alternative hypothesis.

    Returns
    -------
    stat : float
        The test statistic.
    pvalue : float
        Two-sided p-value (or one-sided if you set `alternative` accordingly).
    """
    # Convert to “correctness” (1 if correct, 0 if incorrect)
    y_true = np.asarray(y_true)
    a_corr = (np.asarray(y_pred_A) == y_true).astype(int)
    b_corr = (np.asarray(y_pred_B) == y_true).astype(int)

    # Perform Wilcoxon signed-rank test
    stat, pvalue = wilcoxon(a_corr,
                            b_corr,
                            zero_method=zero_method,
                            alternative=alternative)
    return stat, pvalue

class VisuoHapticDataset(torch.utils.data.Dataset):
    def __init__(self, data, labels, gpt_probs):
        self.data = data
        self.labels = labels
        self.gpt_probs = gpt_probs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        anchor = self.data[idx]
        anchor_label = self.labels[idx]
        anchor_gpt_probs = self.gpt_probs[idx]
        
        return anchor, anchor_label, anchor_gpt_probs

class VisuoHapticLearner():
    
    def __init__(self, 
                 dataset_name, 
                 experiment_name, 
                 lr=1e-5, 
                 wd=0, 
                 nf=256, 
                 bs=64, 
                 epochs=50, 
                 lambda_kl=0.1,
                 threshold_unknown=0.5,
                 threshold_uncertain=0.5,
                 unseen_objects=False, 
                 robot_eval=False, 
                 load_robot_model=False,
                 finetune=0,
                 seed=18):                                         
        
        wandb.init(project="visuohaptic-model",
                   config=cfg,                     # Pass the entire Hydra config
                   reinit=True,
                   resume="never",
                   settings=wandb.Settings(_disable_stats=True)
                   )
       
        # Empty the cache
        torch.cuda.empty_cache()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.experiment_name = experiment_name
        self.dataset_name = dataset_name
        self.save_path = os.getcwd()
        
        print("Dataset Name : ", self.dataset_name)
        
        self.lr = lr
        self.wd = wd
        self.bs = bs
        self.nf = nf
        self.epochs = epochs
        self.lambda_kl = lambda_kl
        self.threshold_unknown = threshold_unknown
        self.threshold_uncertain = threshold_uncertain
        self.unseen_objects = unseen_objects
        self.robot_eval = robot_eval
        self.load_robot_model = load_robot_model
        self.finetune = finetune
        
        self.seed = seed
        fix_seed(seed)
        
        if self.unseen_objects:
            print("Unseen objects: ", self.unseen_objects)
            
        if self.robot_eval:
            print("Loading dataset statistics")
            dataset_statistics_path  = os.path.join(get_original_cwd(), "weights/dataset_statistics.npz")
            self.dataset_statistics = dict(np.load(dataset_statistics_path, allow_pickle=True))    

        run_name = self.experiment_name
        wandb.run.name = run_name
        
    def load_model(self):
        
        if self.load_robot_model:
            print("Loading robot finetuned visuohaptic model weights...")
            weights_filepath = None
            assert weights_filepath is not None, "Please provide the path to the robot finetuned model weights."
        else:
            weights_filepath = None
            assert weights_filepath is not None, "Please provide the path to the pre-trained model weights."
        
        self.model.load_state_dict(torch.load(weights_filepath), strict=True)
        print(f"Model weights loaded!")

    def load_dataset(self):
        
        """Loads the dataset from an .npz file located relative to the original working directory."""
        dataset_path = os.path.join(get_original_cwd(), "data/datasets", self.dataset_name)
        
        try:
            data = np.load(dataset_path, allow_pickle=True)
        except FileNotFoundError:
            print(f"Dataset file not found: {dataset_path}")
            return

        # Load the stored arrays and objects.
        self.dataset = data['dataset'].astype(np.float32)
        self.feature_key = dict(data['feature_key'].item())
        
        self.material_labels = data['material_labels'].astype(np.str_)
        self.gpt_probs = data['gpt_probs']
        
        self.obj_material_labels = data['obj_material_labels'].astype(np.str_)
        self.obj_contact_lookup = data['obj_contact_lookup']
        
        self.img_type = data['img_type'].astype(np.str_)
        if self.robot_eval:
            self.label_encoding = self.dataset_statistics['label_encoding']
        else:
            self.label_encoding = data['label_encoding']
        
        print("Dataset shape:", self.dataset.shape)
        print("Material labels shape:", self.material_labels.shape)

    def set_dataloader(self):
        
        label_encoder = LabelEncoder().fit(self.label_encoding)
        
        # Transform the material labels.
        self.material_labels = label_encoder.transform(self.material_labels)
        
        # Convert dataset and labels to PyTorch tensors
        self.dataset = torch.tensor(self.dataset, dtype=torch.float32)
        
        inf_indices = torch.isinf(self.dataset).nonzero(as_tuple=False)
        print("Indices of inf elements in self.dataset:", inf_indices)
        
        self.material_labels = torch.tensor(self.material_labels, dtype=torch.long)

        # Encode GPT probability keys efficiently
        valid_labels = set(label_encoder.classes_)

        gpt_probs_encoded = []
        for probs in self.gpt_probs:
            encoded = {}
            for key, value in probs.items():
                if key in valid_labels:
                    encoded[label_encoder.transform([key])[0]] = value
                # else: silently drop keys not in valid_labels
            gpt_probs_encoded.append(encoded)
        
        gpt_probs_tensor = convert_dicts_to_tensors(gpt_probs_encoded, label_encoder.classes_)
        print("Shape of GPT Logits Tensor : ", gpt_probs_tensor.shape)
        
        if self.robot_eval:
            if self.finetune == 0:
                train_idx = np.arange(self.dataset.shape[0])
            elif self.unseen_objects:
                train_idx, test_idx = split_by_objects_robot(self.obj_material_labels, self.obj_contact_lookup, train_test_split=(1 - self.finetune), seed=self.seed)
            else:
                train_idx, test_idx = split_by_materials_robot(self.material_labels, train_test_split=(1 - self.finetune), seed=self.seed)

        else:
            if self.unseen_objects:
                unseen_objs_indices = np.load(os.path.join(get_original_cwd(), f'unseen_objs_indices_seed_{self.seed}.npz'))
                train_idx = unseen_objs_indices['train_idx']
                val_idx = unseen_objs_indices['val_idx']
                test_idx = unseen_objs_indices['test_idx']
                print("Loading unseen objects indices from file")
                
                train_val_test_indices = np.concatenate((train_idx, val_idx, test_idx))
                unique_indices, counts = np.unique(train_val_test_indices, return_counts=True)
                overlapping_indices = unique_indices[counts > 1]

                if len(overlapping_indices) > 0:
                    print("Overlapping indices found in train, val, test sets:", overlapping_indices)
                else:
                    print("No overlapping indices found in train, val, test sets.")
                
            else:
               train_idx, val_idx, test_idx = split_by_materials(self.material_labels, trainval_test_split=0.1, train_val_split=0.111, seed=self.seed)

        if self.finetune == 0:
            train_idx = np.arange(self.dataset.shape[0])        
        
        # Calculate global mean and std using the training, validation, and test sets
        self.haptic_mean, self.haptic_std = calculate_mean_std(self.dataset[train_idx, :, :])
        
        self.dataset = normalize_data(self.dataset, self.haptic_mean, self.haptic_std)
        
        # Calculate GPT logits mean and std
        if self.robot_eval:
            self.vision_mean, self.vision_std = torch.Tensor(self.dataset_statistics['vision_mean']), torch.Tensor(self.dataset_statistics['vision_std'])
        else:
            self.vision_mean, self.vision_std = calculate_mean_std(gpt_probs_tensor[train_idx])
        
        vision_features_tensor = normalize_data(gpt_probs_tensor, self.vision_mean, self.vision_std)
        
        train_data_haptic, train_data_visual, train_labels = self.dataset[train_idx, :, :], vision_features_tensor[train_idx, :], self.material_labels[train_idx]
        if not self.robot_eval: val_data_haptic, val_data_visual, val_labels = self.dataset[val_idx, :, :], vision_features_tensor[val_idx], self.material_labels[val_idx]
        if not (self.robot_eval and self.finetune == 0): test_data_haptic, test_data_visual, test_labels = self.dataset[test_idx, :, :], vision_features_tensor[test_idx], self.material_labels[test_idx]
        
        train_dataset = VisuoHapticDataset(train_data_haptic, train_labels, train_data_visual)
        if not self.robot_eval: val_dataset = VisuoHapticDataset(val_data_haptic, val_labels, val_data_visual)
        if not (self.robot_eval and self.finetune == 0): test_dataset = VisuoHapticDataset(test_data_haptic, test_labels, test_data_visual)

        # Create DataLoaders
        train_loader_shuffle = False if self.robot_eval else True
        self.train_loader = DataLoader(train_dataset, batch_size=self.bs, shuffle=train_loader_shuffle)
        if not self.robot_eval: self.val_loader = DataLoader(val_dataset, batch_size=self.bs, shuffle=False)
        if not (self.robot_eval and self.finetune == 0): self.test_loader = DataLoader(test_dataset, batch_size=self.bs, shuffle=False)
        
        self.train_idx = train_idx

    def set_model(self):
    
        # Get the number of input features and output classes
        c_in = self.dataset.shape[1]  # Assuming dataset shape is (num_samples, num_features, seq_len)
        c_out = 14  # Number of unique labels (output classes)              # : fix!!

        # Create the model
        self.model = InceptionTimeWithMLP(c_in=c_in, c_out=c_out, gpt_output_size=c_out, nf=self.nf, unseen_objects=self.unseen_objects).to(self.device)
        # Load the model weights from the specified file path
        
        print("Loaded model!!!!")
        # self.load_model()
        
        if self.robot_eval: 
            self.load_model()
            self.model.freeze_mlp_weights()
        else:
            self.model.freeze_inception_weights()

    def set_cross_entropy_loss(self):
        unique_labels, counts, total = material_distribution(self.material_labels[self.train_idx])
        
        dataset_proportion_inv = 1 / (counts / total)
        label_weights = np.zeros(len(self.label_encoding))
        for i in range(len(self.label_encoding)):
            if i in unique_labels:
                label_weights[i] = dataset_proportion_inv[np.where(unique_labels == i)]
                
        label_weights = label_weights / np.max(label_weights)
        print("Label Weights: ", label_weights)

        # print(label_weights)
        self.label_weights = torch.Tensor(label_weights).to(self.device)
        
        # Cross-entropy loss for classification
        self.cross_entropy_loss = nn.CrossEntropyLoss(weight=self.label_weights)
        
    def calculate_loss(self, model_outputs, labels, visual_features):
        
        cross_entropy_loss = self.cross_entropy_loss(model_outputs, labels)
                
        log_prob_outputs = F.log_softmax(model_outputs, dim=1)
        visual_features = F.log_softmax(visual_features, dim=1)

        # Calculate KL divergence loss between outputs and input gpt logits
        kl_loss = F.kl_div(log_prob_outputs, visual_features, reduction='batchmean', log_target=True)

        total_loss = cross_entropy_loss + self.lambda_kl * kl_loss
        
        return total_loss
        
    def train(self):
        
        if self.robot_eval:
            early_stopping = EarlyStopping(patience=8, path="best_model.pth")          
        else:
            early_stopping = EarlyStopping(patience=12, path="best_model.pth")
        
        if self.robot_eval and self.finetune == 0:
            epochs = 0
        else:
            epochs = self.epochs
        
        # Set up optimizer and lr scheduler    
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        if self.robot_eval:
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        else:
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=25, T_mult=2)  
        
        self.set_cross_entropy_loss()

        # Print header
        print(f"{'epoch':<10} {'train loss':<20} {'val_loss':<20} {'val_acc':<20} {'f1 score':<20} {'nmcc':<20} {'time':<8}")

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()
            
            train_loader = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)

            for haptic_features, labels, visual_features in train_loader:
                haptic_features = haptic_features.to(self.device)
                labels = labels.to(self.device)
                visual_features = visual_features.to(self.device)
            
                # Zero the parameter gradients
                optimizer.zero_grad()

                # Forward pass
                model_outputs = self.model(haptic_features, visual_features)
                
                # Calculate the loss
                total_loss = self.calculate_loss(model_outputs=model_outputs, labels=labels, visual_features=visual_features)
                
                # Accumulate the loss for the epoch
                train_loss += total_loss.item() * haptic_features.size(0)  # Multiply by batch size to get total loss for this batch
                
                # Backward pass and optimization step
                total_loss.backward()
                optimizer.step()

                # Calculate accuracy
                _, predicted = torch.max(model_outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                
                # Update the progress bar with current loss and accuracy
                train_acc = correct / total
                train_loader.set_postfix({'Loss': train_loss/total, 'Accuracy': train_acc})  # Added set_postfix to tqdm

            # Step the scheduler at the end of the epoch
            scheduler.step()
            
            # Compute the average loss over the entire epoch
            train_loss = train_loss / total

            # Validation loop
            val_loss, val_acc, val_f1, val_nmcc = self.evaluate()
            
            early_stopping(val_acc, self.model)
            if early_stopping.early_stop:
                print("Stopping training...")
                break

            # Calculate epoch time
            epoch_time = time.time() - start_time

            # Print the formatted results for each epoch
            print(f"{epoch:<10} {train_loss:<20.6f} {val_loss:<20.6f} {val_acc:<20.6f} {val_f1:<20.6f} {val_nmcc:<20.6f} {epoch_time//60:02.0f}:{epoch_time%60:02.0f}")

        print("Finished Training")
        
    def evaluate(self):
        self.model.eval()
        correct = 0
        total = 0
        val_loss = 0.0  
        all_preds = []
        all_labels = []
        
        dset_loader = self.test_loader if self.robot_eval else self.val_loader

        with torch.no_grad():
            # Wrap val_loader with tqdm for progress tracking
            for haptic_features, labels, visual_features in tqdm(dset_loader, desc="Evaluating", leave=False):
                haptic_features = haptic_features.to(self.device)
                labels = labels.to(self.device)
                visual_features = visual_features.to(self.device)
                
                model_outputs = self.model(haptic_features, visual_features)
                
                # Calculate the loss
                total_loss = self.calculate_loss(model_outputs=model_outputs, labels=labels, visual_features=visual_features)
                
                # Accumulate the total loss, weighted by the batch size
                val_loss += total_loss.item() * haptic_features.size(0)  # Multiply by batch size to get total loss for this batch

                _, predicted = torch.max(model_outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

                # Collecting predictions and true labels for F1 score
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Calculate accuracy and F1 score
        val_acc = correct / total
        val_f1 = f1_score(all_labels, all_preds, average='weighted')
        val_nmcc = (skm.matthews_corrcoef(all_labels, all_preds) + 1)/2

        return val_loss/total, val_acc, val_f1, val_nmcc
    
    def save_dataset_statistics(self):
        
        dataset_statistics = {
            "haptic_mean": self.haptic_mean,
            "haptic_std": self.haptic_std,
            "vision_mean": self.vision_mean,
            "vision_std": self.vision_std,
            "label_encoding": self.label_encoding,
            "label_weights": self.label_weights.cpu().numpy(),
        }
        
        np.savez(os.path.join(self.save_path, "dataset_statistics.npz"), **dataset_statistics)
        
    def get_model(self):
        
        return self.learner.model
    
    def save_model_weights(self):
        # Save the model weights to the specified file path
        torch.save(self.model.state_dict(), self.save_path + "latest_weights_haptic_vision_franka_panda.pth")
        print(f"Model weights saved !")
        
    def unknown_uncertain_predictions(self, all_labels, all_pred_softmaxes):
        
        status = torch.zeros(len(all_labels), dtype=torch.int)

        # First, we get the top two probabilities for each sample
        top2_probs, _ = torch.topk(all_pred_softmaxes, 2, dim=1)
        
        assert top2_probs.size(1) == 2, "Top-2 probabilities should have 2 columns"
        
        # Then, we apply the unknown and uncertain threshold filters on each softmax
        for i in range(len(all_labels)):
            
            assert top2_probs[i, 0] >= top2_probs[i, 1], "Top-2 probabilities should be in descending order"
            
            if top2_probs[i, 0] < self.threshold_unknown:
                status[i] = 1  # Unknown prediction
            elif (top2_probs[i, 0] - top2_probs[i, 1]) < self.threshold_uncertain:
                status[i] = 2  # Uncertain prediction
            else:
                status[i] = 0  # Normal prediction

        # Create masks for each group.
        unknown_mask   = (status == 1)
        uncertain_mask = (status == 2)
        normal_mask    = (status == 0)

        unknown_preds   = all_pred_softmaxes[unknown_mask]
        unknown_labels  = all_labels[unknown_mask]
        uncertain_preds = all_pred_softmaxes[uncertain_mask]
        uncertain_labels= all_labels[uncertain_mask]
        normal_preds    = all_pred_softmaxes[normal_mask]
        normal_labels   = all_labels[normal_mask]

        print("Number of unknown predictions:", unknown_preds.size(0))
        print("Number of uncertain predictions:", uncertain_preds.size(0))
        print("Number of normal predictions:", normal_preds.size(0))

        # We need them in numpy format for the metrics functions
        return normal_labels, normal_preds
        
    def metrics(self, data_loader, dl_type):
        
        self.model.eval()

        all_model_preds, all_model_preds_softmax, all_vision_only_preds, all_labels = [], [], [], []

        with torch.no_grad():
            for haptic_features, labels, visual_features in tqdm(data_loader, desc=f"Evaluating {dl_type}", leave=False):
                haptic_features, labels, visual_features = haptic_features.to(self.device), labels.to(self.device), visual_features.to(self.device)

                # Get predictions
                model_outputs = self.model(haptic_features, visual_features)

                # Convert probabilities to predicted class labels
                all_model_preds_softmax.extend(F.softmax(model_outputs, dim=1))
                all_model_preds.extend(model_outputs.argmax(dim=1).cpu().numpy())
                all_vision_only_preds.extend(visual_features.argmax(dim=1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Convert lists to numpy arrays for metric computation
        all_model_preds_softmax = torch.stack(all_model_preds_softmax, dim=0)
        all_model_preds = np.array(all_model_preds)
        all_vision_only_preds = np.array(all_vision_only_preds)
        all_labels = np.array(all_labels)
        
        print("-" * 90)
        print("Vision Only Model")

        # Compute vision-only metrics
        cm_vision, mcc_vision, f1_vision, class_report_vision, acc_vision = compute_metrics(all_labels, all_vision_only_preds)
        print("Per-Class Accuracy:\n", acc_vision)

        plot_confusion_matrix(all_labels, all_vision_only_preds, f"vision_only_confusion_matrix_{dl_type}.png")
        save_metrics_report(mcc_vision, f1_vision, class_report_vision, acc_vision, self.label_encoding, self.save_path, f"vision_only_metrics_{dl_type}.txt")

        print("-" * 90)
        print("Full Model")

        # Compute full model metrics
        cm_model, mcc_model, f1_model, class_report_model, acc_model = compute_metrics(all_labels, all_model_preds)
        print("Per-Class Accuracy:\n", acc_model)

        plot_confusion_matrix(all_labels, all_model_preds, f"vision_haptic_model_confusion_matrix_{dl_type}.png")
        save_metrics_report(mcc_model, f1_model, class_report_model, acc_model, self.label_encoding, self.save_path, f"vision_haptic_model_metrics_{dl_type}.txt")

        print("-" * 90)
        print("Full Model (after excluding unknown and uncertain predictions)")

        # Exclude unknown and uncertain predictions
        normal_labels, normal_preds = self.unknown_uncertain_predictions(all_labels, all_model_preds_softmax)
        normal_preds = normal_preds.argmax(dim=1).cpu().numpy()
        
        if normal_preds.size == 0:
            print("No normal predictions to evaluate.")
            return
        
        # Compute metrics after excluding unknown and uncertain predictions
        cm_model, mcc_model, f1_model, class_report_model, acc_model = compute_metrics(normal_labels, normal_preds)
        
        # exclude unknown and uncertain predictions
        plot_confusion_matrix(normal_labels, normal_preds, f"vision_haptic_model_confusion_matrix_{dl_type}_unknown_uncertain.png")
        save_metrics_report(mcc_model, f1_model, class_report_model, acc_model, self.label_encoding, self.save_path, f"vision_haptic_model_metrics_{dl_type}_unknown_uncertain.txt")

        # Finish the WandB run
        wandb.finish()
        
    def compute_metrics(self):
        
        # Load best model before evaluation
        best_model_path = os.path.join(self.save_path, "best_model.pth")
        if os.path.exists(best_model_path):
            print(f"Loading best model from {best_model_path} for evaluation.")
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
            self.model.to(self.device)
        else:
            print("Warning: Best model file not found! Evaluating using the last trained model.")

        if not self.robot_eval: self.metrics(self.val_loader, "val")
       
        if self.robot_eval and self.finetune==0:
            self.metrics(self.train_loader, "test")
        else:
            self.metrics(self.test_loader, "test")

    def get_pred(self):

        all_model_preds = []

        assert self.robot_eval and self.finetune==0, "This method is only for zero-shot robot evaluation"

        with torch.no_grad():
            for haptic_features, _, visual_features in tqdm(self.train_loader, desc="Evaluating", leave=False):
                haptic_features, _, visual_features = haptic_features.to(self.device), labels.to(self.device), visual_features.to(self.device)

                # Get predictions
                model_outputs = self.model(haptic_features, visual_features)

                model_pred = model_outputs.argmax(dim=1).cpu().numpy()
                print(self.label_encoding[model_pred])
                all_model_preds.extend(self.label_encoding[model_pred])

        return all_model_preds

@hydra.main(config_path="config", config_name="visuohaptic_learner.yaml")
def main(cfg: DictConfig):
    # Hydra automatically changes the working directory to a new output directory.
    # You might need to convert relative paths in your config to absolute paths if necessary.
    print("Current working directory:", os.getcwd())
    print("Loaded configuration:", cfg)

    # Instantiate HapticLearner with the configuration values.
    learner = VisuoHapticLearner(
        dataset_name=cfg.dataset_name,
        experiment_name=cfg.experiment_name,
        lr=cfg.lr,
        wd=cfg.wd,
        nf=cfg.nf,
        bs=cfg.bs,
        epochs=cfg.epochs,
        lambda_kl=cfg.lambda_kl,
        threshold_unknown=cfg.threshold_unknown,
        threshold_uncertain=cfg.threshold_uncertain,
        unseen_objects=cfg.unseen_objects,
        robot_eval=cfg.robot_eval,
        finetune=cfg.finetune,
        seed=cfg.seed,
    )

    # Call your learner methods.
    learner.load_dataset()
    nan_checker(learner.dataset)
    learner.set_dataloader()
    learner.set_model()
    learner.train()
    learner.compute_metrics()
    if not learner.robot_eval:
        learner.save_dataset_statistics()
    wandb.finish()

if __name__ == "__main__":
    main()

