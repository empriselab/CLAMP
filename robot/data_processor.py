import os
import sys
import torch
import numpy as np

from dataset.dataset import HapticDataset
from dataset.dataset_filter import HapticDatasetFilter

from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd

from learning.visuohaptic_learner import VisuoHapticLearner
from common.util import nan_checker

save_name = "sorting_trial"
dataset_name = f"{save_name}_formatted.npz"

def create_fake_label_file():

    filename = "labels_v4_corrected.txt"

    with open(filename, "w") as f:

        # 1. Object: salad bowl 2. Materials: hard_plastic 3. Heterogenous Surfaces: No

        f.write("1. Object: salad bowl 2. Materials: hard_plastic 3. Heterogenous Surfaces: No")

def process_image():

    print("Yet to be implemented")

def process_trial():

    dataset_obj = HapticDataset(save_name=save_name)
    dataset_obj.save_dataset()

    # Filter dataset

    dataset_filter_obj = HapticDatasetFilter(save_name=save_name)
    dataset_filter_obj.main()

    "--------------------------------------------------------------------------------------"

@hydra.main(config_path="config", config_name="robot_experiment.yaml")
def inference(cfg: DictConfig):

    assert cfg.robot_embodiment == "franka_hand", "Only franka_hand is supported for this code"
    assert cfg.finetune == 0, "Only finetune = 0 is supported for this code"
    
    load_robot_model = True
    
    
    learner = VisuoHapticLearner(
        dataset_name=dataset_name,                          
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
    preds = learner.get_preds()

    return preds
    
if __name__ == "__main__":

    while True:

        c = input("Press Enter for next trial")
        if c == "q":
            break
        process_trial()
        preds = inference()
        print(preds)
    


