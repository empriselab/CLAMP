import os
import sys
import argparse

import numpy as np
import torch

from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd

from common.util import *
from util import *

import wandb

from visuohaptic_learner import VisuoHapticLearner

@hydra.main(config_path="config", config_name="visuohaptic_learner_robot.yaml")
def main(cfg: DictConfig):
    
    robot_embodiment = cfg.robot_embodiment
    finetune = cfg.finetune
    
    print(f"Robot Embodiment: {robot_embodiment}")
    print(f"Finetune: {finetune}")
    
    valid_robot_embodiments = ["franka_clamp", "franka_hand", "widowx_hand"]
    if robot_embodiment not in valid_robot_embodiments:
        raise ValueError(f"Invalid robot name. Choose one of {valid_robot_embodiments}.")
    
    load_robot_model = False
    
    dataset_name = f"{robot_embodiment}_filtered.npz"
    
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
        finetune=finetune, 
        load_robot_model=load_robot_model,                                 
        seed=cfg.seed,
    )

    # Call your learner methods.
    learner.load_dataset()
    nan_checker(learner.dataset)
    learner.set_dataloader()
    learner.set_model()
    learner.train()
    learner.compute_metrics()
    learner.save_dataset_statistics()
    # learner.save_model_weights()
    wandb.finish()

if __name__ == "__main__":
    main()
    