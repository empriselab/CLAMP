"""
Transformer Haptic Learner

Standalone training script for the Transformer-based haptic encoder.
This trains only the haptic encoder without vision fusion, serving as
an alternative to the InceptionTime-based haptic_learner.py.

Key features:
- Transformer architecture with temporal attention
- Uncertainty quantification via Monte Carlo Dropout
- Support for data augmentation
- Compatible with existing CLAMP dataset format
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple

import sklearn.metrics as skm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score

from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts
from torch import optim

from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd

from models.transformer_haptic_encoder import (
    TransformerHapticEncoder, 
    TransformerHapticEncoderWithUncertainty
)
from common.util import fix_seed, nan_checker, material_distribution
from util import (
    split_by_materials, split_by_objects, calculate_mean_std,
    normalize_data, compute_metrics, plot_confusion_matrix,
    save_metrics_report, EarlyStopping
)
from dataset.haptic_augmentation import HapticTimeSeriesAugmentation, AugmentedHapticDataset

OmegaConf.register_new_resolver("env", lambda key, default="": os.getenv(key, default))


class HapticDataset(torch.utils.data.Dataset):
    """Simple dataset for haptic data without augmentation."""
    
    def __init__(self, data: torch.Tensor, labels: torch.Tensor):
        self.data = data
        self.labels = labels
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


class TransformerHapticLearner:
    """
    Learner for training the Transformer-based haptic encoder.
    
    This provides an alternative to the InceptionTime-based encoder
    with several advantages:
    - Explicit temporal attention mechanism
    - Better interpretability via attention weights
    - Support for variable-length sequences
    - Built-in uncertainty quantification
    """
    
    def __init__(
        self,
        dataset_name: str,
        experiment_name: str,
        lr: float = 1e-4,
        wd: float = 0.01,
        bs: int = 64,
        epochs: int = 100,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        threshold_unknown: float = 0.5,
        threshold_uncertain: float = 0.2,
        unseen_objects: bool = False,
        use_augmentation: bool = True,
        seed: int = 18
    ):
        wandb.init(
            project="transformer-haptic-encoder",
            config={
                'dataset_name': dataset_name,
                'lr': lr,
                'wd': wd,
                'bs': bs,
                'epochs': epochs,
                'd_model': d_model,
                'nhead': nhead,
                'num_layers': num_layers,
                'dropout': dropout,
                'seed': seed
            },
            reinit=True,
            resume="never"
        )
        
        torch.cuda.empty_cache()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.dataset_name = dataset_name
        self.experiment_name = experiment_name
        self.save_path = os.getcwd()
        
        self.lr = lr
        self.wd = wd
        self.bs = bs
        self.epochs = epochs
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.threshold_unknown = threshold_unknown
        self.threshold_uncertain = threshold_uncertain
        self.unseen_objects = unseen_objects
        self.use_augmentation = use_augmentation
        
        self.seed = seed
        fix_seed(seed)
        
        wandb.run.name = experiment_name
        
    def load_dataset(self):
        """Load dataset from npz file."""
        dataset_path = os.path.join(get_original_cwd(), "data/datasets", self.dataset_name)
        
        try:
            data = np.load(dataset_path, allow_pickle=True)
        except FileNotFoundError:
            print(f"Dataset file not found: {dataset_path}")
            return
        
        self.dataset = data['dataset'].astype(np.float32)
        self.feature_key = dict(data['feature_key'].item())
        self.material_labels = data['material_labels'].astype(np.str_)
        self.obj_material_labels = data['obj_material_labels'].astype(np.str_)
        self.obj_contact_lookup = data['obj_contact_lookup']
        self.label_encoding = data['label_encoding']
        
        print(f"Dataset shape: {self.dataset.shape}")
        print(f"Material labels shape: {self.material_labels.shape}")
        
    def set_dataloader(self):
        """Set up data loaders."""
        label_encoder = LabelEncoder().fit(self.label_encoding)
        self.material_labels_encoded = label_encoder.transform(self.material_labels)
        self.label_encoder = label_encoder
        
        if self.unseen_objects:
            train_idx, val_idx, test_idx = split_by_objects(
                self.obj_material_labels,
                self.obj_contact_lookup,
                trainval_test_split=0.1,
                train_val_split=0.111,
                seed=self.seed
            )
        else:
            train_idx, val_idx, test_idx = split_by_materials(
                torch.tensor(self.material_labels_encoded),
                trainval_test_split=0.1,
                train_val_split=0.111,
                seed=self.seed
            )
        
        self.dataset = torch.tensor(self.dataset, dtype=torch.float32)
        self.material_labels_tensor = torch.tensor(self.material_labels_encoded, dtype=torch.long)
        
        self.haptic_mean, self.haptic_std = calculate_mean_std(self.dataset[train_idx])
        self.dataset = normalize_data(self.dataset, self.haptic_mean, self.haptic_std)
        
        if self.use_augmentation:
            augmentation = HapticTimeSeriesAugmentation(
                p_jitter=0.5,
                p_scaling=0.3,
                p_gaussian_noise=0.3,
                p_time_warp=0.2,
                seed=self.seed
            )
            train_dataset = AugmentedHapticDataset(
                self.dataset[train_idx].numpy(),
                self.material_labels_tensor[train_idx].numpy(),
                augmentation=augmentation
            )
        else:
            train_dataset = HapticDataset(
                self.dataset[train_idx],
                self.material_labels_tensor[train_idx]
            )
        
        val_dataset = HapticDataset(
            self.dataset[val_idx],
            self.material_labels_tensor[val_idx]
        )
        test_dataset = HapticDataset(
            self.dataset[test_idx],
            self.material_labels_tensor[test_idx]
        )
        
        self.train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.bs, shuffle=True
        )
        self.val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=self.bs, shuffle=False
        )
        self.test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=self.bs, shuffle=False
        )
        
        self.train_idx = train_idx
        
    def set_model(self):
        """Initialize the transformer model."""
        c_in = self.dataset.shape[1]
        c_out = len(self.label_encoding)
        
        self.model = TransformerHapticEncoderWithUncertainty(
            c_in=c_in,
            c_out=c_out,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dropout=self.dropout,
            mc_dropout_rate=self.dropout
        ).to(self.device)
        
        num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model initialized with {num_params:,} trainable parameters")
        
    def set_loss(self):
        """Set up loss function with class weights."""
        _, counts, total = material_distribution(
            self.material_labels_tensor[self.train_idx]
        )
        
        dataset_proportion_inv = 1 / (counts / total)
        label_weights = dataset_proportion_inv / np.max(dataset_proportion_inv)
        label_weights = torch.tensor(label_weights, dtype=torch.float32).to(self.device)
        
        self.criterion = nn.CrossEntropyLoss(weight=label_weights, label_smoothing=0.1)
        
    def train(self):
        """Train the model."""
        early_stopping = EarlyStopping(
            patience=12, 
            path=os.path.join(self.save_path, "best_model.pth")
        )
        
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.wd
        )
        
        total_steps = len(self.train_loader) * self.epochs
        scheduler = OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        self.set_loss()
        
        print(f"{'Epoch':<8} {'Train Loss':<15} {'Train Acc':<12} {'Val Loss':<15} {'Val Acc':<12} {'Val F1':<12} {'Time':<8}")
        print("-" * 80)
        
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()
            
            train_loader = tqdm(
                self.train_loader, 
                desc=f"Epoch {epoch+1}/{self.epochs}", 
                leave=False
            )
            
            for batch in train_loader:
                if isinstance(batch, dict):
                    haptic = batch['haptic'].to(self.device)
                    labels = batch['label'].to(self.device)
                else:
                    haptic, labels = batch
                    haptic = haptic.to(self.device)
                    labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                logits = self.model(haptic)
                loss = self.criterion(logits, labels)
                
                train_loss += loss.item() * haptic.size(0)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                _, predicted = torch.max(logits, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                
                train_loader.set_postfix({
                    'Loss': train_loss / total,
                    'Acc': correct / total
                })
            
            train_loss = train_loss / total
            train_acc = correct / total
            
            val_loss, val_acc, val_f1 = self.evaluate(self.val_loader)
            
            early_stopping(val_acc, self.model)
            
            epoch_time = time.time() - start_time
            print(f"{epoch+1:<8} {train_loss:<15.6f} {train_acc:<12.4f} {val_loss:<15.6f} {val_acc:<12.4f} {val_f1:<12.4f} {epoch_time//60:02.0f}:{epoch_time%60:02.0f}")
            
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_accuracy': train_acc,
                'val_loss': val_loss,
                'val_accuracy': val_acc,
                'val_f1': val_f1,
                'learning_rate': scheduler.get_last_lr()[0]
            })
            
            if early_stopping.early_stop:
                print("Early stopping triggered")
                break
        
        print("Training complete!")
        
    def evaluate(self, data_loader) -> Tuple[float, float, float]:
        """Evaluate model on a data loader."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        total = 0
        
        with torch.no_grad():
            for batch in data_loader:
                if isinstance(batch, dict):
                    haptic = batch['haptic'].to(self.device)
                    labels = batch['label'].to(self.device)
                else:
                    haptic, labels = batch
                    haptic = haptic.to(self.device)
                    labels = labels.to(self.device)
                
                logits = self.model(haptic)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item() * haptic.size(0)
                total += haptic.size(0)
                
                _, predicted = torch.max(logits, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / total
        accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return avg_loss, accuracy, f1
    
    def compute_metrics(self):
        """Compute and save final metrics."""
        best_model_path = os.path.join(self.save_path, "best_model.pth")
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        
        self.model.eval()
        
        for loader_name, loader in [('val', self.val_loader), ('test', self.test_loader)]:
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for batch in tqdm(loader, desc=f"Evaluating {loader_name}"):
                    if isinstance(batch, dict):
                        haptic = batch['haptic'].to(self.device)
                        labels = batch['label']
                    else:
                        haptic, labels = batch
                        haptic = haptic.to(self.device)
                    
                    logits = self.model(haptic)
                    _, predicted = torch.max(logits, 1)
                    
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.numpy() if isinstance(labels, torch.Tensor) else labels)
            
            all_preds = np.array(all_preds)
            all_labels = np.array(all_labels)
            
            cm, mcc, f1, report, accuracy = compute_metrics(all_labels, all_preds)
            
            print(f"\n{loader_name.upper()} Set Results:")
            print(f"Accuracy: {np.mean(all_preds == all_labels):.4f}")
            print(f"Weighted F1: {f1:.4f}")
            print(f"nMCC: {(mcc + 1) / 2:.4f}")
            
            plot_confusion_matrix(
                all_labels, all_preds,
                os.path.join(self.save_path, f"{loader_name}_confusion_matrix.png")
            )
            save_metrics_report(
                mcc, f1, report, accuracy, self.label_encoding,
                self.save_path, f"{loader_name}_metrics.txt"
            )
    
    def evaluate_with_uncertainty(self, n_samples: int = 10):
        """Evaluate with uncertainty estimation."""
        best_model_path = os.path.join(self.save_path, "best_model.pth")
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        
        all_predictions = []
        all_labels = []
        all_epistemic = []
        all_aleatoric = []
        
        for batch in tqdm(self.test_loader, desc="Uncertainty evaluation"):
            if isinstance(batch, dict):
                haptic = batch['haptic'].to(self.device)
                labels = batch['label']
            else:
                haptic, labels = batch
                haptic = haptic.to(self.device)
            
            mean_probs, epistemic, aleatoric = self.model.forward_with_uncertainty(
                haptic, n_samples=n_samples
            )
            
            predictions = mean_probs.argmax(dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy() if isinstance(labels, torch.Tensor) else labels)
            all_epistemic.extend(epistemic.cpu().numpy())
            all_aleatoric.extend(aleatoric.cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_epistemic = np.array(all_epistemic)
        all_aleatoric = np.array(all_aleatoric)
        
        correct = all_predictions == all_labels
        
        print("\nUncertainty Analysis:")
        print(f"Accuracy: {correct.mean():.4f}")
        print(f"Correct - Epistemic: {all_epistemic[correct].mean():.4f} ± {all_epistemic[correct].std():.4f}")
        print(f"Incorrect - Epistemic: {all_epistemic[~correct].mean():.4f} ± {all_epistemic[~correct].std():.4f}")
        
        for threshold in [0.3, 0.5, 0.7]:
            total_unc = all_epistemic + all_aleatoric
            confident_mask = total_unc < threshold
            if confident_mask.sum() > 0:
                confident_acc = (all_predictions[confident_mask] == all_labels[confident_mask]).mean()
                coverage = confident_mask.mean()
                print(f"Threshold {threshold}: Coverage={coverage:.2%}, Accuracy={confident_acc:.4f}")
    
    def save_model(self):
        """Save model weights."""
        torch.save(
            self.model.state_dict(),
            os.path.join(self.save_path, "transformer_haptic_encoder.pth")
        )
        
        statistics = {
            'haptic_mean': self.haptic_mean.numpy() if isinstance(self.haptic_mean, torch.Tensor) else self.haptic_mean,
            'haptic_std': self.haptic_std.numpy() if isinstance(self.haptic_std, torch.Tensor) else self.haptic_std,
            'label_encoding': self.label_encoding
        }
        np.savez(os.path.join(self.save_path, "dataset_statistics.npz"), **statistics)
        
        print(f"Model saved to {self.save_path}")


@hydra.main(config_path="config", config_name="transformer_haptic.yaml", version_base=None)
def main(cfg: DictConfig):
    print("Current working directory:", os.getcwd())
    print("Configuration:", OmegaConf.to_yaml(cfg))
    
    learner = TransformerHapticLearner(
        dataset_name=cfg.dataset_name,
        experiment_name=cfg.experiment_name,
        lr=cfg.lr,
        wd=cfg.wd,
        bs=cfg.bs,
        epochs=cfg.epochs,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_transformer_layers,
        dropout=cfg.dropout,
        threshold_unknown=cfg.threshold_unknown,
        threshold_uncertain=cfg.threshold_uncertain,
        unseen_objects=cfg.unseen_objects,
        seed=cfg.seed
    )
    
    learner.load_dataset()
    nan_checker(learner.dataset)
    learner.set_dataloader()
    learner.set_model()
    learner.train()
    learner.compute_metrics()
    learner.evaluate_with_uncertainty()
    learner.save_model()
    wandb.finish()


if __name__ == "__main__":
    main()
