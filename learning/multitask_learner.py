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

from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR, OneCycleLR
from torch import optim

from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd

from models.multitask_visuohaptic import MultiTaskVisuoHapticModel, MultiTaskVisuoHapticModelLegacy
from common.util import fix_seed, nan_checker, material_distribution
from util import (
    split_by_materials, split_by_objects, calculate_mean_std, 
    normalize_data, convert_dicts_to_tensors, compute_metrics,
    plot_confusion_matrix, save_metrics_report, EarlyStopping
)

OmegaConf.register_new_resolver("env", lambda key, default="": os.getenv(key, default))


class MultiTaskDataset(torch.utils.data.Dataset):
    """
    Dataset for multi-task learning with material, hardness, and temperature labels.
    """
    
    def __init__(
        self, 
        haptic_data: torch.Tensor, 
        material_labels: torch.Tensor,
        vision_probs: torch.Tensor,
        hardness_labels: Optional[torch.Tensor] = None,
        temperature_labels: Optional[torch.Tensor] = None
    ):
        self.haptic_data = haptic_data
        self.material_labels = material_labels
        self.vision_probs = vision_probs
        self.hardness_labels = hardness_labels if hardness_labels is not None else torch.zeros_like(material_labels)
        self.temperature_labels = temperature_labels if temperature_labels is not None else torch.zeros_like(material_labels)
        
        self.has_hardness = hardness_labels is not None
        self.has_temperature = temperature_labels is not None
        
    def __len__(self):
        return len(self.haptic_data)
    
    def __getitem__(self, idx):
        return {
            'haptic': self.haptic_data[idx],
            'material_label': self.material_labels[idx],
            'vision_probs': self.vision_probs[idx],
            'hardness_label': self.hardness_labels[idx],
            'temperature_label': self.temperature_labels[idx]
        }


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss with learnable task weights using uncertainty weighting.
    
    Based on "Multi-Task Learning Using Uncertainty to Weigh Losses for 
    Scene Geometry and Semantics" (Kendall et al., 2018).
    
    The loss automatically learns optimal task weights during training.
    """
    
    def __init__(
        self,
        num_material_classes: int = 14,
        num_hardness_classes: int = 2,
        num_temperature_classes: int = 3,
        material_weights: Optional[torch.Tensor] = None,
        use_uncertainty_weighting: bool = True,
        lambda_kl: float = 0.1
    ):
        super().__init__()
        
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.lambda_kl = lambda_kl
        
        if use_uncertainty_weighting:
            self.log_var_material = nn.Parameter(torch.zeros(1))
            self.log_var_hardness = nn.Parameter(torch.zeros(1))
            self.log_var_temperature = nn.Parameter(torch.zeros(1))
        
        self.material_loss = nn.CrossEntropyLoss(weight=material_weights)
        self.hardness_loss = nn.CrossEntropyLoss()
        self.temperature_loss = nn.CrossEntropyLoss()
        
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        vision_probs: Optional[torch.Tensor] = None,
        task_mask: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute multi-task loss.
        
        Args:
            outputs: Dictionary with model predictions
            labels: Dictionary with ground truth labels
            vision_probs: Optional vision probabilities for KL loss
            task_mask: Optional mask for samples with valid labels per task
            
        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary with individual losses
        """
        loss_dict = {}
        
        if 'material' in outputs:
            material_ce = self.material_loss(outputs['material'], labels['material'])
            loss_dict['material_ce'] = material_ce
            
            if vision_probs is not None:
                log_probs = F.log_softmax(outputs['material'], dim=1)
                vision_log_probs = F.log_softmax(vision_probs, dim=1)
                kl_loss = F.kl_div(log_probs, vision_log_probs, reduction='batchmean', log_target=True)
                loss_dict['kl_loss'] = kl_loss
        
        if 'hardness' in outputs and 'hardness' in labels:
            if task_mask is not None and 'hardness' in task_mask:
                mask = task_mask['hardness']
                if mask.sum() > 0:
                    hardness_loss = self.hardness_loss(
                        outputs['hardness'][mask], 
                        labels['hardness'][mask]
                    )
                    loss_dict['hardness'] = hardness_loss
            else:
                loss_dict['hardness'] = self.hardness_loss(outputs['hardness'], labels['hardness'])
        
        if 'temperature' in outputs and 'temperature' in labels:
            if task_mask is not None and 'temperature' in task_mask:
                mask = task_mask['temperature']
                if mask.sum() > 0:
                    temp_loss = self.temperature_loss(
                        outputs['temperature'][mask],
                        labels['temperature'][mask]
                    )
                    loss_dict['temperature'] = temp_loss
            else:
                loss_dict['temperature'] = self.temperature_loss(outputs['temperature'], labels['temperature'])
        
        if self.use_uncertainty_weighting:
            total_loss = 0
            
            if 'material_ce' in loss_dict:
                precision_m = torch.exp(-self.log_var_material)
                material_weighted = precision_m * loss_dict['material_ce'] + self.log_var_material
                total_loss = total_loss + material_weighted
                
            if 'kl_loss' in loss_dict:
                total_loss = total_loss + self.lambda_kl * loss_dict['kl_loss']
                
            if 'hardness' in loss_dict:
                precision_h = torch.exp(-self.log_var_hardness)
                hardness_weighted = precision_h * loss_dict['hardness'] + self.log_var_hardness
                total_loss = total_loss + hardness_weighted
                
            if 'temperature' in loss_dict:
                precision_t = torch.exp(-self.log_var_temperature)
                temp_weighted = precision_t * loss_dict['temperature'] + self.log_var_temperature
                total_loss = total_loss + temp_weighted
        else:
            total_loss = sum(loss_dict.values())
            if 'kl_loss' in loss_dict:
                total_loss = total_loss + (self.lambda_kl - 1) * loss_dict['kl_loss']
        
        return total_loss, loss_dict


class MultiTaskVisuoHapticLearner:
    """
    Multi-task learner for joint material, hardness, and temperature prediction.
    
    Key features:
    - Transformer-based haptic encoder with attention
    - Hierarchical cross-modal fusion
    - Multi-task learning with uncertainty weighting
    - Monte Carlo Dropout for uncertainty quantification
    - Compatible with existing CLAMP dataset format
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
        num_transformer_layers: int = 4,
        fusion_hidden_dim: int = 128,
        lambda_kl: float = 0.1,
        use_uncertainty_weighting: bool = True,
        use_transformer_encoder: bool = True,
        threshold_unknown: float = 0.4,
        threshold_uncertain: float = 0.2,
        unseen_objects: bool = False,
        seed: int = 18,
        warmup_epochs: int = 5
    ):
        wandb.init(
            project="multitask-visuohaptic",
            config={
                'dataset_name': dataset_name,
                'lr': lr,
                'wd': wd,
                'bs': bs,
                'epochs': epochs,
                'd_model': d_model,
                'nhead': nhead,
                'num_transformer_layers': num_transformer_layers,
                'fusion_hidden_dim': fusion_hidden_dim,
                'lambda_kl': lambda_kl,
                'use_uncertainty_weighting': use_uncertainty_weighting,
                'use_transformer_encoder': use_transformer_encoder,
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
        self.num_transformer_layers = num_transformer_layers
        self.fusion_hidden_dim = fusion_hidden_dim
        self.lambda_kl = lambda_kl
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.use_transformer_encoder = use_transformer_encoder
        self.threshold_unknown = threshold_unknown
        self.threshold_uncertain = threshold_uncertain
        self.unseen_objects = unseen_objects
        self.warmup_epochs = warmup_epochs
        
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
        self.gpt_probs = data['gpt_probs']
        self.obj_material_labels = data['obj_material_labels'].astype(np.str_)
        self.obj_contact_lookup = data['obj_contact_lookup']
        self.label_encoding = data['label_encoding']
        
        if 'hardness_labels' in data:
            self.hardness_labels = data['hardness_labels'].astype(np.str_)
            self.hardness_encoding = ['soft', 'hard']
        else:
            self.hardness_labels = None
            self.hardness_encoding = None
            
        if 'temperature_labels' in data:
            self.temperature_labels = data['temperature_labels'].astype(np.str_)
            self.temperature_encoding = ['cold', 'neutral', 'hot']
        else:
            self.temperature_labels = None
            self.temperature_encoding = None
        
        print(f"Dataset shape: {self.dataset.shape}")
        print(f"Material labels shape: {self.material_labels.shape}")
        if self.hardness_labels is not None:
            print(f"Hardness labels available: {len(np.unique(self.hardness_labels))} classes")
        if self.temperature_labels is not None:
            print(f"Temperature labels available: {len(np.unique(self.temperature_labels))} classes")
            
    def set_dataloader(self):
        """Set up data loaders with train/val/test splits."""
        material_encoder = LabelEncoder().fit(self.label_encoding)
        material_labels_encoded = material_encoder.transform(self.material_labels)
        
        if self.hardness_labels is not None:
            hardness_encoder = LabelEncoder().fit(self.hardness_encoding)
            valid_hardness_mask = np.isin(self.hardness_labels, self.hardness_encoding)
            hardness_labels_encoded = np.zeros(len(self.hardness_labels), dtype=np.int64)
            hardness_labels_encoded[valid_hardness_mask] = hardness_encoder.transform(
                self.hardness_labels[valid_hardness_mask]
            )
        else:
            hardness_labels_encoded = None
            valid_hardness_mask = None
            
        if self.temperature_labels is not None:
            temp_encoder = LabelEncoder().fit(self.temperature_encoding)
            valid_temp_mask = np.isin(self.temperature_labels, self.temperature_encoding)
            temp_labels_encoded = np.zeros(len(self.temperature_labels), dtype=np.int64)
            temp_labels_encoded[valid_temp_mask] = temp_encoder.transform(
                self.temperature_labels[valid_temp_mask]
            )
        else:
            temp_labels_encoded = None
            valid_temp_mask = None
        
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
                torch.tensor(material_labels_encoded),
                trainval_test_split=0.1,
                train_val_split=0.111,
                seed=self.seed
            )
        
        self.dataset = torch.tensor(self.dataset, dtype=torch.float32)
        
        self.haptic_mean, self.haptic_std = calculate_mean_std(self.dataset[train_idx])
        self.dataset = normalize_data(self.dataset, self.haptic_mean, self.haptic_std)
        
        valid_labels = set(material_encoder.classes_)
        gpt_probs_encoded = []
        for probs in self.gpt_probs:
            encoded = {}
            for key, value in probs.items():
                if key in valid_labels:
                    encoded[material_encoder.transform([key])[0]] = value
            gpt_probs_encoded.append(encoded)
        
        gpt_probs_tensor = convert_dicts_to_tensors(gpt_probs_encoded, material_encoder.classes_)
        self.vision_mean, self.vision_std = calculate_mean_std(gpt_probs_tensor[train_idx])
        gpt_probs_tensor = normalize_data(gpt_probs_tensor, self.vision_mean, self.vision_std)
        
        material_labels_tensor = torch.tensor(material_labels_encoded, dtype=torch.long)
        hardness_labels_tensor = torch.tensor(hardness_labels_encoded, dtype=torch.long) if hardness_labels_encoded is not None else None
        temp_labels_tensor = torch.tensor(temp_labels_encoded, dtype=torch.long) if temp_labels_encoded is not None else None
        
        def create_dataset(indices):
            return MultiTaskDataset(
                haptic_data=self.dataset[indices],
                material_labels=material_labels_tensor[indices],
                vision_probs=gpt_probs_tensor[indices],
                hardness_labels=hardness_labels_tensor[indices] if hardness_labels_tensor is not None else None,
                temperature_labels=temp_labels_tensor[indices] if temp_labels_tensor is not None else None
            )
        
        train_dataset = create_dataset(train_idx)
        val_dataset = create_dataset(val_idx)
        test_dataset = create_dataset(test_idx)
        
        self.train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.bs, shuffle=True)
        self.val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.bs, shuffle=False)
        self.test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.bs, shuffle=False)
        
        self.train_idx = train_idx
        self.material_encoder = material_encoder
        
    def set_model(self):
        """Initialize the multi-task model."""
        c_in = self.dataset.shape[1]
        
        if self.use_transformer_encoder:
            self.model = MultiTaskVisuoHapticModel(
                c_in=c_in,
                material_classes=len(self.label_encoding),
                hardness_classes=2 if self.hardness_labels is not None else 2,
                temperature_classes=3 if self.temperature_labels is not None else 3,
                vision_dim=len(self.label_encoding),
                d_model=self.d_model,
                nhead=self.nhead,
                num_transformer_layers=self.num_transformer_layers,
                fusion_hidden_dim=self.fusion_hidden_dim,
                dropout=0.1,
                use_uncertainty=True
            ).to(self.device)
        else:
            pretrained_path = os.path.join(get_original_cwd(), "weights/final/best_model.pth")
            self.model = MultiTaskVisuoHapticModelLegacy(
                c_in=c_in,
                material_classes=len(self.label_encoding),
                hardness_classes=2,
                temperature_classes=3,
                vision_dim=len(self.label_encoding),
                nf=256,
                fusion_hidden_dim=self.fusion_hidden_dim,
                dropout=0.1,
                pretrained_haptic_path=pretrained_path if os.path.exists(pretrained_path) else None
            ).to(self.device)
        
        num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model initialized with {num_params:,} trainable parameters")
        
    def set_loss(self):
        """Set up multi-task loss function."""
        _, counts, total = material_distribution(
            torch.tensor(self.material_encoder.transform(self.material_labels[self.train_idx]))
        )
        
        dataset_proportion_inv = 1 / (counts / total)
        material_weights = dataset_proportion_inv / np.max(dataset_proportion_inv)
        material_weights = torch.tensor(material_weights, dtype=torch.float32).to(self.device)
        
        self.criterion = MultiTaskLoss(
            num_material_classes=len(self.label_encoding),
            material_weights=material_weights,
            use_uncertainty_weighting=self.use_uncertainty_weighting,
            lambda_kl=self.lambda_kl
        ).to(self.device)
        
    def train(self):
        """Train the model."""
        early_stopping = EarlyStopping(patience=15, path=os.path.join(self.save_path, "best_model.pth"))
        
        optimizer = optim.AdamW(
            list(self.model.parameters()) + list(self.criterion.parameters()),
            lr=self.lr,
            weight_decay=self.wd
        )
        
        total_steps = len(self.train_loader) * self.epochs
        scheduler = OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=total_steps,
            pct_start=self.warmup_epochs / self.epochs,
            anneal_strategy='cos'
        )
        
        self.set_loss()
        
        print(f"{'Epoch':<8} {'Train Loss':<15} {'Val Loss':<15} {'Val Acc':<12} {'Val F1':<12} {'Time':<8}")
        print("-" * 70)
        
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()
            
            train_loader = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs}", leave=False)
            
            for batch in train_loader:
                haptic = batch['haptic'].to(self.device)
                vision = batch['vision_probs'].to(self.device)
                material_labels = batch['material_label'].to(self.device)
                hardness_labels = batch['hardness_label'].to(self.device)
                temp_labels = batch['temperature_label'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs, _ = self.model(haptic, vision)
                
                labels = {
                    'material': material_labels,
                    'hardness': hardness_labels,
                    'temperature': temp_labels
                }
                
                loss, loss_dict = self.criterion(outputs, labels, vision)
                
                train_loss += loss.item() * haptic.size(0)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                _, predicted = torch.max(outputs['material'], 1)
                correct += (predicted == material_labels).sum().item()
                total += material_labels.size(0)
                
                train_loader.set_postfix({
                    'Loss': train_loss / total,
                    'Acc': correct / total
                })
            
            train_loss = train_loss / total
            
            val_loss, val_acc, val_f1 = self.evaluate(self.val_loader)
            
            early_stopping(val_acc, self.model)
            
            epoch_time = time.time() - start_time
            print(f"{epoch+1:<8} {train_loss:<15.6f} {val_loss:<15.6f} {val_acc:<12.4f} {val_f1:<12.4f} {epoch_time//60:02.0f}:{epoch_time%60:02.0f}")
            
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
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
                haptic = batch['haptic'].to(self.device)
                vision = batch['vision_probs'].to(self.device)
                material_labels = batch['material_label'].to(self.device)
                hardness_labels = batch['hardness_label'].to(self.device)
                temp_labels = batch['temperature_label'].to(self.device)
                
                outputs, _ = self.model(haptic, vision)
                
                labels = {
                    'material': material_labels,
                    'hardness': hardness_labels,
                    'temperature': temp_labels
                }
                
                loss, _ = self.criterion(outputs, labels, vision)
                total_loss += loss.item() * haptic.size(0)
                total += haptic.size(0)
                
                _, predicted = torch.max(outputs['material'], 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(material_labels.cpu().numpy())
        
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
            all_probs = []
            
            with torch.no_grad():
                for batch in tqdm(loader, desc=f"Evaluating {loader_name}"):
                    haptic = batch['haptic'].to(self.device)
                    vision = batch['vision_probs'].to(self.device)
                    material_labels = batch['material_label'].to(self.device)
                    
                    outputs, _ = self.model(haptic, vision)
                    probs = F.softmax(outputs['material'], dim=1)
                    
                    _, predicted = torch.max(probs, 1)
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(material_labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
            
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
        """Evaluate model with uncertainty estimation."""
        if not hasattr(self.model, 'forward_with_uncertainty'):
            print("Model does not support uncertainty estimation")
            return
        
        best_model_path = os.path.join(self.save_path, "best_model.pth")
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        
        all_predictions = []
        all_labels = []
        all_epistemic = []
        all_aleatoric = []
        
        for batch in tqdm(self.test_loader, desc="Uncertainty evaluation"):
            haptic = batch['haptic'].to(self.device)
            vision = batch['vision_probs'].to(self.device)
            material_labels = batch['material_label']
            
            results = self.model.forward_with_uncertainty(haptic, vision, n_samples=n_samples)
            
            all_predictions.extend(results['material']['predictions'].cpu().numpy())
            all_labels.extend(material_labels.numpy())
            all_epistemic.extend(results['material']['epistemic_uncertainty'].cpu().numpy())
            all_aleatoric.extend(results['material']['aleatoric_uncertainty'].cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_epistemic = np.array(all_epistemic)
        all_aleatoric = np.array(all_aleatoric)
        
        correct = all_predictions == all_labels
        
        print("\nUncertainty Analysis:")
        print(f"Correct predictions - Epistemic: {all_epistemic[correct].mean():.4f} ± {all_epistemic[correct].std():.4f}")
        print(f"Incorrect predictions - Epistemic: {all_epistemic[~correct].mean():.4f} ± {all_epistemic[~correct].std():.4f}")
        print(f"Correct predictions - Aleatoric: {all_aleatoric[correct].mean():.4f} ± {all_aleatoric[correct].std():.4f}")
        print(f"Incorrect predictions - Aleatoric: {all_aleatoric[~correct].mean():.4f} ± {all_aleatoric[~correct].std():.4f}")
        
        for threshold in [0.3, 0.5, 0.7]:
            total_unc = all_epistemic + all_aleatoric
            confident_mask = total_unc < threshold
            if confident_mask.sum() > 0:
                confident_acc = (all_predictions[confident_mask] == all_labels[confident_mask]).mean()
                coverage = confident_mask.mean()
                print(f"Threshold {threshold}: Coverage={coverage:.2%}, Accuracy={confident_acc:.4f}")
    
    def save_model_and_statistics(self):
        """Save model weights and dataset statistics."""
        torch.save(self.model.state_dict(), os.path.join(self.save_path, "final_model.pth"))
        
        statistics = {
            'haptic_mean': self.haptic_mean.numpy() if isinstance(self.haptic_mean, torch.Tensor) else self.haptic_mean,
            'haptic_std': self.haptic_std.numpy() if isinstance(self.haptic_std, torch.Tensor) else self.haptic_std,
            'vision_mean': self.vision_mean.numpy() if isinstance(self.vision_mean, torch.Tensor) else self.vision_mean,
            'vision_std': self.vision_std.numpy() if isinstance(self.vision_std, torch.Tensor) else self.vision_std,
            'label_encoding': self.label_encoding
        }
        np.savez(os.path.join(self.save_path, "dataset_statistics.npz"), **statistics)
        
        print(f"Model and statistics saved to {self.save_path}")


@hydra.main(config_path="config", config_name="multitask_learner.yaml", version_base=None)
def main(cfg: DictConfig):
    print("Current working directory:", os.getcwd())
    print("Configuration:", OmegaConf.to_yaml(cfg))
    
    learner = MultiTaskVisuoHapticLearner(
        dataset_name=cfg.dataset_name,
        experiment_name=cfg.experiment_name,
        lr=cfg.lr,
        wd=cfg.wd,
        bs=cfg.bs,
        epochs=cfg.epochs,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_transformer_layers=cfg.num_transformer_layers,
        fusion_hidden_dim=cfg.fusion_hidden_dim,
        lambda_kl=cfg.lambda_kl,
        use_uncertainty_weighting=cfg.use_uncertainty_weighting,
        use_transformer_encoder=cfg.use_transformer_encoder,
        threshold_unknown=cfg.threshold_unknown,
        threshold_uncertain=cfg.threshold_uncertain,
        unseen_objects=cfg.unseen_objects,
        seed=cfg.seed,
        warmup_epochs=cfg.warmup_epochs
    )
    
    learner.load_dataset()
    nan_checker(learner.dataset)
    learner.set_dataloader()
    learner.set_model()
    learner.train()
    learner.compute_metrics()
    learner.evaluate_with_uncertainty()
    learner.save_model_and_statistics()
    wandb.finish()


if __name__ == "__main__":
    main()
