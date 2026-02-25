import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List
from hydra.utils import get_original_cwd

from models.transformer_haptic_encoder import TransformerHapticEncoder, TransformerHapticEncoderWithUncertainty
from models.cross_modal_attention import HierarchicalFusion, CrossModalAttention, GatedMultimodalFusion
from models.MLP import MLP


class MultiTaskHead(nn.Module):
    """
    Multi-task prediction head with task-specific layers and shared representations.
    
    Supports:
    - Material classification (14 classes)
    - Hardness regression/classification (soft/hard)
    - Temperature classification (hot/cold/neutral)
    """
    
    def __init__(
        self,
        input_dim: int,
        material_classes: int = 14,
        hardness_classes: int = 2,
        temperature_classes: int = 3,
        hidden_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.shared_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.material_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, material_classes)
        )
        
        self.hardness_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, hardness_classes)
        )
        
        self.temperature_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, temperature_classes)
        )
        
    def forward(
        self, 
        x: torch.Tensor,
        tasks: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Input features of shape (batch_size, input_dim)
            tasks: Optional list of tasks to compute. If None, computes all.
            
        Returns:
            Dictionary with task predictions
        """
        if tasks is None:
            tasks = ['material', 'hardness', 'temperature']
            
        shared = self.shared_layer(x)
        
        outputs = {}
        if 'material' in tasks:
            outputs['material'] = self.material_head(shared)
        if 'hardness' in tasks:
            outputs['hardness'] = self.hardness_head(shared)
        if 'temperature' in tasks:
            outputs['temperature'] = self.temperature_head(shared)
            
        return outputs


class MultiTaskVisuoHapticModel(nn.Module):
    """
    Multi-task visuo-haptic model with transformer-based haptic encoding and 
    hierarchical cross-modal fusion.
    
    This architecture represents a significant advancement over the baseline CLAMP model:
    
    1. Transformer Haptic Encoder:
       - Replaces InceptionTime with attention-based temporal modeling
       - Better captures long-range dependencies in haptic signals
       - Provides interpretable attention weights
    
    2. Hierarchical Cross-Modal Fusion:
       - Replaces simple concatenation with gated + attention fusion
       - Adaptively weights modalities based on sample characteristics
       - Captures fine-grained cross-modal interactions
    
    3. Multi-Task Learning:
       - Jointly predicts material, hardness, and temperature
       - Shared representations improve generalization
       - Auxiliary tasks act as regularization
    
    4. Uncertainty Quantification:
       - Monte Carlo Dropout for epistemic uncertainty
       - Enables safe decision-making in robotic applications
    
    Args:
        c_in: Number of input haptic channels
        material_classes: Number of material classes
        hardness_classes: Number of hardness classes
        temperature_classes: Number of temperature classes
        vision_dim: Dimension of vision features (GPT probability vector)
        d_model: Transformer model dimension
        nhead: Number of attention heads
        num_transformer_layers: Number of transformer encoder layers
        fusion_hidden_dim: Hidden dimension for fusion module
        dropout: Dropout rate
        use_uncertainty: Whether to enable MC Dropout uncertainty
    """
    
    def __init__(
        self,
        c_in: int = 9,
        material_classes: int = 14,
        hardness_classes: int = 2,
        temperature_classes: int = 3,
        vision_dim: int = 14,
        d_model: int = 256,
        nhead: int = 8,
        num_transformer_layers: int = 4,
        fusion_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_uncertainty: bool = True
    ):
        super().__init__()
        
        self.use_uncertainty = use_uncertainty
        self.material_classes = material_classes
        self.vision_dim = vision_dim
        
        if use_uncertainty:
            self.haptic_encoder = TransformerHapticEncoderWithUncertainty(
                c_in=c_in,
                c_out=material_classes,
                d_model=d_model,
                nhead=nhead,
                num_layers=num_transformer_layers,
                dropout=dropout,
                mc_dropout_rate=dropout
            )
        else:
            self.haptic_encoder = TransformerHapticEncoder(
                c_in=c_in,
                c_out=material_classes,
                d_model=d_model,
                nhead=nhead,
                num_layers=num_transformer_layers,
                dropout=dropout
            )
        
        self.fusion_module = HierarchicalFusion(
            haptic_dim=d_model,
            visual_dim=vision_dim,
            hidden_dim=fusion_hidden_dim,
            num_heads=4,
            dropout=dropout
        )
        
        self.multitask_head = MultiTaskHead(
            input_dim=fusion_hidden_dim,
            material_classes=material_classes,
            hardness_classes=hardness_classes,
            temperature_classes=temperature_classes,
            hidden_dim=fusion_hidden_dim,
            dropout=dropout
        )
        
        self.haptic_only_material_head = nn.Linear(d_model, material_classes)
        
    def forward(
        self,
        haptic_data: torch.Tensor,
        vision_features: torch.Tensor,
        tasks: Optional[List[str]] = None,
        return_attention: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict]]:
        """
        Forward pass for multi-task prediction.
        
        Args:
            haptic_data: Haptic time series of shape (batch_size, c_in, seq_len)
            vision_features: Vision features of shape (batch_size, vision_dim)
            tasks: Optional list of tasks to compute
            return_attention: Whether to return attention weights
            
        Returns:
            outputs: Dictionary with task predictions
            attention_info: Optional attention/gate weights for interpretability
        """
        haptic_embeddings = self.haptic_encoder.get_embeddings(haptic_data)
        
        fused_features, attention_info = self.fusion_module(
            haptic_embeddings, vision_features, return_attention=return_attention
        )
        
        outputs = self.multitask_head(fused_features, tasks)
        
        if return_attention:
            outputs['haptic_only_material'] = self.haptic_only_material_head(haptic_embeddings)
            
        return outputs, attention_info
    
    def forward_material_only(
        self,
        haptic_data: torch.Tensor,
        vision_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Simplified forward pass for material classification only.
        Compatible with the original CLAMP evaluation pipeline.
        """
        outputs, _ = self.forward(haptic_data, vision_features, tasks=['material'])
        return outputs['material']
    
    def forward_with_uncertainty(
        self,
        haptic_data: torch.Tensor,
        vision_features: torch.Tensor,
        n_samples: int = 10,
        tasks: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Forward pass with Monte Carlo Dropout uncertainty estimation.
        
        Args:
            haptic_data: Haptic time series
            vision_features: Vision features
            n_samples: Number of MC samples
            tasks: Tasks to compute
            
        Returns:
            Dictionary with mean predictions and uncertainties for each task
        """
        if not self.use_uncertainty:
            raise ValueError("Model was not initialized with use_uncertainty=True")
        
        self.train()
        
        all_predictions = {task: [] for task in (tasks or ['material', 'hardness', 'temperature'])}
        
        for _ in range(n_samples):
            with torch.no_grad():
                outputs, _ = self.forward(haptic_data, vision_features, tasks)
                for task, logits in outputs.items():
                    probs = F.softmax(logits, dim=-1)
                    all_predictions[task].append(probs)
        
        results = {}
        for task, preds_list in all_predictions.items():
            preds_stack = torch.stack(preds_list, dim=0)
            mean_probs = preds_stack.mean(dim=0)
            epistemic_unc = preds_stack.var(dim=0).sum(dim=-1)
            aleatoric_unc = -torch.sum(mean_probs * torch.log(mean_probs + 1e-10), dim=-1)
            
            results[task] = {
                'mean_probs': mean_probs,
                'predictions': mean_probs.argmax(dim=-1),
                'epistemic_uncertainty': epistemic_unc,
                'aleatoric_uncertainty': aleatoric_unc,
                'total_uncertainty': epistemic_unc + aleatoric_unc
            }
        
        return results
    
    def freeze_haptic_encoder(self):
        """Freeze haptic encoder weights, train only fusion and heads."""
        for param in self.haptic_encoder.parameters():
            param.requires_grad = False
        for param in self.fusion_module.parameters():
            param.requires_grad = True
        for param in self.multitask_head.parameters():
            param.requires_grad = True
            
    def freeze_fusion_and_heads(self):
        """Freeze fusion and heads, train only haptic encoder (for fine-tuning)."""
        for param in self.haptic_encoder.parameters():
            param.requires_grad = True
        for param in self.fusion_module.parameters():
            param.requires_grad = False
        for param in self.multitask_head.parameters():
            param.requires_grad = False


class MultiTaskVisuoHapticModelLegacy(nn.Module):
    """
    Multi-task model with legacy InceptionTime encoder for comparison.
    
    This variant uses the original InceptionTime encoder from tsai
    but adds multi-task heads and improved fusion. Useful for ablation
    studies comparing transformer vs. convolutional encoders.
    """
    
    def __init__(
        self,
        c_in: int = 9,
        material_classes: int = 14,
        hardness_classes: int = 2,
        temperature_classes: int = 3,
        vision_dim: int = 14,
        nf: int = 256,
        fusion_hidden_dim: int = 128,
        dropout: float = 0.1,
        pretrained_haptic_path: Optional[str] = None
    ):
        super().__init__()
        
        from tsai.all import InceptionTime
        
        self.haptic_encoder = InceptionTime(c_in=c_in, c_out=material_classes, nf=nf)
        
        if pretrained_haptic_path:
            try:
                checkpoint = torch.load(pretrained_haptic_path)
                if 'model' in checkpoint:
                    checkpoint = checkpoint['model']
                self.haptic_encoder.load_state_dict(checkpoint, strict=True)
            except Exception as e:
                print(f"Warning: Could not load pretrained weights: {e}")
        
        self.haptic_encoder.fc = nn.Identity()
        haptic_embed_dim = nf * 8
        
        self.fusion_module = HierarchicalFusion(
            haptic_dim=haptic_embed_dim,
            visual_dim=vision_dim,
            hidden_dim=fusion_hidden_dim,
            num_heads=4,
            dropout=dropout
        )
        
        self.multitask_head = MultiTaskHead(
            input_dim=fusion_hidden_dim,
            material_classes=material_classes,
            hardness_classes=hardness_classes,
            temperature_classes=temperature_classes,
            hidden_dim=fusion_hidden_dim,
            dropout=dropout
        )
        
    def forward(
        self,
        haptic_data: torch.Tensor,
        vision_features: torch.Tensor,
        tasks: Optional[List[str]] = None,
        return_attention: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict]]:
        """Forward pass."""
        haptic_embeddings = self.haptic_encoder(haptic_data)
        
        fused_features, attention_info = self.fusion_module(
            haptic_embeddings, vision_features, return_attention=return_attention
        )
        
        outputs = self.multitask_head(fused_features, tasks)
        
        return outputs, attention_info
