import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention module for fusing haptic and visual features.
    
    This implements bidirectional cross-attention where:
    - Haptic features attend to visual features
    - Visual features attend to haptic features
    
    This is a significant improvement over simple concatenation because:
    1. It learns which visual features are relevant for each haptic pattern
    2. It learns which haptic features complement visual predictions
    3. It provides interpretable attention weights for analysis
    """
    
    def __init__(
        self,
        haptic_dim: int,
        visual_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.haptic_dim = haptic_dim
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim
        
        self.haptic_proj = nn.Linear(haptic_dim, hidden_dim)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        
        self.haptic_to_visual_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.visual_to_haptic_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.haptic_norm = nn.LayerNorm(hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        
        self.haptic_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.visual_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.final_norm = nn.LayerNorm(hidden_dim * 2)
        
    def forward(
        self, 
        haptic_features: torch.Tensor, 
        visual_features: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            haptic_features: Tensor of shape (batch_size, haptic_dim)
            visual_features: Tensor of shape (batch_size, visual_dim)
            return_attention: Whether to return attention weights
            
        Returns:
            fused_features: Tensor of shape (batch_size, hidden_dim * 2)
            attention_weights: Optional tuple of (h2v_attn, v2h_attn)
        """
        haptic_proj = self.haptic_proj(haptic_features).unsqueeze(1)
        visual_proj = self.visual_proj(visual_features).unsqueeze(1)
        
        h2v_output, h2v_attn = self.haptic_to_visual_attn(
            query=haptic_proj,
            key=visual_proj,
            value=visual_proj
        )
        
        v2h_output, v2h_attn = self.visual_to_haptic_attn(
            query=visual_proj,
            key=haptic_proj,
            value=haptic_proj
        )
        
        haptic_enhanced = self.haptic_norm(haptic_proj + h2v_output)
        visual_enhanced = self.visual_norm(visual_proj + v2h_output)
        
        haptic_enhanced = haptic_enhanced + self.haptic_ffn(haptic_enhanced)
        visual_enhanced = visual_enhanced + self.visual_ffn(visual_enhanced)
        
        haptic_enhanced = haptic_enhanced.squeeze(1)
        visual_enhanced = visual_enhanced.squeeze(1)
        
        fused = torch.cat([haptic_enhanced, visual_enhanced], dim=-1)
        fused = self.final_norm(fused)
        
        if return_attention:
            return fused, (h2v_attn, v2h_attn)
        return fused, None


class GatedMultimodalFusion(nn.Module):
    """
    Gated multimodal fusion for haptic and visual features.
    
    Uses learnable gates to control the contribution of each modality,
    allowing the model to adaptively weight modalities based on their
    reliability for each sample.
    
    This is particularly useful when:
    - Visual features may be unreliable (poor lighting, occlusion)
    - Haptic features may be noisy (sensor issues)
    - Different materials require different modality emphasis
    """
    
    def __init__(
        self,
        haptic_dim: int,
        visual_dim: int,
        output_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.haptic_transform = nn.Sequential(
            nn.Linear(haptic_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )
        
        self.visual_transform = nn.Sequential(
            nn.Linear(visual_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )
        
        self.haptic_gate = nn.Sequential(
            nn.Linear(haptic_dim + visual_dim, output_dim),
            nn.Sigmoid()
        )
        
        self.visual_gate = nn.Sequential(
            nn.Linear(haptic_dim + visual_dim, output_dim),
            nn.Sigmoid()
        )
        
        self.output_projection = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
    def forward(
        self, 
        haptic_features: torch.Tensor, 
        visual_features: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            haptic_features: Tensor of shape (batch_size, haptic_dim)
            visual_features: Tensor of shape (batch_size, visual_dim)
            
        Returns:
            fused_features: Tensor of shape (batch_size, output_dim)
            gates: Tuple of (haptic_gate, visual_gate) for interpretability
        """
        combined = torch.cat([haptic_features, visual_features], dim=-1)
        
        h_gate = self.haptic_gate(combined)
        v_gate = self.visual_gate(combined)
        
        h_transformed = self.haptic_transform(haptic_features)
        v_transformed = self.visual_transform(visual_features)
        
        h_gated = h_gate * h_transformed
        v_gated = v_gate * v_transformed
        
        fused = torch.cat([h_gated, v_gated], dim=-1)
        output = self.output_projection(fused)
        
        return output, (h_gate, v_gate)


class HierarchicalFusion(nn.Module):
    """
    Hierarchical multimodal fusion combining early and late fusion strategies.
    
    This architecture:
    1. First applies gated fusion for initial modality weighting
    2. Then applies cross-modal attention for fine-grained interaction
    3. Finally combines both representations for robust fusion
    
    This hierarchical approach captures both:
    - High-level modality reliability (gated fusion)
    - Fine-grained cross-modal relationships (attention)
    """
    
    def __init__(
        self,
        haptic_dim: int,
        visual_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.gated_fusion = GatedMultimodalFusion(
            haptic_dim=haptic_dim,
            visual_dim=visual_dim,
            output_dim=hidden_dim,
            dropout=dropout
        )
        
        self.cross_attention = CrossModalAttention(
            haptic_dim=haptic_dim,
            visual_dim=visual_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.fusion_combine = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.output_norm = nn.LayerNorm(hidden_dim)
        
    def forward(
        self, 
        haptic_features: torch.Tensor, 
        visual_features: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        """
        Args:
            haptic_features: Tensor of shape (batch_size, haptic_dim)
            visual_features: Tensor of shape (batch_size, visual_dim)
            return_attention: Whether to return attention/gate weights
            
        Returns:
            fused_features: Tensor of shape (batch_size, hidden_dim)
            attention_info: Optional dict with gates and attention weights
        """
        gated_output, gates = self.gated_fusion(haptic_features, visual_features)
        
        cross_attn_output, attn_weights = self.cross_attention(
            haptic_features, visual_features, return_attention=True
        )
        
        combined = torch.cat([gated_output, cross_attn_output], dim=-1)
        fused = self.fusion_combine(combined)
        fused = self.output_norm(fused)
        
        if return_attention:
            attention_info = {
                'haptic_gate': gates[0],
                'visual_gate': gates[1],
                'h2v_attention': attn_weights[0] if attn_weights else None,
                'v2h_attention': attn_weights[1] if attn_weights else None
            }
            return fused, attention_info
        
        return fused, None
