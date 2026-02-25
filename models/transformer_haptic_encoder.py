import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for transformer models.
    Adds position information to the input embeddings.
    """
    
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TemporalConvBlock(nn.Module):
    """
    1D convolutional block for initial feature extraction from haptic time series.
    Extracts local temporal patterns before transformer processing.
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7, 
                 stride: int = 1, padding: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                              stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.bn(self.conv(x)))


class MultiScaleTemporalConv(nn.Module):
    """
    Multi-scale temporal convolution inspired by InceptionTime but simplified.
    Captures patterns at different temporal scales simultaneously.
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        branch_channels = out_channels // 4
        
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=15, padding=7),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        return torch.cat([b1, b2, b3, b4], dim=1)


class TransformerHapticEncoder(nn.Module):
    """
    Transformer-based encoder for haptic time series data.
    
    This architecture combines:
    1. Multi-scale temporal convolutions for local feature extraction
    2. Transformer encoder layers for global temporal attention
    3. Learnable [CLS] token for sequence-level representation
    
    Key advantages over InceptionTime:
    - Explicit attention mechanism for interpretable temporal relationships
    - Better handling of long-range temporal dependencies
    - Support for variable-length sequences with attention masking
    - More flexible representation learning
    
    Args:
        c_in: Number of input channels (haptic features)
        c_out: Number of output classes
        d_model: Transformer model dimension
        nhead: Number of attention heads
        num_layers: Number of transformer encoder layers
        dim_feedforward: Dimension of feedforward network
        dropout: Dropout rate
        max_seq_len: Maximum sequence length
    """
    
    def __init__(
        self,
        c_in: int = 9,
        c_out: int = 14,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 512
    ):
        super().__init__()
        
        self.c_in = c_in
        self.c_out = c_out
        self.d_model = d_model
        
        self.input_projection = nn.Sequential(
            MultiScaleTemporalConv(c_in, d_model),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU()
        )
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len + 1, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.layer_norm = nn.LayerNorm(d_model)
        
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, c_out)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.cls_token, std=0.02)
        
    def forward(
        self, 
        x: torch.Tensor, 
        attention_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (batch_size, c_in, seq_len)
            attention_mask: Optional mask for padded sequences
            return_attention: Whether to return attention weights
            
        Returns:
            logits: Classification logits of shape (batch_size, c_out)
            attention_weights: Optional attention weights if return_attention=True
        """
        batch_size = x.size(0)
        
        x = self.input_projection(x)
        x = x.transpose(1, 2)
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        x = self.pos_encoder(x)
        
        if attention_mask is not None:
            cls_mask = torch.zeros(batch_size, 1, device=attention_mask.device, dtype=attention_mask.dtype)
            attention_mask = torch.cat([cls_mask, attention_mask], dim=1)
        
        x = self.transformer_encoder(x, src_key_padding_mask=attention_mask)
        
        cls_output = self.layer_norm(x[:, 0, :])
        
        logits = self.fc(cls_output)
        
        if return_attention:
            return logits, None
        return logits
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Extract embeddings before the final classification layer."""
        batch_size = x.size(0)
        
        x = self.input_projection(x)
        x = x.transpose(1, 2)
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        
        return self.layer_norm(x[:, 0, :])


class TransformerHapticEncoderWithUncertainty(TransformerHapticEncoder):
    """
    Transformer haptic encoder with Monte Carlo Dropout for uncertainty quantification.
    
    This extension enables epistemic uncertainty estimation by:
    1. Keeping dropout active during inference
    2. Running multiple forward passes
    3. Computing prediction variance across passes
    
    This is important for robotics applications where understanding
    model confidence is crucial for safe decision-making.
    """
    
    def __init__(self, *args, mc_dropout_rate: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.mc_dropout = nn.Dropout(mc_dropout_rate)
        self.mc_dropout_rate = mc_dropout_rate
        
    def forward_with_uncertainty(
        self, 
        x: torch.Tensor, 
        n_samples: int = 10,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with Monte Carlo Dropout for uncertainty estimation.
        
        Args:
            x: Input tensor
            n_samples: Number of MC samples
            attention_mask: Optional attention mask
            
        Returns:
            mean_probs: Mean predicted probabilities
            epistemic_uncertainty: Epistemic uncertainty (variance from MC Dropout)
            aleatoric_uncertainty: Aleatoric uncertainty (entropy of mean prediction)
        """
        self.train()
        
        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                logits = self.forward(x, attention_mask)
                probs = F.softmax(logits, dim=-1)
                predictions.append(probs)
        
        predictions = torch.stack(predictions, dim=0)
        
        mean_probs = predictions.mean(dim=0)
        
        epistemic_uncertainty = predictions.var(dim=0).sum(dim=-1)
        
        aleatoric_uncertainty = -torch.sum(
            mean_probs * torch.log(mean_probs + 1e-10), dim=-1
        )
        
        return mean_probs, epistemic_uncertainty, aleatoric_uncertainty
    
    def predict_with_rejection(
        self,
        x: torch.Tensor,
        uncertainty_threshold: float = 0.5,
        n_samples: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Make predictions with option to reject uncertain samples.
        
        Args:
            x: Input tensor
            uncertainty_threshold: Threshold for rejection
            n_samples: Number of MC samples
            
        Returns:
            predictions: Predicted class indices
            confidences: Prediction confidences
            should_reject: Boolean mask for samples to reject
        """
        mean_probs, epistemic_unc, aleatoric_unc = self.forward_with_uncertainty(x, n_samples)
        
        predictions = mean_probs.argmax(dim=-1)
        confidences = mean_probs.max(dim=-1).values
        
        total_uncertainty = epistemic_unc + aleatoric_unc
        should_reject = total_uncertainty > uncertainty_threshold
        
        return predictions, confidences, should_reject
