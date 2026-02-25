"""
CLAMP Models Module

This module contains all model architectures for the CLAMP project:

Core Models (Original):
- MLP: Multi-layer perceptron for fusion
- InceptionTimeWithMLP: Original visuo-haptic model

Extended Models (New Contributions):
- TransformerHapticEncoder: Transformer-based haptic encoder with temporal attention
- TransformerHapticEncoderWithUncertainty: Transformer encoder with MC Dropout
- CrossModalAttention: Cross-modal attention for haptic-visual fusion
- GatedMultimodalFusion: Gated fusion for adaptive modality weighting
- HierarchicalFusion: Combined gated + attention fusion
- MultiTaskVisuoHapticModel: Multi-task model with material, hardness, temperature prediction
- MultiTaskVisuoHapticModelLegacy: Multi-task model with InceptionTime encoder
"""

from models.MLP import MLP
from models.inception_time_with_mlp import InceptionTimeWithMLP

from models.transformer_haptic_encoder import (
    TransformerHapticEncoder,
    TransformerHapticEncoderWithUncertainty,
    PositionalEncoding,
    MultiScaleTemporalConv,
    TemporalConvBlock
)

from models.cross_modal_attention import (
    CrossModalAttention,
    GatedMultimodalFusion,
    HierarchicalFusion
)

from models.multitask_visuohaptic import (
    MultiTaskVisuoHapticModel,
    MultiTaskVisuoHapticModelLegacy,
    MultiTaskHead
)

__all__ = [
    'MLP',
    'InceptionTimeWithMLP',
    'TransformerHapticEncoder',
    'TransformerHapticEncoderWithUncertainty',
    'PositionalEncoding',
    'MultiScaleTemporalConv',
    'TemporalConvBlock',
    'CrossModalAttention',
    'GatedMultimodalFusion',
    'HierarchicalFusion',
    'MultiTaskVisuoHapticModel',
    'MultiTaskVisuoHapticModelLegacy',
    'MultiTaskHead'
]
