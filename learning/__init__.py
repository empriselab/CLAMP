"""
CLAMP Learning Module

This module contains training scripts and utilities:

Original:
- haptic_learner: Train InceptionTime haptic encoder
- visuohaptic_learner: Train visuo-haptic fusion model
- robot_finetune: Fine-tune on robot embodiments

New Contributions:
- transformer_haptic_learner: Train Transformer-based haptic encoder
- multitask_learner: Train multi-task visuo-haptic model

Utilities:
- util: Training utilities, metrics, plotting
"""

from learning.util import (
    split_by_materials,
    split_by_objects,
    calculate_mean_std,
    normalize_data,
    convert_dicts_to_tensors,
    compute_metrics,
    plot_confusion_matrix,
    save_metrics_report,
    EarlyStopping
)

__all__ = [
    'split_by_materials',
    'split_by_objects',
    'calculate_mean_std',
    'normalize_data',
    'convert_dicts_to_tensors',
    'compute_metrics',
    'plot_confusion_matrix',
    'save_metrics_report',
    'EarlyStopping'
]
