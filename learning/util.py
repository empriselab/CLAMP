import os

import numpy as np
from scipy.signal import convolve
import torch
import sklearn.metrics as skm
import matplotlib.pyplot as plt
import seaborn as sns

from tsai.data.validation import get_splits

def plot_confusion_matrix(y_true, y_pred, save_path, labels=None):
    
    if labels is None:
        labels = ["aluminum", "brass", "cardboard", "fabric", "foam", "glass", "hard_plastic", 
                  "paper", "porcelain", "rubber", "steel", "soft_plastic", "vegetable_matter", "wood"]

    cm = skm.confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.savefig(save_path)
    plt.close()

class EarlyStopping:
    def __init__(self, patience=10, delta=0, path="best_model.pth"):
        """
        Args:
            patience (int): Number of epochs to wait before stopping if no improvement.
            delta (float): Minimum change in validation loss to qualify as an improvement.
            path (str): Filepath to save the best model.
        """
        self.patience = patience
        self.delta = delta
        self.path = path
        self.current_best_acc = float(0)
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_acc, model):
        """Checks if validation loss has improved, otherwise increases counter."""
        if val_acc > self.current_best_acc + self.delta:
            self.current_best_acc = val_acc
            self.counter = 0
            torch.save(model.state_dict(), self.path)  # Save best model
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"Early stopping triggered after {self.patience} epochs.")
                self.early_stop = True

def calculate_mean_std(data):
    
    # Calculate mean and std for each feature separately
    
    if len(data.shape) == 3:            # Time-series training set
        mean = data.mean(dim=(0, 2))  # Mean across samples and time steps, shape: (num_features,)
        std = data.std(dim=(0, 2))    # Std across samples and time steps, shape: (num_features,)
        
    elif len(data.shape) == 2:          # Vision test set
        mean = data.mean(dim=0)
        std = data.std(dim=0)
    else:
        print(data.shape)
        print(len(data.shape))
        raise ValueError("Unexpected data shape")
    
    return mean, std

def normalize_data(data, mean, std):
    
    if len(data.shape) == 3:
        data = (data - mean.view(1, -1, 1)) / std.view(1, -1, 1)
    elif len(data.shape) == 2:
        data = (data - mean.view(1, -1)) / std.view(1, -1)
    else:
        raise ValueError("Unexpected data shape")
    
    return data

def convert_dicts_to_tensors(dicts, classes):
    
    list = []
    for dict in dicts:
        tensor = torch.zeros(len(classes))  # Initialize a tensor of zeros with the length of classes
        for key, value in dict.items():
            tensor[key.item()] = torch.tensor(value, dtype=tensor.dtype)  # Assign the value to the corresponding index
        list.append(tensor)
    
    return torch.stack(list)  # Stack the list of tensors into a single tensor

def split_by_objects(obj_material_labels, obj_trial_lookup, trainval_test_split, train_val_split, seed):
    
    """Split dataset based on object-material labels for unseen object evaluation (for a train-val-test split)"""
    
    obj_splits = get_splits(obj_material_labels, valid_size=trainval_test_split, stratify=True, random_state=seed, shuffle=True)
    obj_train_val_idx, obj_test_idx = obj_splits
    obj_train_idx, obj_val_idx = get_splits(obj_material_labels[obj_train_val_idx], valid_size=train_val_split, random_state=seed, stratify=True, shuffle=False)
    obj_train_idx, obj_val_idx = obj_train_val_idx[obj_train_idx], obj_train_val_idx[obj_val_idx]
    
    train_idx = [idx for obj in obj_train_idx for idx in obj_trial_lookup[obj]]
    val_idx = [idx for obj in obj_val_idx for idx in obj_trial_lookup[obj]]
    test_idx = [idx for obj in obj_test_idx for idx in obj_trial_lookup[obj]]
    
    test_size = len(test_idx)
    return train_idx, val_idx, test_idx
    
def split_by_objects_robot(obj_material_labels, obj_trial_lookup, train_test_split, seed):
    
    """Split dataset based on object-material labels for unseen object evaluation (for a train-test split).
    This function is used for the robot experiments since we don't use a validation set, just a train-test split."""
    
    obj_splits = get_splits(obj_material_labels, valid_size=train_test_split, stratify=True, random_state=seed, shuffle=True)
    obj_train_idx, obj_test_idx = obj_splits
    
    train_idx = [idx for obj in obj_train_idx for idx in obj_trial_lookup[obj]]
    test_idx = [idx for obj in obj_test_idx for idx in obj_trial_lookup[obj]]
    
    return train_idx, test_idx
    
def split_by_materials(material_labels, trainval_test_split, train_val_split, seed):
    
    """Split dataset using material labels with stratification (for a train-val-test split)."""
    
    train_val_idx, test_idx = get_splits(material_labels, valid_size=trainval_test_split, stratify=True, random_state=seed, shuffle=True)
    train_idx, val_idx = get_splits(material_labels[train_val_idx], valid_size=train_val_split, stratify=True, random_state=seed, shuffle=False)
    train_idx, val_idx = train_val_idx[train_idx], train_val_idx[val_idx]
    
    return train_idx, val_idx, test_idx

def split_by_materials_robot(material_labels, train_test_split, seed):
    
    """Split dataset using material labels with stratification. (for a train-test split).
    This function is used for the robot experiments since we don't use a validation set, just a train-test split."""
    
    train_idx, test_idx = get_splits(material_labels, valid_size=train_test_split, stratify=True, random_state=seed, shuffle=True)
    
    return train_idx, test_idx
    
def save_metrics_report(mcc, f1, class_report, accuracy, labels, save_path, filename): 
    """ Saves classification metrics to a text file. """
    with open(os.path.join(save_path, filename), 'w') as f:
        f.write("\nMatthews Correlation Coefficient (MCC): {:.6f}\n".format(mcc))
        f.write("Normalized MCC: {:.6f}\n".format((1 + mcc) / 2))
        f.write("\nF1 Score (per class):\n")
        f.write(np.array2string(f1, separator=', '))
        f.write("\n\nClassification Report:\n")
        f.write(class_report)
        f.write("\nPer-Class Accuracy:\n")


def compute_metrics(y_true, y_pred):
    """ Computes confusion matrix, MCC, F1 score, classification report, and per-class accuracy. """
    cm = skm.confusion_matrix(y_true, y_pred)
    mcc = skm.matthews_corrcoef(y_true, y_pred)
    f1 = skm.f1_score(y_true, y_pred, average=None)
    class_report = skm.classification_report(y_true, y_pred)

    accuracy = cm.diagonal() / cm.sum(axis=1)  # Per-class accuracy

    return cm, mcc, f1, class_report, accuracy


