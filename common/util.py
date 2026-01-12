import numpy as np
import torch
import random

def nan_checker(dataset):
        
	# Check for NaN values
	np.set_printoptions(threshold=np.inf)
	nan_values = np.isnan(dataset).any()
	if nan_values: 
		print("NaN values present in dataset.")
		nan_indices = np.argwhere(np.isnan(dataset))
		print("NaN values found at indices:", nan_indices)
		return True
	else:
		print("No NaN values present in dataset.")
		return False

def material_distribution(material_labels):
		
    # Material Distribution
    unique_labels, counts = np.unique(material_labels, return_counts=True)
    total = np.sum(counts)
    print("---------------------------------------------")
    print("Total number of data points: ", total)
    print("Number of labels", len(unique_labels))
    for i in range(len(counts)):
      print(unique_labels[i], ": ", counts[i])
    print("---------------------------------------------")  
    
    return unique_labels, counts, total

def valid_trial_checker(fsr_data):
    """Check if the trial is valid based on the following conditions:
    # 1. Check if the force is less than 0.25N for the first 3 datapoints"""

    threshold = 0.1
    if np.min(fsr_data) < threshold:
        return False
    else:
        return True
    
def fix_seed(seed):
    
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    np.random.seed(seed)
    random.seed(seed)
    
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False  

def ifnone(a, b):
    return b if a is None else a