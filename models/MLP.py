import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation_fn=nn.LeakyReLU, use_batchnorm=True, dropout_prob=0.1):
        """
        Initializes the MLP with optional BatchNorm and Dropout layers.
        
        Parameters:
        input_size (int): Number of input features.
        hidden_sizes (list of int): List containing the number of units in each hidden layer.
        output_size (int): Number of output units.
        activation_fn (torch.nn.Module): Activation function to use at each layer.
        use_batchnorm (bool): Whether to include BatchNorm layers.
        dropout_prob (float): Dropout probability, applies dropout after each hidden layer.
        """
        super().__init__()
        
        # Create a list to store layers
        layers = []
        
        # Add input layer and hidden layers
        current_input_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(current_input_size, hidden_size))
            
            # Optionally add BatchNorm
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_size))
            
            # Add activation function
            layers.append(activation_fn())
            
            # Optionally add Dropout
            if dropout_prob > 0.0:
                layers.append(nn.Dropout(dropout_prob))
            
            current_input_size = hidden_size
        
        # Add output layer (without BatchNorm, activation, or dropout)
        layers.append(nn.Linear(current_input_size, output_size))
        
        # Stack all layers using nn.Sequential
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)