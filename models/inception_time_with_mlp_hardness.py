import torch
from torch.nn import Module, LeakyReLU
from common.util import ifnone
from hydra.utils import get_original_cwd

from tsai.all import *

class InceptionTimeWithMLP(Module):
    def __init__(self, c_in, c_out, gpt_output_size, seq_len=None, nf=256, nb_filters=None, **kwargs):
        nf = ifnone(nf, nb_filters)  # for compatibility
        self.haptic_model = InceptionTime(c_in=c_in, c_out=14, nf=nf,**kwargs) # (c_in=c_in, c_out=c_out, nf=self.nf)
        self.mlp = MLP(256*8, hidden_sizes=[256, 128], output_size=c_out, activation_fn=LeakyReLU, dropout_prob=0.1)
        
        # Load only the inceptionblock, gap, and fc weights
        haptic_encoder_weights_path = get_original_cwd() + "/weights/final/best_model.pth"
        try:
            checkpoint = torch.load(haptic_encoder_weights_path)['model']
        except:
            checkpoint = torch.load(haptic_encoder_weights_path)
        state_dict = {
            k: v for k, v in checkpoint.items() 
        }
        self.haptic_model.load_state_dict(state_dict, strict=True)
        
        self.haptic_model.fc = nn.Identity()
        self.haptic_model.mlp = nn.Identity()
        
        
    def forward(self, x):
        haptic_embeddings = self.haptic_model(x)
        output = self.mlp(haptic_embeddings)
        return output
    
    def freeze_inception_weights(self):
        for param in self.haptic_model.parameters():
            param.requires_grad = False
        for param in self.mlp.parameters():
            param.requires_grad = True