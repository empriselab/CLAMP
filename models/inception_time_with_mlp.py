import torch
from torch.nn import Module, LeakyReLU
from common.util import ifnone
from hydra.utils import get_original_cwd

from tsai.all import *

from models.MLP import MLP

class InceptionTimeWithMLP(Module):
    def __init__(self, c_in, c_out, gpt_output_size, seq_len=None, nf=256, nb_filters=None, unseen_objects=False, **kwargs):
        nf = ifnone(nf, nb_filters)  # for compatibility
        self.haptic_model = InceptionTime(c_in=c_in, c_out=c_out, nf=nf,**kwargs) # (c_in=c_in, c_out=c_out, nf=self.nf)
        self.mlp = MLP(c_out + gpt_output_size, hidden_sizes=[256, 128], output_size=c_out, activation_fn=LeakyReLU, dropout_prob=0.1)
        
        # Load only the inceptionblock, gap, and fc weights
        if unseen_objects:
            # print("I'm in the InceptionTimeWithMLP class. Loading weights for unseen objects (seed=22)")
            haptic_encoder_weights_path = "/home/pnt8/workspace/haptic_ws/Haptic-dataset/weights/final/frozen_haptic_encoder.pth"
        else:
            haptic_encoder_weights_path = get_original_cwd() + "/weights/final/best_model.pth"
            
        try:
            checkpoint = torch.load(haptic_encoder_weights_path)['model']
        except:
            checkpoint = torch.load(haptic_encoder_weights_path)
        state_dict = {
            k: v for k, v in checkpoint.items()
        }
        self.haptic_model.load_state_dict(state_dict, strict=True)
        
    def forward(self, x, vision_logits):
        haptic_logits = self.haptic_model(x)
        concatenated_logits = torch.cat((haptic_logits, vision_logits), dim=1)
        output = self.mlp(concatenated_logits)
        return output
    
    def freeze_inception_weights(self):
        for param in self.haptic_model.parameters():
            param.requires_grad = False
        for param in self.mlp.parameters():
            param.requires_grad = True
            
    def freeze_mlp_weights(self):
        # for name, p in self.haptic_model.named_parameters():
            # keep = name.startswith('inceptionblock.inception.0.') or name.startswith('inceptionblock.inception.1.') or name.startswith('inceptionblock.inception.2.')
            # p.requires_grad = keep
        for param in self.haptic_model.parameters():
            param.requires_grad = True
        for param in self.mlp.parameters():
            param.requires_grad = False