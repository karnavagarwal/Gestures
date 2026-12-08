import torch
import torch.nn as nn

class GestureMLP(nn.Module):
    def __init__(self, input_dim = 60, num_classes = 11, droupout = 0.25):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dropout = droupout
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(droupout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(droupout),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)
