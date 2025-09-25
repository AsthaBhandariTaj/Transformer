import torch
import torch.nn as nn
import math

class Embedding(nn.module):
    def __init__(self, d_model: int, vocab_size:int):
        super().__init__()
        self.d_model = d_model
        
        self.embedding_layer = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding_layer(x)*math.sqrt(self.d_model)

        
class PositionalEmcoding(nn.Module):
    def __init__(self, d_model: int, seq_len: int, dropout: int):
        super().__init__()
        self.d_model = d_model
        dropout = nn.Dropout(dropout)

    def forward(self, x): #positional encoding for transformer
        
