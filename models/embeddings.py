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

        
class PositionalEncoding(nn.Module)
    def __init__(self, d_model:int,seq_len:int, dropout):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        



        
