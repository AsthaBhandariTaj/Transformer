import torch
import torch.nn as nn
import math

class Embedding(nn.Module):
    def __init__(self, d_model: int, vocab_size:int):
        super().__init__()
        self.d_model = d_model
        
        self.embedding_layer = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding_layer(x)*math.sqrt(self.d_model)

        
class PositionalEncoding(nn.Module):
    def __init__(self, d_model:int,seq_len:int, dropout):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(seq_len,d_model)
        position = torch.arange(0, seq_len).unsqueeze(1)
        self.div_term =torch.exp(torch.arange(0,d_model,2)*-math.log(1000)/d_model) 
        number = position * self.div_term
        pe[:, 0::2] = torch.sin(number)
        pe[:, 1::2] = torch.cos(number)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.shape[1],:].requires_grad_(False)

        
    
    

        








        
