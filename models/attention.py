import torc
import nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_dmodel:int, h:int , dropout: float):
        super().init()
        self.d_model = d_dmodel
