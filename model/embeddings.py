import math
import torch
from torch import nn

class TokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size, d_model, pad_id):
        super().__init__(vocab_size, d_model, padding_idx=pad_id)
        self.scale = math.sqrt(d_model)
        nn.init.normal_(self.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.weight[pad_id].zero_()

    def forward(self, ids):
        return super().forward(ids) * self.scale

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len, dropout=0.1):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * frequency)
        pe[:, 1::2] = torch.cos(position * frequency[:d_model // 2])
        self.register_buffer("pe", pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, position_ids=None):
        if position_ids is None:
            positions = self.pe[:x.size(1)].unsqueeze(0)
        else:
            positions = self.pe[position_ids.clamp(min=0)]
            positions = positions.masked_fill((position_ids < 0).unsqueeze(-1), 0)
        return self.dropout(x + positions.to(x.dtype))
