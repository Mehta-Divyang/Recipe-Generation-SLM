import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        dropout=0.1
    ):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        self.d_model = d_model
        self.num_heads = num_heads

        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)

        self.attention_dropout = nn.Dropout(
            dropout
        )

    def split_heads(self, x):

        batch_size, sequence_length, _ = x.shape

        x = x.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1, 2)

    def merge_heads(self, x):

        batch_size, _, sequence_length, _ = x.shape

        return x.transpose(1, 2).contiguous().reshape(
            batch_size,
            sequence_length,
            self.d_model
        )

    def scaled_dot_product_attention(
        self,
        q,
        k,
        v,
        mask=None
    ):

        scores = torch.matmul(
            q * self.scale,
            k.transpose(-2, -1)
        )

        if mask is not None:

            scores = scores.masked_fill(
                ~mask,
                float("-inf")
            )

        attention_weights = torch.softmax(
            scores,
            dim=-1,
            dtype=torch.float32
        ).to(v.dtype)

        attention_weights = self.attention_dropout(
            attention_weights
        )

        return torch.matmul(
            attention_weights,
            v
        )

    def forward(
        self,
        query,
        key,
        value,
        mask=None
    ):

        q = self.split_heads(
            self.q_proj(query)
        )

        k = self.split_heads(
            self.k_proj(key)
        )

        v = self.split_heads(
            self.v_proj(value)
        )

        attended = self.scaled_dot_product_attention(
            q,
            k,
            v,
            mask
        )

        attended = self.merge_heads(
            attended
        )

        return self.out_proj(attended)
    def project_kv(self, key, value):
        return (
            self.split_heads(self.k_proj(key)),
            self.split_heads(self.v_proj(value))
        )

    def attend_projected(self, query, key, value, mask=None):
        q = self.split_heads(self.q_proj(query))
        attended = self.scaled_dot_product_attention(
            q, key, value, mask
        )
        return self.out_proj(self.merge_heads(attended))

    def incremental_self(self, x, previous=None):
        key, value = self.project_kv(x, x)
        if previous is not None:
            key = torch.cat((previous[0], key), dim=2)
            value = torch.cat((previous[1], value), dim=2)
        output = self.attend_projected(x, key, value)
        return output, (key, value)
