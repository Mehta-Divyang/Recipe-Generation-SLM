import torch
import torch.nn as nn

from model.attention import MultiHeadAttention


class LayerNorm(nn.Module):

    def __init__(self, d_model, eps=1e-5):
        super().__init__()

        self.eps = eps

        self.weight = nn.Parameter(
            torch.ones(d_model)
        )

        self.bias = nn.Parameter(
            torch.zeros(d_model)
        )

    def forward(self, x):

        original_dtype = x.dtype

        if x.dtype in (
            torch.float16,
            torch.bfloat16
        ):
            x = x.float()

        mean = x.mean(
            dim=-1,
            keepdim=True
        )

        variance = (
            (x - mean).pow(2)
        ).mean(
            dim=-1,
            keepdim=True
        )

        normalized = (
            (x - mean)
            * torch.rsqrt(variance + self.eps)
        )

        output = (
            normalized * self.weight
            + self.bias
        )

        return output.to(original_dtype)


class FeedForward(nn.Module):

    def __init__(
        self,
        d_model,
        d_ff,
        dropout=0.1
    ):
        super().__init__()

        self.linear1 = nn.Linear(
            d_model,
            d_ff
        )

        self.activation = nn.GELU()

        self.dropout = nn.Dropout(dropout)

        self.linear2 = nn.Linear(
            d_ff,
            d_model
        )

    def forward(self, x):

        x = self.linear1(x)

        x = self.activation(x)

        x = self.dropout(x)

        return self.linear2(x)


class EncoderBlock(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        dropout=0.1,
        eps=1e-5
    ):
        super().__init__()

        self.norm1 = LayerNorm(
            d_model, eps
        )

        self.self_attention = MultiHeadAttention(
            d_model,
            num_heads,
            dropout
        )

        self.norm2 = LayerNorm(
            d_model, eps
        )

        self.feed_forward = FeedForward(
            d_model,
            d_ff,
            dropout
        )

        self.residual_dropout = nn.Dropout(
            dropout
        )

    def forward(self, x, mask=None):

        normalized = self.norm1(x)

        attention_output = self.self_attention(
            normalized,
            normalized,
            normalized,
            mask
        )

        x = x + self.residual_dropout(
            attention_output
        )

        normalized = self.norm2(x)

        ff_output = self.feed_forward(
            normalized
        )

        x = x + self.residual_dropout(
            ff_output
        )

        return x


class DecoderBlock(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        dropout=0.1,
        eps=1e-5
    ):
        super().__init__()

        self.norm1 = LayerNorm(
            d_model, eps
        )

        self.self_attention = MultiHeadAttention(
            d_model,
            num_heads,
            dropout
        )

        self.norm2 = LayerNorm(
            d_model, eps
        )

        self.cross_attention = MultiHeadAttention(
            d_model,
            num_heads,
            dropout
        )

        self.norm3 = LayerNorm(
            d_model, eps
        )

        self.feed_forward = FeedForward(
            d_model,
            d_ff,
            dropout
        )

        self.residual_dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        x,
        encoder_memory,
        self_mask=None,
        cross_mask=None
    ):

        normalized = self.norm1(x)

        self_attention_output = self.self_attention(
            normalized,
            normalized,
            normalized,
            self_mask
        )

        x = x + self.residual_dropout(
            self_attention_output
        )

        normalized = self.norm2(x)

        cross_attention_output = self.cross_attention(
            normalized,
            encoder_memory,
            encoder_memory,
            cross_mask
        )

        x = x + self.residual_dropout(
            cross_attention_output
        )

        normalized = self.norm3(x)

        ff_output = self.feed_forward(
            normalized
        )

        x = x + self.residual_dropout(
            ff_output
        )

        return x
    def forward_step(self, x, cross_kv, cross_mask, previous=None):
        normalized = self.norm1(x)
        output, current = self.self_attention.incremental_self(
            normalized, previous
        )
        x = x + self.residual_dropout(output)

        normalized = self.norm2(x)
        output = self.cross_attention.attend_projected(
            normalized, cross_kv[0], cross_kv[1], cross_mask
        )
        x = x + self.residual_dropout(output)

        x = x + self.residual_dropout(
            self.feed_forward(self.norm3(x))
        )
        return x, current
