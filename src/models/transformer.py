import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(
        self,
        embedding_dim
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(
                embedding_dim,
                4 * embedding_dim
            ),
            nn.GELU(),
            nn.Linear(
                4 * embedding_dim,
                embedding_dim
            )
        )

    def forward(
        self,
        x
    ):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        context_size,
        embedding_dim,
        num_heads,
        dropout=0.1
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            context_size
        )
        self.ln2 = nn.LayerNorm(embedding_dim)
        self.ffn = FeedForward(
            embedding_dim
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x
    ):
        x = (
            x
            + self.dropout(
                self.attention(
                    self.ln1(x)
                )
            )
        )
        x = (
            x
            + self.dropout(
                self.ffn(
                    self.ln2(x)
                )
            )
        )
        return x