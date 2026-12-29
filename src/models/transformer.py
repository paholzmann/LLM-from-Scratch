import torch
import torch.nn as nn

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


x = torch.randn(2, 4, 32)

embedding_dim = 32
ffn = FeedForward(embedding_dim)
output = ffn(x)
print(output)