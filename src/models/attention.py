import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):
    def __init__(
        self,
        embedding_dim,
        head_dim,
        context_size
    ):
        super().__init__()
        self.query = nn.Linear(
            embedding_dim,
            head_dim,
            bias=False
        )
        self.key = nn.Linear(
            embedding_dim,
            head_dim,
            bias=False
        )
        self.value = nn.Linear(
            embedding_dim,+
            head_dim,
            bias=False
        )
        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(context_size, context_size)
            )
        )

    def forward(
        self,
        x
    ):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(k.shape[-1])

        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)
        out = weights @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_heads,
        context_size
    ):
        super().__init__()
        head_dim = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            AttentionHead(
                embedding_dim,
                head_dim,
                context_size
            )
            for _ in range(num_heads)
        ])
        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(
        self,
        x
    ):
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )
        out = self.projection(out)
        return out


class AttentionModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_size,
        embedding_dim,
        num_heads
    ):
        super().__init__()
        head_dim = embedding_dim // num_heads
        self.context_size = context_size
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )
        self.position_embedding = nn.Embedding(
            context_size,
            embedding_dim
        )
        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            context_size
        )
        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(
        self,
        x,
        target=None
    ):
        B, T = x.shape
        positions = torch.arange(T, device=x.device)
        tok_emb = self.token_embedding(x)
        pos_emb = self.position_embedding(positions)
        hidden = tok_emb + pos_emb
        hidden = hidden + self.attention(hidden)
        logits = self.lm_head(hidden)
        loss = None
        if target is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(
                logits.reshape(B * T, V),
                target.reshape(B * T)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        x,
        max_new_tokens
    ):
        self.eval()
        for _ in range(max_new_tokens):
            x_context = x[:, -self.context_size:]
            logits, _ = self(x_context)
            logits = logits[:, -1, :]
            probs = F.softmax(
                logits,
                dim=-1
            )
            next_token = torch.multinomial(
                probs,
                num_samples=1
            )
            x = torch.cat(
                (x, next_token),
                dim=1
            )
        return x