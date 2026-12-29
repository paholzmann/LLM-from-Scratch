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


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_size,
        embedding_dim,
        num_heads,
        num_layers,
        dropout=0.1
    ):
        super().__init__()

        self.context_size = context_size
        self.tok_emb = nn.Embedding(
            vocab_size,
            embedding_dim
        )
        self.pos_emb = nn.Embedding(
            context_size,
            embedding_dim
        )
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    context_size,
                    embedding_dim,
                    num_heads,
                    dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = nn.LayerNorm(
            embedding_dim
        )
        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size,
            bias=False
        )

        self.apply(self._init_weights)

    def forward(
        self,
        x,
        targets=None
    ):
        B, T = x.shape
        positions = torch.arange(T, device=x.device)
        tok_emb = self.tok_emb(x)
        pos_emb = self.pos_emb(positions)
        hidden = tok_emb + pos_emb
        hidden = self.blocks(hidden)
        hidden = self.ln_final(hidden)
        logits = self.lm_head(hidden)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(
                logits.reshape(B * T, V),
                targets.reshape(B * T)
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


    def _init_weights(
        self,
        module
    ):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )