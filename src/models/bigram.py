import torch
import torch.nn as nn
import torch.nn.functional as F

class BigramLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_size,
        embedding_dim
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_size = context_size
        self.embedding_dim = embedding_dim
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )
        self.position_embedding = nn.Embedding(
            context_size,
            embedding_dim
        )
        self.lm_head = nn.Linear(
            self.embedding_dim,
            self.vocab_size
        )

    def forward(
        self,
        x,
        targets=None
    ):
        B, T = x.shape
        positions = torch.arange(T, device=x.device)
        tok_emb = self.token_embedding(x)
        pos_emb = self.position_embedding(positions)
        hidden = tok_emb + pos_emb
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