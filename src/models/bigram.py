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
        targets
    ):
        B, T = x.shape
        positions = torch.arange(T, device=x.device)
        tok_emb = self.token_embedding(x)
        pos_emb = self.position_embedding(positions)
        hidden = tok_emb + pos_emb
        logits = self.lm_head(hidden)
        B, T, V = logits.shape
        loss = F.cross_entropy(
            logits.reshape(B * T, V),
            targets.reshape(B * T)
        )
        return logits, loss

model = BigramLanguageModel(
    vocab_size=100,
    context_size=8,
    embedding_dim=32
)
x = torch.randint(0, 100, (4, 8))
targets = torch.randint(0, 100, (4, 8))
logits, loss = model(x, targets)
print(logits)
print(loss)