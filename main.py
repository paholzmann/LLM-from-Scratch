from src.data.dataset import TextDataset
from src.tokenization.tokenizer import Tokenizer
from torch.utils.data import DataLoader
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.bigram import BigramLanguageModel
from src.models.attention import AttentionModel

from src.models.transformer import TransformerBlock

text = Path("test.txt").read_text(encoding="utf-8")

tokenizer = Tokenizer(text)
tokens = tokenizer.encode(text)

vocab_size = tokenizer.vocab_size
context_size = 4
embedding_dim = 32

dataset = TextDataset(
    tokens=tokens,
    context_size=4
)

batch_size = 2

dataloader = DataLoader(
    dataset=dataset,
    batch_size=batch_size,
    shuffle=False,
    drop_last=False
)

x, y = next(iter(dataloader))

epochs = 20

tok_emb = nn.Embedding(
    vocab_size,
    embedding_dim
)
pos_emb = nn.Embedding(
    context_size,
    embedding_dim
)

lm_head = nn.Linear(
    embedding_dim,
    vocab_size
)

model = TransformerBlock(
    context_size=context_size,
    embedding_dim=embedding_dim,
    num_heads=4,
    dropout=0.1
)

optimizer = torch.optim.AdamW(
    list(model.parameters())
    + list(tok_emb.parameters())
    + list(pos_emb.parameters())
    + list(lm_head.parameters()),
    lr=0.001
)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    total_tokens = 0

    for x, y in dataloader:

        optimizer.zero_grad()

        B, T = x.shape

        # Embeddings
        positions = torch.arange(T, device=x.device)

        token_embeddings = tok_emb(x)
        position_embeddings = pos_emb(positions)

        hidden = token_embeddings + position_embeddings

        # Transformer Block
        hidden = model(hidden)

        # Language Modeling Head
        logits = lm_head(hidden)

        # Loss
        loss = F.cross_entropy(
            logits.reshape(B * T, vocab_size),
            y.reshape(B * T)
        )

        # Backpropagation
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    avg_loss = total_loss / total_tokens

    print(
        f"Epoch {epoch + 1} | "
        f"Loss: {avg_loss:.4f}"
    )

# prompt = text[:1]
# input_tokens = tokenizer.encode(prompt)
# x = torch.tensor(
#     [input_tokens],
#     dtype=torch.long
# )

# generated_tokens = model.generate(
#     x,
#     max_new_tokens=200
# )
# generated_text = tokenizer.decode(
#     generated_tokens[0].tolist()
# )

# print(generated_text)