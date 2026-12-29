from src.data.dataset import TextDataset
from src.tokenization.tokenizer import Tokenizer
from torch.utils.data import DataLoader
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.bigram import BigramLanguageModel
from src.models.attention import AttentionModel
import math

from src.models.transformer import GPT

text = Path("test.txt").read_text(encoding="utf-8")

tokenizer = Tokenizer(text)

vocab_size = tokenizer.vocab_size
context_size = 4
embedding_dim = 32
batch_size = 32
epochs = 500


train_end = int(len(text) * 0.8)
val_end = int(len(text) * 0.9)

train_text = text[:train_end]
val_text = text[train_end:val_end]
test_text = text[val_end:]

train_tokens = tokenizer.encode(train_text)
val_tokens = tokenizer.encode(val_text)
test_tokens = tokenizer.encode(test_text)


train_dataset = TextDataset(
    tokens=train_tokens,
    context_size=context_size
)

val_dataset = TextDataset(
    tokens=val_tokens,
    context_size=context_size
)

test_dataset = TextDataset(
    tokens=test_tokens,
    context_size=context_size
)


train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    shuffle=False
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    shuffle=False
)


x_train, y_train = next(iter(train_loader))
x_val, y_val = next(iter(val_loader))
x_test, y_test = next(iter(test_loader))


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
    vocab_size,
    bias=False
)


model = GPT(
    vocab_size=vocab_size,
    context_size=context_size,
    embedding_dim=embedding_dim,
    num_heads=4,
    num_layers=4,
    dropout=0.1
)

optimizer = torch.optim.AdamW(
    list(model.parameters())
    + list(tok_emb.parameters())
    + list(pos_emb.parameters())
    + list(lm_head.parameters()),
    lr=0.001
)


@torch.no_grad()
def evaluate():
    model.eval()
    total_loss = 0
    total_tokens = 0

    for x, y in val_loader:
        logits, loss = model(x, y)
        num_tokens = y.numel()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity

def train():
    context = torch.tensor(
        tokenizer.encode("Every"),
        dtype=torch.long
    ).unsqueeze(0)
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_tokens = 0

        for x, y in train_loader:

            optimizer.zero_grad()

            logits, loss = model(x, y)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

        avg_loss = total_loss / total_tokens

        if (epoch + 1) % 20 == 0:
            val_loss, perplexity = evaluate()

            print(f"Epoch: {epoch}")
            print(f"Validation Loss: {val_loss:.4f}")
            print(f"Perplexity: {perplexity:.4f}")

            with torch.no_grad():
                generated = model.generate(
                    context,
                    max_new_tokens=200
                )
                print(tokenizer.decode(generated[0].tolist()))
                print("-" * 50)
    return avg_loss

train()

prompt = text[:1]
input_tokens = tokenizer.encode(prompt)
x = torch.tensor(
    [input_tokens],
    dtype=torch.long
)

generated_tokens = model.generate(
    x,
    max_new_tokens=200
)
generated_text = tokenizer.decode(
    generated_tokens[0].tolist()
)