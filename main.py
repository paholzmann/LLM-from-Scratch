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
import time

from src.models.transformer import GPT


train_text = Path("data/raw/train.txt").read_text(encoding="utf-8")
val_text = Path("data/raw/val.txt").read_text(encoding="utf-8")

tokenizer = Tokenizer(train_text)

vocab_size = tokenizer.vocab_size
context_size = 64
embedding_dim = 64
batch_size = 16
max_steps = 5000
eval_interval = 500


train_tokens = tokenizer.encode(train_text)
val_tokens = tokenizer.encode(val_text)


train_dataset = TextDataset(
    tokens=train_tokens,
    context_size=context_size
)

val_dataset = TextDataset(
    tokens=val_tokens,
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


x_train, y_train = next(iter(train_loader))
x_val, y_val = next(iter(val_loader))



model = GPT(
    vocab_size=vocab_size,
    context_size=context_size,
    embedding_dim=embedding_dim,
    num_heads=4,
    num_layers=2,
    dropout=0.1
)

optimizer = torch.optim.AdamW(
    list(model.parameters()),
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

@torch.no_grad()
def generate_text(prompt, max_new_tokens=200):
    model.eval()

    context = torch.tensor(
        tokenizer.encode(prompt),
        dtype=torch.long
    ).unsqueeze(0)

    generated = model.generate(
        context,
        max_new_tokens=max_new_tokens
    )

    return tokenizer.decode(
        generated[0].tolist()
    )

def train():
    global_step = 0
    total_loss = 0
    total_tokens = 0
    start_time = time.perf_counter()
    model.train()
    while global_step < max_steps:

        for x, y in train_loader:

            optimizer.zero_grad()

            logits, loss = model(x, y)

            loss.backward()

            optimizer.step()
            global_step += 1

            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

            avg_loss = total_loss / total_tokens

            if global_step % eval_interval == 0:
                train_loss = total_loss / total_tokens

                val_loss, perplexity = evaluate()

                elapsed = time.perf_counter() - start_time

                print(f"Step: {global_step}/{max_steps}")
                print(f"Train Loss: {train_loss:.4f}")
                print(f"Val Loss: {val_loss:.4f}")
                print(f"Perplexity: {perplexity:.4f}")
                print(f"Elapsed: {elapsed:.2f}s")

                print(
                    generate_text("Once upon a time")
                )

                print("-" * 60)

                total_loss = 0
                total_tokens = 0

                model.train()

            if global_step >= max_steps:
                break
    return avg_loss

train()