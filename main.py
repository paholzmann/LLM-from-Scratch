from src.data.dataset import TextDataset
from src.tokenization.tokenizer import Tokenizer
from torch.utils.data import DataLoader
from pathlib import Path
import torch
from src.models.bigram import BigramLanguageModel
from src.models.attention import AttentionModel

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

# model = BigramLanguageModel(
#     vocab_size=vocab_size,
#     context_size=context_size,
#     embedding_dim=embedding_dim
# )


# optimizer = torch.optim.AdamW(
#     model.parameters(),
#     lr=0.01
# )

epochs = 20

# for epoch in range(epochs):
#     model.train()
#     total_loss = 0
#     total_tokens = 0

#     for x, y in dataloader:
#         logits, loss = model(x, y)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         total_loss += loss.item() * y.numel()
#         total_tokens += y.numel()

#     avg_loss = total_loss / total_tokens
#     print(
#         f"Epoch {epoch + 1} |"
#         f"Loss: {avg_loss:.4f}"
#     )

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


model = AttentionModel(
    vocab_size=vocab_size,
    context_size=context_size,
    embedding_dim=embedding_dim,
    num_heads=4
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    total_tokens = 0

    for x, y in dataloader:
        logits, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    avg_loss = total_loss / total_tokens
    print(
        f"Epoch {epoch + 1} |"
        f"Loss: {avg_loss:.4f}"
    )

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

print(generated_text)
