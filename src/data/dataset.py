import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(
        self,
        tokens,
        context_size
    ):
        self.tokens = torch.tensor(
            tokens,
            dtype=torch.long
        )
        self.context_size = context_size
        if not 1 <= context_size < len(tokens):
            raise ValueError("Invalid Context size")

    def __len__(self):
        return len(self.tokens) - self.context_size

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        window = self.tokens[
            index : index + self.context_size + 1
        ]
        x = window[:-1]
        y = window[1:]
        return x, y