

class Tokenizer:
    def __init__(
        self, 
        text: str = None
    ):
        self.chars = ["<UNK>"] + sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {
            char: index
            for index, char in enumerate(self.chars)
        }
        self.itos = {
            index: char
            for index, char in enumerate(self.chars)
        }
        self.unk_id = self.stoi["<UNK>"]

    def encode(self, text):
        return [self.stoi.get(char, self.unk_id) for char in text]

    def decode(self, tokens):
        return "".join(self.itos[token] for token in tokens)

    @classmethod
    def from_vocab(
        cls,
        stoi: dict
    ):
        tokenizer = cls.__new__(cls)
        tokenizer.stoi = stoi
        tokenizer.itos = {
            idx: char
            for char, idx in stoi.items()
        }
        tokenizer.vocab_size = len(stoi)
        tokenizer.chars = [
            tokenizer.itos[i]
            for i in range(tokenizer.vocab_size)
        ]
        tokenizer.unk_id = stoi["<UNK>"]

        return tokenizer