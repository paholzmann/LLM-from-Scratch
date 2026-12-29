

class Tokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {
            char: index
            for index, char in enumerate(self.chars)
        }
        self.itos = {
            index: char
            for index, char in enumerate(self.chars)
        }

    def encode(self, text):
        return [self.stoi[char] for char in text]

    def decode(self, tokens):
        return "".join(self.itos[token] for token in tokens)


if __name__ == "__main__":
    tokenizer = Tokenizer("Hello World!")
    tokens = tokenizer.encode("Hello")
    print(tokens)
    print(tokenizer.decode(tokens))
    print(tokenizer.vocab_size)