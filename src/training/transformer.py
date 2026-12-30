import torch
import time
import math
from pathlib import Path


from src.data.dataset import TextDataset
from src.tokenization.tokenizer import Tokenizer
from torch.utils.data import DataLoader
from src.models.transformer import GPT
from src.utils.model_saver import ModelSaver

class TrainingGPT:
    def __init__(
        self,
        model_dir: Path,
        train_path: Path,
        val_path: Path,
        context_size: int = 64,
        embedding_dim: int = 64,
        batch_size: int = 8,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1
    ):

        self.metrics = []
        self.model_dir = model_dir
        self.model_saver = ModelSaver()

        self.train_text = Path(train_path).read_text(encoding="utf-8")
        self.val_text = Path(val_path).read_text(encoding="utf-8")

        self.tokenizer = Tokenizer(self.train_text)
        self.vocab_size = self.tokenizer.vocab_size

        train_tokens = self.tokenizer.encode(self.train_text)
        val_tokens = self.tokenizer.encode(self.val_text)

        train_dataset = TextDataset(
            tokens=train_tokens,
            context_size=context_size
        )
        val_dataset = TextDataset(
            tokens=val_tokens,
            context_size=context_size
        )
        self.train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        self.val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=batch_size,
            shuffle=False
        )


        self.x_train, self.y_train = next(iter(self.train_loader))
        self.x_val, self.y_val = next(iter(self.val_loader))

        self.model = GPT(
            vocab_size=self.vocab_size,
            context_size=context_size,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout
        )
        self.optimizer = torch.optim.AdamW(
            list(self.model.parameters()),
            lr=0.0003
        )

        self.config = {
            "vocab_size": self.vocab_size,
            "context_size": context_size,
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "drouput": dropout
        }

    def train(
        self,
        max_steps: int = 5000,
        eval_interval: int = 500,
    ):
        global_step = 0
        total_loss = 0
        total_tokens = 0
        start_time = time.perf_counter()
        self.model.train()
        while global_step < max_steps:

            for x, y in self.train_loader:

                self.optimizer.zero_grad()

                logits, loss = self.model(x, y)

                loss.backward()

                self.optimizer.step()
                global_step += 1

                total_loss += loss.item() * y.numel()
                total_tokens += y.numel()

                avg_loss = total_loss / total_tokens

                if global_step % eval_interval == 0:
                    train_loss = total_loss / total_tokens

                    val_loss, perplexity = self.evaluate()

                    elapsed = time.perf_counter() - start_time

                    self.metrics.append({
                        "step": global_step,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "avg_loss": avg_loss,
                        "perplexity": perplexity,
                        "elapsed_time": elapsed
                    })

                    print(f"Step: {global_step}/{max_steps}")
                    print(f"Train Loss: {train_loss:.4f}")
                    print(f"Val Loss: {val_loss:.4f}")
                    print(f"Perplexity: {perplexity:.4f}")
                    print(f"Elapsed: {elapsed:.2f}s")

                    print(
                        self.generate_text("Once upon a time")
                    )

                    print("-" * 60)

                    total_loss = 0
                    total_tokens = 0

                    self.model.train()

                if global_step >= max_steps:
                    break
        self.save_model()
        return avg_loss

    @torch.no_grad()
    def evaluate(
        self
    ):
        self.model.eval()
        total_loss = 0
        total_tokens = 0

        for x, y in self.val_loader:
            logits, loss = self.model(x, y)
            num_tokens = y.numel()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        return avg_loss, perplexity


    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 200
    ):
        self.model.eval()

        context = torch.tensor(
            self.tokenizer.encode(prompt),
            dtype=torch.long
        ).unsqueeze(0)

        generated = self.model.generate(
            context,
            max_new_tokens=max_new_tokens
        )

        return self.tokenizer.decode(
            generated[0].tolist()
        )

    def save_model(
        self
    ):
        self.model_saver.save_weights(
            self.model,
            self.model_dir
        )
        self.model_saver.save_config(
            self.config,
            self.model_dir
        )
        self.model_saver.save_tokenizer(
            self.tokenizer,
            self.model_dir
        )
        self.model_saver.save_metrics(
            self.metrics,
            self.model_dir
        )