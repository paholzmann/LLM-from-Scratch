import torch
import json
from pathlib import Path

from src.tokenization.tokenizer import Tokenizer
from src.models.transformer import GPT

class ModelLoader:
    def __init__(
        self
    ):
        pass

    def load_config(
        self,
        model_dir: Path
    ):
        with open(model_dir / "config.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def load_metrics(
        self,
        model_dir: Path
    ):
        with open(model_dir / "metrics.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def load_tokenizer(
        self,
        model_dir: Path
    ):
        with open(model_dir / "tokenizer.json", "r", encoding="utf-8") as f:
            stoi = json.load(f)
        return Tokenizer.from_vocab(stoi)

    def load_model(
        self,
        model_dir: Path,
        device: str = "cpu"
    ):
        config = self.load_config(model_dir)
        tokenizer = self.load_tokenizer(model_dir)

        model = GPT(
            vocab_size=tokenizer.vocab_size,
            context_size=config["context_size"],
            embedding_dim=config["embedding_dim"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            dropout=config["drouput"]
        )
        state_dict = torch.load(
            model_dir / "model.pt",
            map_location=device,
            weights_only=True
        )
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model

    def load(
        self,
        model_dir: Path,
        device: str = "cpu"
    ):
        return {
            "model": self.load_model(model_dir, device),
            "tokenizer": self.load_tokenizer(model_dir),
            "config": self.load_config(model_dir),
            "metrics": self.load_metrics(model_dir)
        }