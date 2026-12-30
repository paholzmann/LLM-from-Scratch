import torch
import json
from pathlib import Path


class ModelSaver:
    def __init__(self):
        pass

    def save_weights(
        self,
        model,
        model_dir: Path
    ):
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            model.state_dict(),
            model_dir / "model.pt"
        )

    def save_config(
        self,
        config: dict,
        model_dir: Path
    ):
        with open(model_dir / "config.json", "w") as f:
            json.dump(config, f, indent=4)


    def save_tokenizer(
        self,
        tokenizer,
        model_dir: Path
    ):
        with open(model_dir / "tokenizer.json", "w", encoding="utf-8") as f:
            json.dump(tokenizer.stoi, f, ensure_ascii=True, indent=4)

    def save_metrics(
        self,
        metrics: list[dict],
        model_dir: Path
    ):
        model_dir.mkdir(parents=True, exist_ok=True)
        with open(model_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)