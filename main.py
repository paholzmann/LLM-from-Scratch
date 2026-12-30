from pathlib import Path
from src.training.transformer import TrainingGPT


train_path = Path("data/raw/train_100.txt")
val_path = Path("data/raw/val_20.txt")

TrainingGPT(
    train_path=train_path,
    val_path=val_path
).train()