from pathlib import Path
from src.training.transformer import TrainingGPT
from src.inference.model_loader import ModelLoader

# model_dir = Path("artifacts/gpt-test")
# train_path = Path("data/raw/train_100.txt")
# val_path = Path("data/raw/val_20.txt")

# TrainingGPT(
#     model_dir=model_dir,
#     train_path=train_path,
#     val_path=val_path
# ).train()

loader = ModelLoader()

loaded = loader.load(
    Path("artifacts/gpt-test")
)

print(loaded)