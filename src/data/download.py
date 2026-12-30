from datasets import load_dataset
from pathlib import Path


def download_stories(split, limit, filename):
    dataset = load_dataset(
        "roneneldan/TinyStories",
        split=split,
        streaming=True
    )

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for story in dataset.take(limit):
            f.write(story["text"] + "\n\n")

    print(f"Saved: {path}")
    print(f"Size: {path.stat().st_size / 1024:.2f} KB")


download_stories("train", 50000, "data/raw/train_50000.txt")
download_stories("validation", 2000, "data/raw/val_2000.txt")