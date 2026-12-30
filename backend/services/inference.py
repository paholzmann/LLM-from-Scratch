import logging
import os
from functools import cached_property, lru_cache
from pathlib import Path
from threading import Lock

from fastapi import HTTPException

from src.inference.generator import Generator
from src.inference.model_loader import ModelLoader
from src.interpretability.inspector import Inspector


ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)
_load_lock = Lock()


def model_directory():
    return ROOT / os.environ.get("PLAYGROUND_MODEL_DIR", "artifacts/gpt-test")


class InferenceService:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.generator = Generator(model_dir)
        self.inspector_lock = Lock()

    @cached_property
    def inspector(self):
        return Inspector(self.model_dir)

    @property
    def tokenizer(self):
        return self.generator.tokenizer

    @property
    def model(self):
        return self.generator.model

    @property
    def config(self):
        return self.generator.config

    def token_data(self, token_ids):
        return {"token_ids": token_ids, "tokens": [self.tokenizer.itos[i] for i in token_ids]}

    def validate_inspection(self, prompt, block_idx=0, head_idx=0):
        if len(prompt) > self.model.context_size:
            raise HTTPException(422, f"Inspector prompts may contain at most {self.model.context_size} characters")
        if block_idx >= len(self.model.blocks):
            raise HTTPException(422, "block_idx is outside the model's layers")
        if head_idx >= self.config["num_heads"]:
            raise HTTPException(422, "head_idx is outside the model's attention heads")


@lru_cache(maxsize=1)
def _load_inference(model_dir):
    return InferenceService(model_dir)


def get_inference():
    try:
        with _load_lock:
            return _load_inference(model_directory())
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        logger.warning("Playground model unavailable: %s", error)
        raise HTTPException(503, "Playground model is unavailable") from error


def training_artifact(kind):
    loader = ModelLoader()
    try:
        if kind == "metrics":
            return loader.load_metrics(model_directory())
        return loader.load_config(model_directory())
    except (OSError, ValueError) as error:
        logger.warning("Playground training artifact unavailable: %s", error)
        raise HTTPException(503, f"Training {kind} is unavailable") from error
