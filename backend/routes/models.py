from fastapi import APIRouter, HTTPException
from pathlib import Path
import json

router = APIRouter(
    prefix="/models",
    tags=["Models"]
)

artifacts_dir = Path("artifacts")

def get_available_models():
    if not artifacts_dir.exists():
        return {}

    models = {}

    for path in artifacts_dir.iterdir():
        if not path.is_dir() or path.is_symlink():
            continue
        required_files = [
            "config.json",
            "metrics.json",
            "model.pt",
            "tokenizer.json"
        ]
        if all((path / file).is_file() for file in required_files):
            models[path.name] = path

        return models

@router.get("")
def list_models():
    models = get_available_models()
    return {
        "count": len(models),
        "models": sorted(models.keys())
    }

@router.get("/{model_id}")
def get_model(model_id: str):
    models = get_available_models()
    if model_id not in models:
        raise HTTPException(
            status_code=404,
            detail="Model not found"
        )
    model_path = models[model_id]
    config = json.loads(
        (model_path / "config.json").read_text(
            encoding="utf-8"
        )
    )
    model_size = (
        model_path / "model.pt"
    ).stat().st_size

    return {
        "model_id": model_id,
        "size_mb": round(model_size / 1024 ** 2, 2),
        "config": config
    }