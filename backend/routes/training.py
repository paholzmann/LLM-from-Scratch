from fastapi import APIRouter

from backend.services.inference import ROOT, model_directory, training_artifact
from src.training.transformer import DEFAULT_TRAINING_CONFIG


router = APIRouter(prefix="/api/training", tags=["Training"])


@router.get("/metrics")
def metrics():
    points = training_artifact("metrics")
    return {
        "model_id": model_directory().name,
        "metrics": points,
        "latest": points[-1] if points else None,
    }


@router.get("/config")
def config():
    checkpoint_config = training_artifact("config")
    parameters = {key: value for key, value in checkpoint_config.items() if key not in {"training", "dataset"}}
    if "drouput" in parameters:
        parameters.setdefault("dropout", parameters.pop("drouput"))
    return {
        "model_id": model_directory().name,
        "model_config": parameters,
        "training_config": checkpoint_config.get("training"),
        "current_trainer_defaults": DEFAULT_TRAINING_CONFIG,
    }


@router.get("/dataset")
def dataset():
    checkpoint_config = training_artifact("config")
    files = [
        {"name": file.name, "size_bytes": file.stat().st_size}
        for file in sorted((ROOT / "data" / "raw").glob("*.txt"))
        if file.is_file()
    ]
    return {
        "model_id": model_directory().name,
        "checkpoint_dataset": checkpoint_config.get("dataset"),
        "bundled_dataset_source": "roneneldan/TinyStories",
        "available_local_files": files,
    }
