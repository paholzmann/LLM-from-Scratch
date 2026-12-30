from fastapi import APIRouter, Depends, HTTPException
from pathlib import Path
from typing import Annotated
import json

from backend.services.inference import InferenceService, get_inference

router = APIRouter(
    prefix="/models",
    tags=["Models"]
)

artifacts_dir = Path("artifacts")
api_router = APIRouter(prefix="/api/model", tags=["Model"])
Runtime = Annotated[InferenceService, Depends(get_inference)]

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


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


@api_router.get("/info")
def info(runtime: Runtime):
    model = runtime.model
    parameters = next(model.parameters())
    return {
        "model_id": runtime.model_dir.name,
        "config": {
            "vocab_size": runtime.tokenizer.vocab_size,
            "context_size": model.context_size,
            "embedding_dim": model.tok_emb.embedding_dim,
            "num_heads": runtime.config["num_heads"],
            "num_layers": len(model.blocks),
            "dropout": runtime.config.get("dropout", runtime.config.get("drouput")),
        },
        "parameter_count": parameter_count(model),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": str(parameters.device),
        "dtype": str(parameters.dtype),
    }


@api_router.get("/architecture")
def architecture(runtime: Runtime):
    model = runtime.model
    return {
        "type": "decoder_only_transformer",
        "embedding": {
            "type": "learned_token_and_position",
            "token_shape": list(model.tok_emb.weight.shape),
            "position_shape": list(model.pos_emb.weight.shape),
        },
        "blocks": [
            {
                "block_idx": index,
                "type": type(block).__name__,
                "attention": {
                    "type": "causal_multi_head_self_attention",
                    "num_heads": len(block.attention.heads),
                    "head_dim": block.attention.heads[0].query.out_features,
                },
                "normalization": "pre_layer_norm",
                "residual_connections": 2,
                "ffn": {
                    "hidden_dim": block.ffn.network[0].out_features,
                    "activation": type(block.ffn.network[1]).__name__,
                },
                "parameter_count": parameter_count(block),
            }
            for index, block in enumerate(model.blocks)
        ],
        "final_normalization": type(model.ln_final).__name__,
        "output": {"type": type(model.lm_head).__name__, "shape": list(model.lm_head.weight.shape)},
    }
