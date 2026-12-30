from typing import Annotated

from fastapi import APIRouter, Depends

from backend.schemas.generation import BlockRequest, HeadRequest, PromptRequest
from backend.services.inference import InferenceService, get_inference


router = APIRouter(prefix="/api/inspect", tags=["Inspector"])
Runtime = Annotated[InferenceService, Depends(get_inference)]


def prompt_data(body, runtime):
    return runtime.token_data(runtime.tokenizer.encode(body.prompt))


def tensor_data(tensors):
    return {name: tensor.tolist() for name, tensor in tensors.items()}


@router.post("/embeddings")
def embeddings(body: PromptRequest, runtime: Runtime):
    runtime.validate_inspection(body.prompt)
    with runtime.inspector_lock:
        values = runtime.inspector.get_embedding_activations(body.prompt)
    return {**prompt_data(body, runtime), **tensor_data(values)}


@router.post("/qkv")
def qkv(body: HeadRequest, runtime: Runtime):
    runtime.validate_inspection(body.prompt, body.block_idx, body.head_idx)
    with runtime.inspector_lock:
        x, q, k, v = runtime.inspector.get_qkv(body.prompt, body.head_idx, body.block_idx)
    return {
        **prompt_data(body, runtime),
        "block_idx": body.block_idx,
        "head_idx": body.head_idx,
        **tensor_data({"input": x, "q": q, "k": k, "v": v}),
    }


@router.post("/attention")
def attention(body: HeadRequest, runtime: Runtime):
    runtime.validate_inspection(body.prompt, body.block_idx, body.head_idx)
    with runtime.inspector_lock:
        values = runtime.inspector.get_attention_params(body.prompt, body.head_idx, body.block_idx)
    masked_scores = values.pop("masked_scores").tolist()
    # JSON has no infinity literal. Masked positions are null, with zero weights.
    for matrix in masked_scores:
        for index, row in enumerate(matrix):
            row[index + 1:] = [None] * (len(row) - index - 1)
    return {
        **prompt_data(body, runtime),
        "block_idx": body.block_idx,
        "head_idx": body.head_idx,
        "masked_scores": masked_scores,
        **tensor_data(values),
    }


def block_details(body, runtime, fields):
    runtime.validate_inspection(body.prompt, body.block_idx)
    with runtime.inspector_lock:
        values = runtime.inspector.inspect_block(body.prompt, body.block_idx)
    return {
        **prompt_data(body, runtime),
        "block_idx": body.block_idx,
        **tensor_data({name: values[name] for name in fields}),
    }


@router.post("/ffn")
def ffn(body: BlockRequest, runtime: Runtime):
    return block_details(
        body, runtime, ("ffn_input", "pre_activation", "post_activation", "projection_output", "ffn_output")
    )


@router.post("/residuals")
def residuals(body: BlockRequest, runtime: Runtime):
    return block_details(
        body, runtime, ("block_input", "attention_output", "attention_residual", "ffn_output", "ffn_residual")
    )


@router.post("/full")
def full(body: PromptRequest, runtime: Runtime):
    runtime.validate_inspection(body.prompt)
    with runtime.inspector_lock:
        inspector = runtime.inspector
        embeddings = inspector.get_embedding_activations(body.prompt)
        trace = inspector.inspect_forward(body.prompt)
    return {
        **prompt_data(body, runtime),
        "embeddings": tensor_data(embeddings),
        "blocks": [
            {"block_idx": block["block_idx"], "activations": tensor_data(block["activations"])}
            for block in trace["blocks"]
        ],
        "final_norm": trace["final_norm"].tolist(),
        "logits": trace["logits"].tolist(),
    }
