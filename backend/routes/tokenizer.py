from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from backend.schemas.generation import DecodeRequest, EncodeRequest
from backend.services.inference import InferenceService, get_inference


router = APIRouter(prefix="/api/tokenizer", tags=["Tokenizer"])
Runtime = Annotated[InferenceService, Depends(get_inference)]


@router.post("/encode")
def encode(body: EncodeRequest, runtime: Runtime):
    return runtime.token_data(runtime.tokenizer.encode(body.text))


@router.post("/decode")
def decode(body: DecodeRequest, runtime: Runtime):
    if any(token_id not in runtime.tokenizer.itos for token_id in body.token_ids):
        raise HTTPException(422, "token_ids contains an ID outside the vocabulary")
    return {"text": runtime.tokenizer.decode(body.token_ids)}


@router.get("/vocabulary")
def vocabulary(runtime: Runtime):
    tokenizer = runtime.tokenizer
    return {
        "vocab_size": tokenizer.vocab_size,
        "unknown_token_id": tokenizer.unk_id,
        **runtime.token_data(list(range(tokenizer.vocab_size))),
    }
