from typing import Annotated

from pydantic import BaseModel, Field, StrictInt


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)


class PredictRequest(PromptRequest):
    top_k: int = Field(default=5, ge=1)


class GenerateRequest(PromptRequest):
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=1)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)


class EncodeRequest(BaseModel):
    text: str = Field(max_length=4096)


class DecodeRequest(BaseModel):
    token_ids: list[Annotated[StrictInt, Field(ge=0)]] = Field(max_length=4096)


class BlockRequest(PromptRequest):
    block_idx: int = Field(default=0, ge=0)


class HeadRequest(BlockRequest):
    head_idx: int = Field(default=0, ge=0)
