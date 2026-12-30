import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.schemas.generation import GenerateRequest, PredictRequest
from backend.services.inference import InferenceService, get_inference


router = APIRouter(prefix="/api", tags=["Inference"])
Runtime = Annotated[InferenceService, Depends(get_inference)]


def generated_ids(body, runtime):
    generator = runtime.generator
    try:
        generator.validate_sampling(body.temperature, body.top_k, body.top_p)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return generator.generate_tokens(**body.model_dump())


@router.post("/predict")
def predict(body: PredictRequest, runtime: Runtime):
    if body.top_k > runtime.tokenizer.vocab_size:
        raise HTTPException(422, f"top_k must be at most {runtime.tokenizer.vocab_size}")
    token_ids = runtime.tokenizer.encode(body.prompt)
    logits = runtime.generator.next_token_logits(token_ids)[0]
    probabilities, ids = logits.softmax(dim=-1).topk(body.top_k)
    candidates = [
        {"token_id": i, "token": runtime.tokenizer.itos[i], "probability": probability}
        for i, probability in zip(ids.tolist(), probabilities.tolist())
    ]
    return {
        "context": runtime.token_data(token_ids[-runtime.model.context_size:]),
        "predictions": candidates,
    }


@router.post("/generate")
def generate(body: GenerateRequest, runtime: Runtime):
    token_ids = list(generated_ids(body, runtime))
    return {"text": runtime.tokenizer.decode(token_ids), **runtime.token_data(token_ids)}


def event(name, data):
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/generate/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def generate_stream(body: GenerateRequest, runtime: Runtime):
    ids = generated_ids(body, runtime)

    def stream():
        count = 0
        for token_id in ids:
            count += 1
            yield event("token", {"token_id": token_id, "text": runtime.tokenizer.itos[token_id]})
        yield event("done", {"generated_tokens": count})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
