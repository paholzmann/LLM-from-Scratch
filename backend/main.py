from fastapi import FastAPI
from backend.routes import models


app = FastAPI(
    title="LLM Playground API",
    description="Custom GPT Inference API",
    version="1.0.0"
)

app.include_router(models.router)

@app.get("/health")
def health():
    return {
        "status": "ok"
    }