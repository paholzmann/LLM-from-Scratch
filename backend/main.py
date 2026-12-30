from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.routes import attention, generation, models, tokenizer, training
from backend.services.inference import ROOT, get_inference


app = FastAPI(
    title="LLM Playground API",
    description="Custom GPT Inference API",
    version="1.0.0",
)

app.include_router(models.router)
app.include_router(models.api_router)
app.include_router(tokenizer.router)
app.include_router(generation.router)
app.include_router(attention.router)
app.include_router(training.router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/health", tags=["System"], responses={503: {"description": "Model unavailable"}})
def playground_health():
    try:
        runtime = get_inference()
    except HTTPException as error:
        return JSONResponse(status_code=error.status_code, content={"status": "degraded", "model_ready": False})
    return {"status": "ok", "model_ready": True, "model_id": runtime.model_dir.name}


frontend_dist = ROOT / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="playground")
