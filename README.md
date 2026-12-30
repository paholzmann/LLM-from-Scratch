# LLM from Scratch

A small, character-level GPT implemented in PyTorch and exposed through an interactive React playground. The project follows the path from text tokenization and training to autoregressive generation and transformer inspection.

## What you can do

- Generate a continuation from an English prompt, stream the result, and adjust temperature, top-k, top-p, and output length.
- See the model's next-token probabilities before sampling and inspect the characters and token IDs in a prompt.
- Visualize causal attention with a layer and head selector.
- Explore embeddings, Q/K/V projections, FFN activations, residual connections, and training metrics through the FastAPI endpoints.

## Run locally

You need Python with PyTorch support and Node.js with npm. Run the backend commands from the repository root.

### 1. Set up Python and get a checkpoint

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

The playground looks for `artifacts/gpt-test` by default. A complete checkpoint contains `model.pt`, `config.json`, `tokenizer.json`, and `metrics.json`. Checkpoints are ignored by Git. If you have a compatible checkpoint in another directory, set `PLAYGROUND_MODEL_DIR` before starting the backend.

From a fresh clone, you can train a small model on the included [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) subsets.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.training.transformer import TrainingGPT; TrainingGPT(Path('artifacts/gpt-test'), Path('data/raw/train_100.txt'), Path('data/raw/val_20.txt')).train()"
```

The example trainer runs for 5,000 steps by default. For a quick smoke test, call `.train(max_steps=500)` instead. Use a separate output directory if you want to keep an existing checkpoint.

### 2. Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app
```

The API runs at http://127.0.0.1:8000. Open the [interactive API docs](http://127.0.0.1:8000/docs) for request schemas and examples. Check [model readiness](http://127.0.0.1:8000/api/health) if the playground shows **Offline**.

### 3. Start the React playground

In a second terminal, start from the repository root.

```powershell
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:5173. Vite proxies API requests to `http://127.0.0.1:8000`. Set `PLAYGROUND_API_URL` before starting Vite if your backend uses a different address.

To run the UI and API on one server, run `npm run build` inside `frontend/`, then restart FastAPI. Open http://127.0.0.1:8000 to use the built playground.

## API at a glance

| Area | Routes |
| --- | --- |
| System and model | `GET /api/health`, `GET /api/model/info`, `GET /api/model/architecture` |
| Tokenizer | `POST /api/tokenizer/encode`, `POST /api/tokenizer/decode`, `GET /api/tokenizer/vocabulary` |
| Inference | `POST /api/predict`, `POST /api/generate`, `POST /api/generate/stream` |
| Inspector | `POST /api/inspect/embeddings`, `POST /api/inspect/qkv`, `POST /api/inspect/attention`, `POST /api/inspect/ffn`, `POST /api/inspect/residuals`, `POST /api/inspect/full` |
| Training | `GET /api/training/metrics`, `GET /api/training/config`, `GET /api/training/dataset` |

Generate a continuation with PowerShell.

```powershell
$body = @{
    prompt = 'Once upon a time,'
    max_new_tokens = 64
    temperature = 0.8
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/generate' `
    -ContentType 'application/json' -Body $body
```

The streaming endpoint uses Server-Sent Events. It emits a `token` event for each generated token and a final `done` event. Inspector requests use zero-based `block_idx` and `head_idx` values.

## Model and limitations

The reference checkpoint has **112,256 parameters**, two transformer blocks, four attention heads per block, a 64-character context window, and a vocabulary of 66 entries. The model uses learned token and position embeddings, causal self-attention, residual connections, and GELU feed-forward layers.

The reference run reached a validation loss of about **1.50** and a character-level perplexity of **4.49** at step 5,000 on a small TinyStories split. The evaluation uses overlapping character windows. These numbers describe that run on its validation split.

The model is designed to continue short English story prompts. Its short context and character-level vocabulary limit coherence, and unfamiliar characters are encoded as `<UNK>`. The Attention view in the playground uses only the last context window when the prompt is longer than the model can inspect at once.

## Project layout

| Path | Purpose |
| --- | --- |
| `frontend/` | React playground and Vite configuration |
| `backend/` | FastAPI routes, request schemas, and inference service |
| `src/models/` | Bigram and attention baselines and the GPT implementation |
| `src/data/`, `src/tokenization/` | Dataset windows, download script, and character tokenizer |
| `src/training/`, `src/inference/` | Training, validation, checkpoint loading, and generation |
| `src/interpretability/` | Embeddings, attention, and forward-pass inspection |
