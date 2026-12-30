# MiniGPT — language model from scratch

MiniGPT is a small, locally executed GPT-style language model built in this
repository. Its weights, tokenizer, training code, and inference runtime are
owned by this project. The chat runtime does not call OpenAI, Gemini, or another
hosted language model.

**Capability boundary:** the current checkpoint is a small next-token model,
not a general-purpose assistant. A ChatGPT-style interface does not make its
answers ChatGPT-equivalent. Instruction following depends on the quality,
quantity, and coverage of supervised fine-tuning data and must be measured.

## Current capabilities

- GPT-style decoder-only Transformer implemented in model.py.
- Custom byte-level BPE tokenizer in tokenizer.py.
- Existing corpus pretraining pipeline in train.py.
- Conversation serialization and assistant-only SFT in chat_format.py and sft.py.
- Local multi-turn command-line chat in chat.py.
- Top-k/top-p sampling and end-of-assistant-turn stopping.
- Backwards-compatible loading of this project's legacy GPTConfig checkpoint.

The role delimiters are text sequences encoded by the existing BPE tokenizer.
This keeps the current checkpoint shape and tokenizer intact. They are not
reserved tokenizer IDs yet; SFT must teach the model their meaning.

## Environment

Python 3.10+ is recommended. Install the existing dependencies:

    python -m pip install -r requirements.txt

Use the checkpoint and tokenizer that were trained together. The repository's
current tracked pair is checkpoint_50mb.pt and tokenizer.json.

## Run local chat

    python chat.py --checkpoint checkpoint_50mb.pt --tokenizer tokenizer.json

Commands inside the REPL:

- /reset clears the current conversation context.
- /exit closes the session.

The current checkpoint may produce incoherent text because the pretraining
pipeline alone does not teach instruction following. Fine-tune it before
judging the conversational product.

## Prepare instruction data

See data/sft/README.md. Each JSONL row represents one conversation with
system, user, and assistant messages.

## Run assistant-only supervised fine-tuning

    python sft.py --checkpoint checkpoint_50mb.pt --tokenizer tokenizer.json --dataset data/sft/train.jsonl --output artifacts/minigpt-sft.pt --steps 1000

The trainer creates a deterministic conversation-level train/validation split,
computes loss only on assistant output tokens, clips gradients, reports
validation loss, and saves the best validation checkpoint. Start with a small
curated dataset and short run to validate the pipeline before scaling up.

## Tests

    python -m pytest -q

## Current limitations

- No web search, RAG, tools, vision, audio, or external LLM fallback.
- No web frontend or account system yet; the current chat entry point is a
  local CLI.
- The existing context window and tokenizer constrain prompt length.
- A small model cannot reliably answer every possible question. It can
  hallucinate, lack current knowledge, and fail on complex reasoning.
- Useful quality requires substantial, diverse, properly licensed training
  data, hardware-appropriate experiments, held-out instruction benchmarks,
  and error analysis. Do not present low validation loss alone as proof of
  general assistant quality.

## Development sequence

1. Stabilize SFT and checkpoint compatibility.
2. Build a deterministic evaluation suite for helpfulness, factuality,
   instruction following, coding, refusal behavior, and multi-turn consistency.
3. Improve training data, tokenizer, context handling, and model capacity based
   on measured results.
4. Add a FastAPI service and a React/TypeScript chat frontend around this local
   inference engine.
5. Add deployment, monitoring, safety controls, and reproducible release
   artifacts.


## Run the local web application

Install the Python dependencies from the repository root, then start the API:

    python -m pip install -r requirements.txt
    uvicorn api.main:app --host 127.0.0.1 --port 8000

In a second terminal:

    cd frontend
    npm install
    npm run dev

Open http://127.0.0.1:5173. The Vite development server proxies /api requests
to the local FastAPI service. The API loads checkpoint_50mb.pt and tokenizer.json
by default. Override these paths with MINIGPT_CHECKPOINT and MINIGPT_TOKENIZER,
or set MINIGPT_DEVICE to cpu, cuda, or mps.

To serve a production frontend build from FastAPI:

    cd frontend
    npm install
    npm run build
    cd ..
    uvicorn api.main:app --host 127.0.0.1 --port 8000

The API persists conversation history in instance/minigpt.sqlite3 by default.
Override this with MINIGPT_DB_PATH. This first web release is intended for local,
single-user use only; it has no account or authentication layer. Keep the server
bound to 127.0.0.1 and do not expose it to an untrusted network.

The frontend loads only the local API and uses system fonts. No external
language-model provider or remote inference service is configured.
