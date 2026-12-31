# MiniGPT — locally trained conversational language model

MiniGPT is a small GPT-style conversational assistant built around the
Transformer, tokenizer, training code, checkpoints, and inference runtime in
this repository. The web interface is a client of the local FastAPI service;
it does not call OpenAI, Gemini, Ollama, or another hosted LLM to generate
answers.

**Capability boundary:** the tracked checkpoint is a small next-token model,
not a ChatGPT-equivalent instruction-tuned assistant. A ChatGPT-style interface
does not grant a small model broad knowledge or reliable reasoning. No model
can be guaranteed to solve every possible question. MiniGPT's quality must be
measured on held-out tasks and will depend on its training data, architecture,
and compute budget.

## Implemented components

- Custom decoder-only GPT Transformer and byte-level BPE tokenizer.
- Incremental BPE training and heap-based BPE encoding that preserve the
  repository's merge ordering.
- Chunked pretraining tokenization, disk-backed token arrays, cache manifests,
  and reusable memory maps.
- Structured system/user/assistant conversation format.
- Assistant-only SFT with non-assistant labels masked, conversation-level
  train/validation split, overlapping context windows, deterministic
  token-weighted validation, and best-checkpoint saving.
- Restricted, backwards-compatible loading for the project's checkpoint
  format; new checkpoints store model configuration as a plain dictionary.
- Local multi-turn inference with top-k/top-p sampling, history truncation,
  end-of-turn stopping, and UTF-8-safe streaming.
- FastAPI service, SQLite conversation persistence, and Server-Sent Events.
- React + TypeScript chat interface with full-text conversation search,
  rename/delete/archive/restore, Markdown and code highlighting, copy,
  edit/resend, regenerate, stop, per-session system instructions, and
  generation settings.
- Checkpoint/hardware inspection and a reference-based assistant evaluation
  harness.

The chat delimiters are text sequences encoded using the existing BPE
vocabulary. They are not dedicated special-token IDs. Exact delimiter
spellings inside message content are backslash-escaped before tokenization to
avoid confusing content with role boundaries. The current checkpoint shape
and tokenizer are preserved, and SFT must teach the model the meaning of the
delimiters.

## Requirements

Python 3.11+ and PyTorch 2.4+ are required. Install the Python dependencies:

    python -m pip install -r requirements.txt

The frontend requires Node.js 24 or newer. Node.js 24 and 26 are supported LTS lines.

The tracked checkpoint and tokenizer are checkpoint_50mb.pt and
tokenizer.json. Their vocabulary size must match. Use the tokenizer that was
trained with the selected checkpoint; a matching vocabulary size alone does
not establish that two artifacts came from the same training run. New
pretraining and SFT checkpoints record the exact tokenizer-file SHA-256; the
CLI, API, evaluator, and inspector verify it. Legacy checkpoints without a
fingerprint remain loadable but are explicitly reported as unverified.

The bundled `checkpoint_50mb.pt` currently contains **1,065,728 parameters**
and has a **128-token context window**. This differs from the context length
used by a new pretraining configuration. Inspect the selected checkpoint
before choosing SFT, evaluation, or inference settings. The bundled checkpoint
is a base next-token model until an assistant-only SFT checkpoint is produced;
a successful training run does not by itself establish useful assistant
quality.

## Inspect the model and hardware

Run this before changing model size or training settings:

    python inspect_checkpoint.py --checkpoint checkpoint_50mb.pt --tokenizer tokenizer.json

The report includes parameter count, architecture, context length, tokenizer
vocabulary compatibility, checkpoint metadata, PyTorch version, and available
hardware. It loads the checkpoint on CPU and does not start training.

## Pretrain a model from scratch

Pretraining input is a JSONL file with one document per line. Each record must
contain a stable `id` and a `text` field. Do not concatenate unrelated
articles or conversations into one text record. The preprocessing pipeline
assigns complete documents deterministically to 80% training, 10% validation,
and 10% test partitions by SHA-256 of the document ID. It trains the BPE
vocabulary from training documents only, appends a reserved EOS token to each
document, and creates disk-backed token arrays plus per-document indexes.
Batch sampling remains inside a single indexed document. The test split is
never sampled by the optimizer; it is available through `get_batch("test", ...)`
for a final, separately invoked evaluation.

For a Wikipedia corpus, install the optional dataset dependency and stream
article records to JSONL:

    python -m pip install -r requirements-data.txt
    python download_data.py

For a reviewed OpenAssistant pretraining corpus, use the pinned OASST1 importer
described below; it emits one complete conversation tree per JSONL document.

Run the CPU-friendly smoke profile:

    python train.py --preset nano --max_iters 2000 --device cpu

The default configuration matches the repository's current compact model
(4 layers, 4 attention heads, 128 embedding dimensions, 512-token context).
Use --preset small to move to a larger architecture after checking available
RAM/VRAM:

    python train.py --preset small --device cuda

Architecture and training settings can be overridden independently, for
example:

    python train.py --n_layer 4 --n_head 4 --n_embd 128 --block_size 512 --batch_size 8 --max_iters 10000

Use --data_dir to choose the raw and tokenized data directory, and --checkpoint
and --tokenizer to choose artifact paths. Existing tokenizers must match the
requested total vocabulary size. Legacy tokenizer files remain readable; when
used for new pretraining, they are upgraded with a reserved EOS ID and the
effective model vocabulary is updated accordingly. Resume only with the same
model architecture and the same source corpus, tokenizer, and split settings:

    python train.py --resume --preset nano --device cpu

The cache manifest fingerprints the full JSONL source, tokenizer, split policy,
token arrays, and per-document indexes. A missing or mismatched manifest
forces preprocessing to rebuild instead of silently reusing stale token IDs.
The active configuration and architecture are saved with each checkpoint.
Inspect the resulting artifact before serving it:

    python inspect_checkpoint.py --checkpoint checkpoint.pt --tokenizer tokenizer.json

## Run local command-line chat

    python chat.py --checkpoint checkpoint_50mb.pt --tokenizer tokenizer.json

Commands:

- /reset clears the current conversation.
- /exit closes the session.

The existing pretraining checkpoint may generate incoherent or non-instructional
text. It must be instruction-fine-tuned before evaluating conversational
usefulness.

## Prepare instruction data and run SFT

See data/sft/README.md. Each JSONL row contains one conversation with system,
user, and assistant messages. Use high-quality, diverse, properly licensed
data and preserve its provenance. A reviewed English subset of OpenAssistant
OASST1 can be prepared with the included importer (Apache-2.0 dataset):

    python -m pip install -r requirements-data.txt
    python prepare_oasst1.py --max-conversations 5000 --output data/sft/train.jsonl

The importer filters deleted, unreviewed, non-English, and flagged messages;
selects one best-ranked complete path per conversation tree; and records
source revision and license metadata in each JSONL row. Review the resulting
data before training; automated labels do not replace human inspection.

Run a short smoke test first, then scale training:

    python sft.py --checkpoint checkpoint_50mb.pt --tokenizer tokenizer.json --dataset data/sft/train.jsonl --output artifacts/minigpt-sft.pt --steps 1000

The SFT pipeline masks system and user tokens from the loss. The model is
trained on assistant content and the assistant end-of-turn marker. Training
checkpoints include optimizer and RNG state. To resume an interrupted run,
reuse the same base checkpoint, tokenizer, dataset and fixed training settings,
add `--resume`, and increase the total step count:

    python sft.py --resume --checkpoint checkpoint_50mb.pt --tokenizer tokenizer.json --dataset data/sft/train.jsonl --output artifacts/minigpt-sft.pt --steps 5000

The resume path verifies artifact fingerprints and restores the saved optimizer
and random-number-generator state before continuing. The best-validation model
stays at the requested output path; a hidden `.resume.pt` sidecar beside it
stores the latest evaluated state for recovery, even when validation does not
improve.

## Evaluate instruction following

Create a held-out evaluation set as described in
data/evaluation/README.md, then run:

    python evaluate_assistant.py --checkpoint artifacts/minigpt-sft.pt --tokenizer artifacts/minigpt-tokenizer.json --dataset data/evaluation/test.jsonl --output artifacts/evaluation-report.json

The report includes overall and category-level exact match, token F1, and
ROUGE-L F1, plus individual model outputs. These reference-overlap metrics are
diagnostics, not a substitute for factuality checks or human evaluation.

Measure lexical repetition and phrase-loop behavior separately:

    python scripts/quality_diagnostics.py artifacts/sft-evaluation-report.json --output artifacts/repetition-diagnostics.json

The diagnostic reports per-example unique-token ratio, distinct n-gram ratio,
repeated n-gram rate, maximum n-gram frequency, and heuristic repetition flags.
Its default is a word-level 3-gram audit with a 0.35 repeated-occurrence
threshold. Short answers are handled separately when too few tokens exist to
form an n-gram. The flags are diagnostic heuristics, not an automatic model
quality decision. The trained-checkpoint acceptance workflow also applies a
separate minimum-quality gate to the held-out report and repetition diagnostics:

    python scripts/model_quality_gate.py --evaluation-report artifacts/sft-evaluation-report.json --repetition-report artifacts/repetition-diagnostics.json --output artifacts/quality-gate.json

The gate requires at least 50 held-out examples, at least 95% coverage, no more
than 1% empty outputs, no more than 35% repetition-flagged outputs, mean
repeated 3-gram rate at or below 0.25, mean unique-token ratio at or above 0.50,
and a verified tokenizer/checkpoint fingerprint. The thresholds are explicit
anti-degeneration safeguards; passing them does not certify factuality,
reasoning, instruction following, or safety. Human review remains required.

For a reproducible CPU experiment on GitHub Actions, the branch includes
the **MiniGPT OASST1 SFT** workflow. It pins the OpenAssistant OASST1 revision,
creates a reviewed English pretraining corpus and separate held-out validation
references, evaluates the bundled baseline, trains a corpus-specific 8,000-token
BPE vocabulary, and pretrains the `small` architecture (6 layers, 6 heads,
384-dimensional embeddings, 512-token context). It preserves the best
pretraining-validation checkpoint separately from the latest resumable
checkpoint, initializes assistant-only SFT from those best weights, and
evaluates the result on the separate validation split. The workflow uploads
the exact tokenizer, best and latest pretraining checkpoints, SFT checkpoint,
data provenance, and evaluation reports as a 30-day artifact.

The bounded CPU experiment uses up to 50,000 reviewed source messages for
pretraining, up to 5,000 eligible complete conversations for SFT, 5,000
pretraining steps with batch size 2, and 5,000 SFT steps with batch size 4.
Pretraining validation averages 20 batches every 500 steps; recovery checkpoints
are saved every 1,000 steps and progress is logged every 50 steps. The tokenizer
is trained from the reviewed pretraining corpus with an 8,000-token target
vocabulary. The workflow's manual-dispatch defaults and push-event defaults are
kept aligned. Actual eligible message/conversation counts are recorded in the
preparation reports. The inputs enforce conservative upper bounds for
GitHub-hosted runners. This is a small research experiment, not a claim of
production assistant quality. Review the held-out outputs and failure cases
before treating the checkpoint as a useful assistant.

## Run the local web application

Start the API from the repository root:

    python -m pip install -r requirements.txt
    uvicorn api.main:app --host 127.0.0.1 --port 8000

In a second terminal:

    cd frontend
    npm install
    npm run dev

Open http://127.0.0.1:5173. Vite proxies /api requests to FastAPI. The API
loads checkpoint_50mb.pt and tokenizer.json by default. Override them
with MINIGPT_CHECKPOINT and MINIGPT_TOKENIZER, or choose the execution
device with MINIGPT_DEVICE=cpu|cuda|mps.

### Load the assistant-tuned checkpoint

After the **MiniGPT OASST1 SFT** workflow succeeds, download its
`minigpt-oasst1-sft-<run-number>` artifact from the GitHub Actions run summary.
Extract `minigpt-sft.pt` and `minigpt-tokenizer.json` into the repository's
`artifacts/` directory. The tokenizer is generated from the same reviewed
OASST1 corpus used for pretraining; do not substitute the tracked
`tokenizer.json`. The runtime verifies its SHA-256 fingerprint against the
checkpoint.

In Windows PowerShell, set the trained checkpoint before starting the API:

    $env:MINIGPT_CHECKPOINT = "artifacts/minigpt-sft.pt"
    $env:MINIGPT_TOKENIZER = "artifacts/minigpt-tokenizer.json"
    $env:MINIGPT_DEVICE = "cpu"
    uvicorn api.main:app --host 127.0.0.1 --port 8000

For a production frontend bundle served by FastAPI:

    cd frontend
    npm install
    npm run build
    cd ..
    uvicorn api.main:app --host 127.0.0.1 --port 8000

Conversation data is stored in instance/minigpt.sqlite3 by default.
Override this with MINIGPT_DB_PATH.

Use the download icon beside any conversation in the history sidebar to export
its complete message history as a portable JSON attachment. The API endpoint
`GET /api/conversations/{conversation_id}/export` returns a versioned
`minigpt-conversation` document containing the conversation metadata and
ordered user/assistant messages. Export is read-only and does not modify the
stored conversation.

This initial web application is for local, single-user use only. It does not
implement authentication or multi-user isolation. Keep the API bound to
127.0.0.1; do not expose it to an untrusted network.

## Run with Docker Compose

The repository includes a CPU-first container setup. It builds the React
frontend into the FastAPI image, loads the tracked local checkpoint, and stores
conversation history in a named Docker volume.

Build and start:

    docker compose up --build

Open http://127.0.0.1:8000. The published port is bound to localhost only.
Conversation history survives container replacement in the
`minigpt-data` volume. The host `artifacts/` directory is mounted read-only
at `/models`, so a locally fine-tuned checkpoint can be selected without
rebuilding the image.

To use an SFT checkpoint, copy `.env.example` to `.env` and set:

    MINIGPT_CHECKPOINT=/models/minigpt-sft.pt
    MINIGPT_TOKENIZER=/app/tokenizer.json

Then rebuild/recreate the container:

    docker compose up -d --force-recreate

Stop the application:

    docker compose down

To remove the persisted conversations as well:

    docker compose down --volumes

This first container profile uses CPU inference. For CUDA or Apple MPS
acceleration, run MiniGPT directly in the matching host Python environment and
set `MINIGPT_DEVICE=cuda` or `MINIGPT_DEVICE=mps`.

## Automated tests

Run the Python suite:

    python -m pytest -q

The GitHub Actions workflow checks Python 3.11 and 3.12 on Linux, Python 3.12
and 3.13 on Windows, the frontend TypeScript/Vite production build, and the
Docker Compose configuration.

## Current limitations and next milestones

- No web search, RAG, file/document chat, tools, vision, audio, or external LLM
  fallback.
- No authentication or multi-user SaaS support.
- The current context length and tokenizer constrain prompt and response size.
- The existing checkpoint has not been shown to be a capable general assistant.
- Reference metrics do not establish factual accuracy, complex reasoning, or
  safe behavior.
- Large-scale pretraining, high-quality instruction data, safety evaluation,
  performance profiling, and deployment hardening remain future work.

The engineering sequence is: validate the current checkpoint; curate licensed
pretraining and SFT data; train and benchmark; improve the tokenizer/model
based on measured bottlenecks; then harden and deploy the local application.
