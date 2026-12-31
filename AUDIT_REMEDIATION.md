# Audit remediation record

This file maps the uploaded engineering audit to repository changes on
`feat/audit-remediation`. The audit's recommendations are treated as
regression requirements where applicable; already-correct Transformer
mathematics was preserved.

## Finding disposition

| Audit item | Disposition | Implementation |
|---|---|---|
| C1 — retain the entire token corpus in Python lists | Fixed | `train.py` writes token IDs incrementally to disk-backed `uint16` arrays. It holds one source document plus bounded token chunks, rather than a corpus-sized Python integer list. |
| C2 — repeated full-sequence BPE scans | Fixed before this remediation branch | `tokenizer.py` uses adjacent-pair updates with a heap for merges and encoding while preserving deterministic merge ordering. |
| H1 — missing document boundaries, leakage risk, and no test split | Fixed on this branch | JSONL records require stable document IDs; SHA-256 assigns whole documents to train/validation/test (80/10/10 by default); a reserved EOS ID terminates each document; per-document indexes constrain every sampled window to one document. The test split is evaluated only after optimization. |
| H2 — PyTorch restricted checkpoint loading | Fixed before this remediation branch | Checkpoint configuration is stored as primitive data and restricted loading is used; legacy configuration loading is explicit and scoped. |
| H3 — cache files trusted by existence/size alone | Fixed before this remediation branch; extended here | Cache signatures cover the JSONL source, tokenizer, storage version and split policy. Token and document-index files are checked against recorded SHA-256 digests and byte counts. |
| M1 — residual initialization omitted the MLP output projection | Fixed on this branch | Attention and MLP residual output projections both use the depth-scaled standard deviation; their biases remain zero-initialized. |
| M2 — resume did not preserve RNG and full training configuration | Fixed before this remediation branch | Checkpoints preserve CPU/accelerator/NumPy RNG state and training configuration; resume restores and validates that state. |
| M3 — streaming UTF-8 decoding corrupted split multibyte characters | Fixed before this remediation branch | Streaming generation uses an incremental UTF-8 decoder. |
| M4 — generation could run with dropout enabled; top-k threshold retained ties | Fixed on this branch | Generation boundaries require evaluation mode. Top-k uses an explicit index mask to keep exactly k tokens. EOS-aware stopping is supported for pretraining tokenizers. |
| M5 — manual quadratic attention score path | Fixed on this branch | Attention uses PyTorch scaled-dot-product attention. Cached decoding uses an explicit lower-right causal mask so cached query positions can attend to all valid prior keys. KV caching was already present. |
| M6 — Python batch construction and inaccurate throughput | Fixed on this branch | Batch windows are gathered vectorially from cached memory maps. Throughput uses `perf_counter`, actual completed updates, and CUDA synchronization around measured intervals. |
| Configuration duplication | Fixed before this remediation branch | The shared configuration module is the training configuration source of truth. |
| Default checkpoint filename mismatch | Fixed on this branch | CLI generation defaults to the repository's bundled `checkpoint_50mb.pt`. |

## Data format and commands

Pretraining input is UTF-8 JSONL. Every non-empty line must be an object
containing a stable string/integer `id` and a string `text`. The default
Wikipedia downloader writes `data/input.jsonl`; the OASST1 pretraining
preparer writes `data/pretraining/input.jsonl`. A flat text file is no longer
a valid pretraining corpus.

Run the small CPU smoke profile with:

```bash
python download_data.py
python train.py --preset nano --max_iters 2000 --device cpu
```

A completed pretraining run writes a `*.test-evaluation.json` report beside
its checkpoint. The report contains train, validation, and final held-out
test cross-entropy/perplexity plus checkpoint, tokenizer, source and test-split
fingerprints. The test partition is not used for gradient updates or
validation-based checkpoint selection.

## Regression coverage

The suite includes causal and cached-attention equivalence checks, residual
initialization checks, generation mode/EOS checks, tokenizer EOS/legacy-format
round trips, cache-provenance checks, deterministic document-level splits,
document-boundary sampling, UTF-8 streaming, checkpoint/RNG resume coverage,
and a fixed-batch overfit test that asserts finite gradients and a substantial
loss reduction.

CUDA throughput and memory benchmarks remain hardware-dependent. They are
not inferred from CPU CI results; run them on the target accelerator before
claiming a GPU performance improvement.
