# MiniGPT evaluation data

Create a held-out file at data/evaluation/test.jsonl. Each non-empty line is one
evaluation example:

    {"category":"factual","messages":[{"role":"user","content":"What is 2 + 2?"}],"reference":"4"}

The messages array may contain a system instruction and prior user/assistant
turns, but it must end with a user message. Reference is the reference answer
used only for scoring. Use distinct conversations for training and evaluation;
never tune on the held-out evaluation answers.

Run:

    python evaluate_assistant.py --checkpoint artifacts/minigpt-sft.pt --tokenizer tokenizer.json --dataset data/evaluation/test.jsonl --output artifacts/evaluation-report.json

The harness uses greedy decoding and reports exact match, token F1, and
ROUGE-L F1, both overall and by category. The detailed JSON report contains
each prompt, reference, generated response, and score.

These overlap metrics are diagnostics, not a complete evaluation of an
assistant. Human review is still required for factuality, reasoning quality,
instruction compliance, safety, formatting, and whether an answer actually
solves the task. Keep a fixed test set for model comparisons and version it
with its provenance and license.
