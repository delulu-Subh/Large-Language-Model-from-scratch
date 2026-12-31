# MiniGPT supervised fine-tuning data

Place JSONL conversation data in data/sft/train.jsonl. Each non-empty line must
be one JSON object with a messages array:

    {"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Explain a Python list."},{"role":"assistant","content":"A list is an ordered, mutable collection..."}]}

Supported roles are system, user, and assistant. A system message may appear
only first. Keep user questions and assistant answers high quality, factual,
diverse, and licensed for this use. Exclude personal data, secrets, spam,
low-quality synthetic conversations, and examples whose answers you cannot
verify.

The trainer splits at the conversation level and masks system/user tokens from
the loss. It learns from assistant content and the assistant end-of-turn marker.

SFT writes the best validation checkpoint atomically. A hidden recovery
sidecar beside the output stores the latest evaluated model, optimizer and
random-number-generator state, even when validation does not improve. To
continue an interrupted run, reuse the same base checkpoint, tokenizer,
dataset, and training settings, add `--resume`, and set `--steps` to a
larger total step count. For example:

    python sft.py --resume --checkpoint checkpoint_50mb.pt --tokenizer tokenizer.json --dataset data/sft/train.jsonl --output artifacts/minigpt-sft.pt --steps 5000

Resume validates the base checkpoint, tokenizer, dataset fingerprint, and
training configuration before restoring the latest recovery checkpoint. The
requested output file remains the best-validation model for inference.
A tiny sample file is intentionally not bundled: a few demonstrations do not
produce a capable general assistant. Track data provenance, license, filtering,
train/validation counts, and evaluation results for every real dataset.
