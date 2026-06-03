from datasets import load_dataset
from pathlib import Path

OUTPUT_FILE = "data/input.txt"
TARGET_MB = 1000  # ~1GB

Path("data").mkdir(exist_ok=True)

dataset = load_dataset(
    "wikimedia/wikipedia",
    "20231101.en",
    split="train",
    streaming=True
)

target_bytes = TARGET_MB * 1024 * 1024
written = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for article in dataset:
        text = article["text"].strip()

        if not text:
            continue

        f.write(text + "\n\n")

        written += len(text.encode("utf-8"))

        if written >= target_bytes:
            break

print(f"Saved approximately {written/1024/1024:.2f} MB to {OUTPUT_FILE}")