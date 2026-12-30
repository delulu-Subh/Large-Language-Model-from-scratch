"""
tokenizer.py  —  Byte-Pair Encoding (BPE) Tokenizer from scratch
=================================================================
What this file does:
  1. BPETokenizer.train()  – learn a vocabulary from raw text
  2. BPETokenizer.encode() – turn a string into a list of token IDs
  3. BPETokenizer.decode() – turn token IDs back into a string
  4. save() / load()       – persist the vocabulary to a JSON file

How BPE works (plain English):
  - Start with every single byte (0-255) as its own token.
  - Count all adjacent token pairs in the training text.
  - Merge the most frequent pair into one new token.
  - Repeat until we have reached our target vocabulary size.
  - The result: common words become single tokens, rare words
    are split into smaller sub-word pieces.

Usage:
    from tokenizer import BPETokenizer

    tok = BPETokenizer()
    tok.train("my corpus text here...", vocab_size=500)
    ids = tok.encode("hello world")   # → list of ints
    text = tok.decode(ids)            # → "hello world"
    tok.save("my_tokenizer.json")

    # Later:
    tok2 = BPETokenizer.load("my_tokenizer.json")
"""

import heapq
import json
import re
from collections import defaultdict


# ---------------------------------------------------------------------------
# Helper: count every adjacent pair in a list of token IDs
# ---------------------------------------------------------------------------

def _get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """
    Given [1, 2, 3, 2, 3], return {(1,2):1, (2,3):2, (3,2):1}
    We use this to find the most frequent adjacent pair.
    """
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1
    return counts


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """
    Replace every occurrence of (pair[0], pair[1]) in ids with new_id.

    Example:
        ids     = [1, 2, 3, 2, 3]
        pair    = (2, 3)
        new_id  = 99
        result  = [1, 99, 99]
    """
    result = []
    i = 0
    while i < len(ids):
        # Check if the current position starts our target pair
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            result.append(new_id)
            i += 2          # skip both tokens of the pair
        else:
            result.append(ids[i])
            i += 1
    return result


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class BPETokenizer:
    """
    A minimal but complete Byte-Pair Encoding tokenizer.

    Attributes:
        vocab_size  (int)              : total number of tokens
        merges      (dict)             : pair → merged token ID
        vocab       (dict)             : token ID → bytes
    """

    def __init__(self) -> None:
        # These are filled in by train() or load()
        self.vocab_size: int = 0
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) → new_id
        self.vocab: dict[int, bytes] = {}              # id → raw bytes

    # ------------------------------------------------------------------
    # 1. TRAIN
    # ------------------------------------------------------------------

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """
        Learn BPE merges from a raw text string.

        Args:
            text        : the training corpus (any amount of text)
            vocab_size  : how many tokens you want in total.
                          Must be > 256 (we always start with 256 base bytes).
            verbose     : if True, print each merge as it happens

        The method populates self.merges and self.vocab.
        """
        assert vocab_size > 256, "vocab_size must be greater than 256 (the 256 base bytes)"

        self.vocab_size = vocab_size

        # Step 1: Convert the entire text to a flat list of byte values (0-255).
        #         Every character is broken into its UTF-8 bytes, so this
        #         works for any language or emoji.
        ids: list[int] = list(text.encode("utf-8"))

        # Step 2: Bootstrap the vocabulary with the 256 single-byte tokens.
        #         Token ID n  →  the single byte with value n.
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}

        # How many merge operations do we need?
        num_merges = vocab_size - 256

        if verbose:
            print(f"Training BPE: {len(ids)} bytes → target vocab_size={vocab_size}")
            print(f"Will perform {num_merges} merges.\n")

        # Step 3: Greedy merge loop
        for merge_idx in range(num_merges):

            # Count every adjacent pair
            pair_counts = _get_pair_counts(ids)

            if not pair_counts:
                # Edge case: very short text, nothing left to merge
                print("Warning: ran out of pairs to merge early.")
                break

            # Pick the pair with the highest count
            # (ties broken by the pair value itself, for reproducibility)
            best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
            best_count = pair_counts[best_pair]

            # The new token ID is simply the next integer after existing vocab
            new_id = 256 + merge_idx

            # Record the merge rule
            self.merges[best_pair] = new_id

            # The new token's byte representation = concatenation of its two children
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Apply the merge everywhere in our working list
            ids = _merge_pair(ids, best_pair, new_id)

            if verbose:
                new_token_str = self.vocab[new_id]
                print(
                    f"  merge {merge_idx + 1:4d}/{num_merges}: "
                    f"{best_pair} → {new_id}  "
                    f"(count={best_count}, token={new_token_str})"
                )

        print(f"Training complete. Vocabulary size: {len(self.vocab)}")

    # ------------------------------------------------------------------
    # 2. ENCODE
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Convert text to token IDs using merge-rank priority.

        A min-heap applies the lowest-rank available BPE merge first. Linked
        predecessor/successor arrays let us update only the two neighbours
        affected by each merge, avoiding a full sequence scan for every rank.
        This preserves the tokenizer's existing global byte-level merge order.
        """
        token_ids = list(text.encode("utf-8"))
        length = len(token_ids)
        if length < 2 or not self.merges:
            return token_ids

        previous = [index - 1 for index in range(length)]
        following = [index + 1 for index in range(length)]
        following[-1] = -1
        alive = bytearray(b"\x01") * length

        # Heap entries are (merge_rank, left_node_index). Stale entries are
        # discarded after checking the current linked-list adjacency.
        candidates: list[tuple[int, int]] = []
        for index in range(length - 1):
            rank = self.merges.get((token_ids[index], token_ids[index + 1]))
            if rank is not None:
                heapq.heappush(candidates, (rank, index))

        while candidates:
            rank, left = heapq.heappop(candidates)
            if not alive[left]:
                continue

            right = following[left]
            if right < 0 or not alive[right]:
                continue
            if self.merges.get((token_ids[left], token_ids[right])) != rank:
                continue

            before = previous[left]
            after = following[right]

            # Merge left+right into the new token ID at the left node.
            token_ids[left] = rank
            alive[right] = 0
            following[left] = after
            if after >= 0:
                previous[after] = left

            # Only the two newly adjacent pairs can have changed.
            if before >= 0:
                new_rank = self.merges.get((token_ids[before], token_ids[left]))
                if new_rank is not None:
                    heapq.heappush(candidates, (new_rank, before))
            if after >= 0:
                new_rank = self.merges.get((token_ids[left], token_ids[after]))
                if new_rank is not None:
                    heapq.heappush(candidates, (new_rank, left))

        # Node zero is never removed; every merge keeps its left node.
        result: list[int] = []
        index = 0
        while index >= 0:
            result.append(token_ids[index])
            index = following[index]
        return result

    # ------------------------------------------------------------------
    # 3. DECODE
    # ------------------------------------------------------------------

    def decode(self, ids: list[int]) -> str:
        """
        Convert a list of token IDs back into a string.

        Args:
            ids : list of integer token IDs (output of encode)

        Returns:
            the decoded string

        Note: bytes that don't form valid UTF-8 are replaced with '?'
              (this can happen at document boundaries).
        """
        # Look up each ID's byte representation and concatenate
        raw_bytes: bytes = b"".join(self.vocab[i] for i in ids)

        # Decode from UTF-8, replacing any invalid byte sequences
        return raw_bytes.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # 4. SAVE
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Persist the tokenizer to a JSON file so you can reload it later
        without retraining.

        The file stores:
          - vocab_size
          - merges  : list of [a, b, new_id] triples
          - vocab   : list of [id, hex_bytes] pairs
        """
        # JSON can't store tuples as dict keys, so we serialise merges
        # as a list of [a, b, new_id] triples.
        merges_list = [[a, b, new_id] for (a, b), new_id in self.merges.items()]

        # Bytes aren't JSON-serialisable, so we store them as hex strings.
        vocab_list = [[token_id, token_bytes.hex()] for token_id, token_bytes in self.vocab.items()]

        data = {
            "vocab_size": self.vocab_size,
            "merges": merges_list,
            "vocab": vocab_list,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        print(f"Tokenizer saved to {path}")

    # ------------------------------------------------------------------
    # 5. LOAD
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """
        Restore a tokenizer from a previously saved JSON file.

        Args:
            path : path to the .json file created by save()

        Returns:
            a ready-to-use BPETokenizer instance
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tok = cls()
        tok.vocab_size = data["vocab_size"]

        # Rebuild merges dict: [a, b, new_id] → {(a,b): new_id}
        tok.merges = {(a, b): new_id for a, b, new_id in data["merges"]}

        # Rebuild vocab dict: [id, hex_str] → {id: bytes}
        tok.vocab = {token_id: bytes.fromhex(hex_str) for token_id, hex_str in data["vocab"]}

        print(f"Tokenizer loaded from {path}  (vocab_size={tok.vocab_size})")
        return tok

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of tokens in the vocabulary."""
        return len(self.vocab)

    def __repr__(self) -> str:
        return f"BPETokenizer(vocab_size={self.vocab_size}, merges={len(self.merges)})"


# ---------------------------------------------------------------------------
# Quick demo — runs when you execute this file directly
#   python tokenizer.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_text = (
        "Hello! This is a simple test of our BPE tokenizer. "
        "BPE stands for Byte-Pair Encoding. "
        "It learns to merge the most common pairs of characters. "
        "The more text you train on, the better the vocabulary. "
        "Common words like 'the' and 'is' will become single tokens. "
        "Rare words will be split into smaller sub-word pieces. "
    ) * 20   # repeat to give the trainer enough frequency signal

    print("=" * 60)
    print("BPE Tokenizer — quick demo")
    print("=" * 60)

    # ── Train ──────────────────────────────────────────────────────────
    tok = BPETokenizer()
    tok.train(sample_text, vocab_size=320, verbose=True)

    # ── Encode / Decode round-trip ─────────────────────────────────────
    test = "Hello, BPE tokenizer!"
    ids = tok.encode(test)
    decoded = tok.decode(ids)

    print(f"\nOriginal : {test!r}")
    print(f"Token IDs: {ids}")
    print(f"Decoded  : {decoded!r}")
    print(f"Round-trip OK: {test == decoded}")

    # ── Compression ratio ──────────────────────────────────────────────
    raw_bytes = len(test.encode("utf-8"))
    print(f"\nRaw bytes : {raw_bytes}")
    print(f"Tokens    : {len(ids)}")
    print(f"Compression ratio: {raw_bytes / len(ids):.2f}x")

    # ── Save & reload ──────────────────────────────────────────────────
    tok.save("tokenizer.json")
    tok2 = BPETokenizer.load("tokenizer.json")
    assert tok2.decode(tok2.encode(test)) == test
    print("Save/load round-trip: OK")