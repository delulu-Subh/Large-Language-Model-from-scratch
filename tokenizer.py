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

from array import array
import heapq
import json
import os
import uuid
import re
from collections import defaultdict
from numbers import Integral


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
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) → merged token ID
        self.vocab: dict[int, bytes] = {}              # ID → raw bytes
        self.special_tokens: dict[str, int] = {}       # token spelling → ID

    # ------------------------------------------------------------------
    # 1. TRAIN
    # ------------------------------------------------------------------

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn byte-level BPE merges with compact incremental pair indexes.

        The merge decisions and tie-breaking match the original full-rescan
        implementation. Position lists are represented by linked arrays rather
        than Python sets, reducing temporary memory while updating only pairs
        adjacent to each merge.
        """
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, Integral)
            or not 256 < vocab_size <= 65_536
        ):
            raise ValueError(
                "vocab_size must be an integer between 257 and 65,536 "
                "for uint16 token storage"
            )
        vocab_size = int(vocab_size)

        # C arrays keep token IDs and linked positions compact for large
        # tokenizer samples. The vocabulary is limited to uint16 in pretraining.
        token_ids = array("I", (value for value in text.encode("utf-8")))
        length = len(token_ids)
        self.vocab_size = vocab_size
        self.vocab = {index: bytes([index]) for index in range(256)}
        self.merges = {}
        self.special_tokens = {}

        if verbose:
            print(
                f"Training BPE: {length} bytes -> target vocab_size={vocab_size}"
            )
            print(f"Will perform up to {vocab_size - 256} merges.\n")

        if length < 2:
            print("Warning: ran out of pairs to merge early.")
            self.vocab_size = len(self.vocab)
            print(f"Training complete. Vocabulary size: {self.vocab_size}")
            return

        previous = array("i", (index - 1 for index in range(length)))
        following = array("i", (index + 1 for index in range(length)))
        following[-1] = -1
        alive = bytearray(b"\x01") * length

        # Each token position can be the left endpoint of at most one current
        # pair. Intrusive prev/next arrays store that position in its pair list.
        pair_previous = array("i", [-1]) * length
        pair_following = array("i", [-1]) * length
        pair_heads: dict[tuple[int, int], int] = {}
        pair_counts: dict[tuple[int, int], int] = {}

        for index in range(length - 1):
            pair = (token_ids[index], token_ids[index + 1])
            head = pair_heads.get(pair, -1)
            pair_previous[index] = -1
            pair_following[index] = head
            if head >= 0:
                pair_previous[head] = index
            pair_heads[pair] = index
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

        # Priority is highest frequency, then lexicographically highest pair,
        # matching max(counts, key=lambda p: (counts[p], p)).
        candidates: list[tuple[int, int, int, int, int]] = [
            (-count, -pair[0], -pair[1], pair[0], pair[1])
            for pair, count in pair_counts.items()
        ]
        heapq.heapify(candidates)

        def remove_pair(
            left: int, right: int, changed: set[tuple[int, int]]
        ) -> None:
            pair = (token_ids[left], token_ids[right])
            before = pair_previous[left]
            after = pair_following[left]

            if before >= 0:
                pair_following[before] = after
            else:
                pair_heads[pair] = after
            if after >= 0:
                pair_previous[after] = before

            count = pair_counts[pair] - 1
            if count == 0:
                del pair_counts[pair]
                del pair_heads[pair]
            else:
                pair_counts[pair] = count

            pair_previous[left] = -1
            pair_following[left] = -1
            changed.add(pair)

        def add_pair(
            left: int, right: int, changed: set[tuple[int, int]]
        ) -> None:
            pair = (token_ids[left], token_ids[right])
            head = pair_heads.get(pair, -1)
            pair_previous[left] = -1
            pair_following[left] = head
            if head >= 0:
                pair_previous[head] = left
            pair_heads[pair] = left
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
            changed.add(pair)

        for merge_index in range(vocab_size - 256):
            best_pair = None
            best_count = 0

            while candidates:
                neg_count, _neg_a, _neg_b, a, b = heapq.heappop(candidates)
                if pair_counts.get((a, b), 0) == -neg_count:
                    best_pair = (a, b)
                    best_count = -neg_count
                    break

            if best_pair is None:
                if verbose:
                    print("Warning: ran out of pairs to merge early.")
                break

            a, b = best_pair
            new_id = 256 + merge_index
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

            merge_positions: list[int] = []
            position = pair_heads.get(best_pair, -1)
            while position >= 0:
                merge_positions.append(position)
                position = pair_following[position]
            merge_positions.sort()

            changed_pairs: set[tuple[int, int]] = set()
            for left in merge_positions:
                if not alive[left]:
                    continue
                right = following[left]
                if right < 0 or not alive[right]:
                    continue
                if token_ids[left] != a or token_ids[right] != b:
                    continue

                before = previous[left]
                after = following[right]

                if before >= 0:
                    remove_pair(before, left, changed_pairs)
                remove_pair(left, right, changed_pairs)
                if after >= 0:
                    remove_pair(right, after, changed_pairs)

                token_ids[left] = new_id
                alive[right] = 0
                following[left] = after
                if after >= 0:
                    previous[after] = left

                if before >= 0:
                    add_pair(before, left, changed_pairs)
                if after >= 0:
                    add_pair(left, after, changed_pairs)

            # Push one fresh heap entry for each pair whose count changed.
            for pair in changed_pairs:
                count = pair_counts.get(pair, 0)
                if count:
                    heapq.heappush(
                        candidates,
                        (-count, -pair[0], -pair[1], pair[0], pair[1]),
                    )

            # Bound stale heap growth. Rebuilding is occasional and costs
            # O(number of distinct current pairs), not O(corpus length).
            if len(candidates) > max(10_000, 4 * len(pair_counts)):
                candidates = [
                    (-count, -pair[0], -pair[1], pair[0], pair[1])
                    for pair, count in pair_counts.items()
                ]
                heapq.heapify(candidates)

            if verbose:
                print(
                    f"  merge {merge_index + 1:4d}/{vocab_size - 256}: "
                    f"{best_pair} -> {new_id} "
                    f"(count={best_count}, token={self.vocab[new_id]!r})"
                )

        self.vocab_size = len(self.vocab)
        print(f"Training complete. Vocabulary size: {self.vocab_size}")

    # ------------------------------------------------------------------
    # 2. ENCODE
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Convert text to token IDs from UTF-8 text."""
        return self.encode_bytes(text.encode("utf-8"))

    def encode_bytes(self, data: bytes) -> list[int]:
        """Convert raw bytes to token IDs using merge-rank priority.

        A min-heap applies the lowest-rank available BPE merge first. Linked
        predecessor/successor arrays let us update only the two neighbours
        affected by each merge, avoiding a full sequence scan for every rank.
        This preserves the tokenizer's existing global byte-level merge order.
        """
        token_ids = list(data)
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
        # Structural tokens have no byte representation and are omitted from
        # rendered text. In particular, EOS is a generation boundary rather
        # than printable user content. Unknown IDs still fail loudly.
        special_ids = set(self.special_tokens.values())
        pieces: list[bytes] = []
        for token_id in ids:
            if token_id in self.vocab:
                pieces.append(self.vocab[token_id])
            elif token_id not in special_ids:
                raise KeyError(f"Unknown tokenizer token ID: {token_id}")
        return b"".join(pieces).decode("utf-8", errors="replace")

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
            # vocab_size remains the byte-BPE vocabulary size for backwards
            # compatibility. Special-token IDs are serialized separately.
            "vocab_size": self.vocab_size,
            "merges": merges_list,
            "vocab": vocab_list,
            "special_tokens": [
                [token, token_id]
                for token, token_id in self.special_tokens.items()
            ],
            "total_vocab_size": len(self),
        }

        destination = os.path.abspath(path)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        temporary = f"{destination}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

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

        if not isinstance(data, dict):
            raise ValueError("Tokenizer file must contain a JSON object")

        vocab_size = data.get("vocab_size")
        raw_merges = data.get("merges")
        raw_vocab = data.get("vocab")
        if type(vocab_size) is not int or not 256 <= vocab_size <= 65_536:
            raise ValueError(
                "Tokenizer vocab_size must be an integer between 256 and "
                "65,536 for uint16 token storage"
            )
        if not isinstance(raw_merges, list) or not isinstance(raw_vocab, list):
            raise ValueError("Tokenizer file must contain merges and vocab arrays")
        if len(raw_merges) != vocab_size - 256:
            raise ValueError(
                "Tokenizer merge count does not match vocab_size; "
                "the vocabulary may be incomplete"
            )

        vocab: dict[int, bytes] = {}
        for index, entry in enumerate(raw_vocab):
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or type(entry[0]) is not int
                or not isinstance(entry[1], str)
            ):
                raise ValueError(f"Tokenizer vocabulary entry {index} is malformed")
            token_id, encoded_bytes = entry
            if token_id in vocab:
                raise ValueError(f"Tokenizer vocabulary contains duplicate ID {token_id}")
            try:
                token_bytes = bytes.fromhex(encoded_bytes)
            except ValueError as exc:
                raise ValueError(
                    f"Tokenizer vocabulary entry {index} contains invalid hex bytes"
                ) from exc
            if not token_bytes:
                raise ValueError(f"Tokenizer vocabulary token {token_id} is empty")
            vocab[token_id] = token_bytes

        if set(vocab) != set(range(vocab_size)):
            raise ValueError(
                "Tokenizer vocabulary IDs must be contiguous from zero through "
                "vocab_size - 1"
            )

        for token_id in range(256):
            if vocab[token_id] != bytes((token_id,)):
                raise ValueError(
                    f"Tokenizer base-byte token {token_id} is missing or invalid"
                )

        merges: dict[tuple[int, int], int] = {}
        for index, entry in enumerate(raw_merges):
            if (
                not isinstance(entry, list)
                or len(entry) != 3
                or any(type(value) is not int for value in entry)
            ):
                raise ValueError(f"Tokenizer merge entry {index} is malformed")
            left, right, new_id = entry
            expected_id = 256 + index
            if new_id != expected_id:
                raise ValueError(
                    f"Tokenizer merge IDs must be sequential; expected "
                    f"{expected_id}, found {new_id}"
                )
            if not (0 <= left < new_id) or not (0 <= right < new_id):
                raise ValueError(
                    f"Tokenizer merge {index} references a token that is not "
                    "defined before the merge"
                )
            pair = (left, right)
            if pair in merges:
                raise ValueError(f"Tokenizer contains duplicate merge pair {pair}")
            if vocab[new_id] != vocab[left] + vocab[right]:
                raise ValueError(
                    f"Tokenizer vocabulary token {new_id} does not match merge "
                    f"{index} source bytes"
                )
            merges[pair] = new_id

        tok = cls()
        raw_special_tokens = data.get("special_tokens", [])
        if not isinstance(raw_special_tokens, list):
            raise ValueError("Tokenizer special_tokens must be an array")
        special_tokens: dict[str, int] = {}
        for index, entry in enumerate(raw_special_tokens):
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or not isinstance(entry[0], str)
                or not entry[0]
                or type(entry[1]) is not int
            ):
                raise ValueError(f"Tokenizer special-token entry {index} is malformed")
            spelling, token_id = entry
            if spelling in special_tokens:
                raise ValueError(f"Tokenizer contains duplicate special token {spelling!r}")
            if token_id != vocab_size + index:
                raise ValueError(
                    "Tokenizer special-token IDs must be contiguous immediately "
                    "after the byte-BPE vocabulary"
                )
            special_tokens[spelling] = token_id

        total_vocab_size = vocab_size + len(special_tokens)
        if total_vocab_size > 65_536:
            raise ValueError("Tokenizer vocabulary including special tokens exceeds uint16 capacity")
        saved_total = data.get("total_vocab_size", total_vocab_size)
        if type(saved_total) is not int or saved_total != total_vocab_size:
            raise ValueError("Tokenizer total_vocab_size does not match its token entries")

        tok = cls()
        tok.vocab_size = vocab_size
        tok.merges = merges
        tok.vocab = vocab
        tok.special_tokens = special_tokens

        print(f"Tokenizer loaded from {path}  (vocab_size={len(tok)})")
        return tok

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def add_special_token(self, spelling: str) -> int:
        """Reserve a non-byte token ID after the learned BPE vocabulary."""
        if not isinstance(spelling, str) or not spelling:
            raise ValueError("special token spelling must be a non-empty string")
        if spelling in self.special_tokens:
            return self.special_tokens[spelling]
        token_id = self.vocab_size + len(self.special_tokens)
        if token_id >= 65_536:
            raise ValueError("Tokenizer vocabulary including special tokens exceeds uint16 capacity")
        self.special_tokens[spelling] = token_id
        return token_id

    @property
    def eos_token_id(self) -> int | None:
        """Return the reserved end-of-document token ID, when present."""
        return self.special_tokens.get("<|endoftext|>")

    def __len__(self) -> int:
        """Number of byte-BPE and reserved special tokens."""
        return len(self.vocab) + len(self.special_tokens)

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