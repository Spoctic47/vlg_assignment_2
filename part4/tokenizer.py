"""A readable byte-level BPE tokenizer."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import regex

# GPT-style pre-tokenization: BPE cannot merge across these pieces.
PRETOKEN = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def _special_pattern(tokens):
    if "" in tokens:
        raise ValueError("Special tokens must be nonempty")
    return regex.compile("(" + "|".join(
        regex.escape(t) for t in sorted(tokens, key=len, reverse=True)
    ) + ")") if tokens else None


def _merge(word, pair):
    """Replace all non-overlapping occurrences of pair in a word."""
    result = []
    i = 0
    while i < len(word):
        if word[i:i + 2] == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(word[i])
            i += 1
    return tuple(result)


def train_bpe(input_path, vocab_size, special_tokens):
    special_tokens = list(dict.fromkeys(special_tokens))
    pattern = _special_pattern(special_tokens)
    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        if token.encode() not in vocab.values():
            vocab[len(vocab)] = token.encode()
    if vocab_size < len(vocab):
        raise ValueError("Vocabulary must fit all bytes and special tokens")

    text = Path(input_path).read_text(encoding="utf-8")
    parts = pattern.split(text)[::2] if pattern else [text]
    words = Counter(tuple(bytes([b]) for b in piece.encode())
                    for part in parts for piece in PRETOKEN.findall(part))

    word_list = list(words)
    freqs = list(words.values())

    # Count each adjacent pair once, and remember which words contain it.
    pairs = Counter()
    words_with = defaultdict(set)
    for i, word in enumerate(word_list):
        for pair in zip(word, word[1:]):
            pairs[pair] += freqs[i]
            words_with[pair].add(i)

    merges = []
    while len(vocab) < vocab_size and pairs:
        # Highest frequency wins; ties use the lexicographically larger pair.
        best = max(pairs, key=lambda pair: (pairs[pair], pair))
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]

        # Only words containing the best pair change, so only update those counts.
        for i in list(words_with[best]):
            old, new = word_list[i], _merge(word_list[i], best)
            for pair in zip(old, old[1:]):
                pairs[pair] -= freqs[i]
            for pair in zip(new, new[1:]):
                pairs[pair] += freqs[i]
                words_with[pair].add(i)
            word_list[i] = new
        pairs = +pairs  # drop pairs whose count fell to zero

    return vocab, merges


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = dict(vocab)
        self.token_ids = {token: i for i, token in vocab.items()}
        self.special_tokens = list(dict.fromkeys(special_tokens or []))
        self.pattern = _special_pattern(self.special_tokens)
        for token in self.special_tokens:
            raw = token.encode()
            if raw not in self.token_ids:
                i = max(self.vocab, default=-1) + 1
                self.vocab[i] = raw
                self.token_ids[raw] = i
        self.merge_ranks = {tuple(pair): i for i, pair in enumerate(merges)}
        self.cache = {}

    def _encode_piece(self, piece):
        if piece in self.cache:
            return self.cache[piece]
        word = tuple(bytes([b]) for b in piece.encode())
        while len(word) > 1:
            # Earlier learned merges have priority, not current frequency.
            best = min(zip(word, word[1:]),
                       key=lambda pair: self.merge_ranks.get(pair, float("inf")))
            if best not in self.merge_ranks:
                break
            word = _merge(word, best)
        ids = [self.token_ids[token] for token in word]
        if len(self.cache) < 4096:
            self.cache[piece] = ids
        return ids

    def encode(self, text):
        ids = []
        parts = self.pattern.split(text) if self.pattern else [text]
        for i, part in enumerate(parts):
            if i % 2:  # special tokens are indivisible
                ids.append(self.token_ids[part.encode()])
            else:
                for piece in PRETOKEN.findall(part):
                    ids.extend(self._encode_piece(piece))
        return ids

    def encode_iterable(self, iterable):
        # Encode chunk by chunk so memory use stays small. The end of the buffer
        # is kept for the next round, because the next chunk could still extend it.
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            cut = self._safe_cut(buffer)
            yield from self.encode(buffer[:cut])
            buffer = buffer[cut:]
        yield from self.encode(buffer)

    def _safe_cut(self, text):
        """Position up to which text encodes the same whatever comes after it."""
        cut = len(text)
        # The text may end with the start of a special token, like "<|endof".
        for token in self.special_tokens:
            for size in range(len(token) - 1, 0, -1):
                if text.endswith(token[:size]):
                    cut = min(cut, len(text) - size)
                    break
        # The last two pieces can still change (a word or a run of spaces may
        # continue in the next chunk), so cut before them.
        starts = [m.start() for m in PRETOKEN.finditer(text, 0, cut)]
        cut = starts[-2] if len(starts) >= 2 else 0
        # Never cut through the middle of a complete special token.
        if self.pattern:
            for match in self.pattern.finditer(text):
                if match.start() < cut < match.end():
                    cut = match.start()
        return cut

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        vocab = {"tokens_hex": {i: token.hex() for i, token in self.vocab.items()}}
        merges = [[a.hex(), b.hex()] for a, b in self.merge_ranks]
        (directory / "vocab.json").write_text(json.dumps(vocab))
        (directory / "merges.json").write_text(json.dumps(merges))

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        vocab = json.loads(Path(vocab_filepath).read_text(encoding="utf-8"))
        merge_text = Path(merges_filepath).read_text(encoding="utf-8")
        if "tokens_hex" in vocab:
            vocab = {int(i): bytes.fromhex(token) for i, token in vocab["tokens_hex"].items()}
            merges = [tuple(map(bytes.fromhex, pair)) for pair in json.loads(merge_text)]
        else:
            # Also support the GPT-2 vocabulary + text merges format.
            visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
            extra = [b for b in range(256) if b not in visible]
            decoder = {chr(b): b for b in visible}
            decoder.update({chr(256 + i): b for i, b in enumerate(extra)})

            def decode(token):
                return bytes(decoder[c] for c in token)

            vocab = {i: decode(token) for token, i in vocab.items()}
            lines = merge_text.splitlines()
            if lines and lines[0].startswith("#version"):
                lines = lines[1:]
            merges = [tuple(map(decode, line.split())) for line in lines if line.strip()]
        return cls(vocab, merges, special_tokens)
