"""Centered tokenization matching the attached model inference path."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

from ..sequences import AnnotatedSequence, Feature, SequencePair


def _pair_center_or_variant(pair: SequencePair, center: int | str | Feature) -> int | str | Feature:
    """Use a variant anchor only when both sequences lack the default TSS."""
    if not isinstance(center, str) or center in {"middle", "midpoint"}:
        return center
    if center == "tss" and all(seq.feature("tss", required=False) is None for seq in (pair.ref, pair.alt)):
        if all(pair.variant_features()):
            return "variant"
    pair.ref.resolve_center(center)
    pair.alt.resolve_center(center)
    return center


class _TokenRecords:
    """Dataclass descriptor that expands native encodings to a list once, on demand."""

    def __get__(self, instance, owner=None):
        if instance is None:
            # There is no default for the dataclass constructor argument.
            raise AttributeError("tokens")
        rows = instance.__dict__["tokens"]
        if callable(rows):
            rows = rows()
            instance.__dict__["tokens"] = rows
        return rows

    def __set__(self, instance, value):
        instance.__dict__["tokens"] = value


@dataclass
class TokenizedSequence:
    """DNA model inputs. Reading tokens materializes the public list of coordinate records."""

    input_ids: Any
    attention_mask: Any
    tokens: list[dict[str, Any]] = _TokenRecords()
    source: AnnotatedSequence
    center: int
    strand: str = "+"

    def __getstate__(self):
        # Keep pickles self-contained without serializing the tokenizer.
        return {**vars(self), "tokens": self.tokens}

    def as_model_inputs(self) -> dict[str, Any]:
        """Return tensors using the model's expected DNA input names."""

        return {
            "dna_input_ids": self.input_ids,
            "dna_attention_mask": self.attention_mask,
        }

    def token_at_sequence_position(self, position: int) -> int | None:
        """Return the model input position of the token covering ``position``."""

        for row in self.tokens:
            if int(row["start"]) <= position < int(row["end"]):
                return int(row["input_position"])
        return None

    def to_frame(self):
        """Return token records as a pandas DataFrame."""

        import pandas as pd

        return pd.DataFrame(self.tokens)


class CenteredTokenizer:
    """Tokenize a sequence around an anchor using the attached upstream/downstream split."""

    def __init__(
        self,
        dna_tokenizer: Any,
        dna_max_seq_len: int,
        token_len_for_fetch: int,
        num_before: int,
        cls_id: int | None = None,
        sep_id: int | None = None,
        pad_id: int | None = None,
    ) -> None:
        """Configure centered DNA tokenization and special token IDs."""

        self.dna_tokenizer = dna_tokenizer
        self.dna_max_seq_len = int(dna_max_seq_len)
        self.dna_max_seq_tokens = self.dna_max_seq_len - 2
        self.token_len_for_fetch = int(token_len_for_fetch)
        self.num_before = int(num_before)
        if not 0 <= self.num_before <= self.dna_max_seq_tokens or self.token_len_for_fetch <= 0:
            raise ValueError("Invalid upstream token budget or fetch length.")
        self.cls_id = dna_tokenizer.cls_token_id if cls_id is None else cls_id
        self.sep_id = dna_tokenizer.sep_token_id if sep_id is None else sep_id
        self.pad_id = dna_tokenizer.pad_token_id if pad_id is None else pad_id
        self._labels: dict[int, str] = {}

    @staticmethod
    def reverse_complement(sequence: str) -> str:
        """Return the reverse complement of a DNA sequence."""

        complement = str.maketrans("ACGTN", "TGCAN")
        return sequence.translate(complement)[::-1]

    def _encode_sides(self, sides: list[str], offsets: bool):
        """Encode both halves in one native call, releasing the GIL across rows."""
        backend = getattr(self.dna_tokenizer, "backend_tokenizer", None)
        if backend is not None and backend.padding is None and backend.truncation is None:
            encode = backend.encode_batch if offsets else getattr(backend, "encode_batch_fast", backend.encode_batch)
            for encoded in encode(sides, add_special_tokens=True):
                yield encoded.ids[1:-1], encoded
        else:
            for side in sides:
                encoded = self.dna_tokenizer.encode_plus(side, return_offsets_mapping=offsets)
                yield encoded["input_ids"][1:-1], encoded

    def _records(self, source: AnnotatedSequence, anchor: int, strand: str, parts) -> list[dict[str, Any]]:
        """Convert selected offsets to local coordinates without reordering model inputs."""
        direction = 1 if strand == "+" else -1
        rows = []
        for before, ids, encoded, start in parts:
            offsets = encoded["offset_mapping"] if isinstance(encoded, Mapping) else encoded.offsets
            # Offset zero belongs to CLS. A gap spans from the preceding end
            # even if that preceding token fell outside the selected window.
            lengths = []
            for j, token_id in enumerate(ids, start + 1):
                begin, end = offsets[j]
                if token_id == 5:
                    begin = offsets[j - 1][1]
                lengths.append(end - begin)

            left = before == (direction > 0)
            cursor = anchor - direction * sum(lengths) if before else anchor
            for token_id, length in zip(ids, lengths, strict=True):
                if token_id not in self._labels:
                    self._labels[token_id] = self.dna_tokenizer.decode([token_id])
                lo = cursor if direction > 0 else cursor - length
                hi = lo + length
                rows.append({
                    "token_id": token_id,
                    "token": self._labels[token_id],
                    "length": length,
                    "genomic_side": "left" if left else "right",
                    "input_position": len(rows) + 1,
                    "start": lo,
                    "end": hi,
                    "center": (lo + hi) / 2,
                    "feature_names": [f.name for f in source.features_overlapping(lo, hi)] if source.features else [],
                    "source": source.name,
                })
                cursor += direction * length
        return rows

    @staticmethod
    def _to_tensor(values: list[int]):
        """Convert integer token IDs to a long tensor."""

        import torch

        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _as_annotated(sequence: AnnotatedSequence | str) -> AnnotatedSequence:
        """Wrap a plain sequence while preserving annotated inputs."""

        if isinstance(sequence, AnnotatedSequence):
            return sequence
        return AnnotatedSequence(str(sequence))

    def _resolve_center(self, sequence: AnnotatedSequence, center: int | str | Feature) -> int:
        """Resolve an integer, feature, or named sequence center."""

        if isinstance(center, int):
            return center
        if isinstance(center, Feature):
            return (center.start + center.end) // 2
        if center in {"middle", "midpoint"}:
            return len(sequence) // 2
        return sequence.resolve_center(center)

    def tokenize(
        self,
        sequence: AnnotatedSequence | str,
        *,
        center: int | str | Feature = "tss",
        strand: str = "+",
        return_offsets: bool = True,
    ) -> TokenizedSequence:
        """Keep model order on both strands. With offsets disabled, return IDs and mask only."""

        import torch

        if strand not in {"+", "-"}:
            raise ValueError("strand must be '+' or '-'.")
        source = self._as_annotated(sequence)
        anchor = self._resolve_center(source, center)
        if not 0 <= anchor <= len(source):
            raise ValueError(f"Center {anchor} is outside sequence of length {len(source)}.")
        text = source.sequence.upper()
        fetch = self.num_before * self.token_len_for_fetch
        if strand == "-":
            upstream = self.reverse_complement(text[anchor : anchor + fetch])
            downstream = self.reverse_complement(text[:anchor])
        else:
            upstream = text[max(0, anchor - fetch) : anchor]
            downstream = text[anchor:]

        sides = [upstream, downstream] if self.num_before else [downstream]
        ids = [self.cls_id]
        parts = []
        for i, (side_ids, encoded) in enumerate(self._encode_sides(sides, return_offsets)):
            before = len(sides) == 2 and i == 0
            start = max(0, len(side_ids) - self.num_before) if before else 0
            stop = len(side_ids) if before else self.dna_max_seq_tokens - self.num_before
            selected = side_ids[start:stop]
            ids.extend(selected)
            if return_offsets:
                parts.append((before, selected, encoded, start))

        if len(ids) == 1:
            raise ValueError("Tokenization produced no DNA tokens.")
        records = partial(self._records, source, anchor, strand, parts) if return_offsets else []
        ids.append(self.sep_id)
        input_ids = self._to_tensor(ids)
        return TokenizedSequence(input_ids, torch.ones_like(input_ids), records, source, anchor, strand)
