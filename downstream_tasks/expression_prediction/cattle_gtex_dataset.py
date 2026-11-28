"""CattleGTEx Phase 1 and shared machinery for tissue-conditioned GTEx datasets."""

import csv
import gzip
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict
from contextlib import ExitStack, contextmanager
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from weakref import ref

import h5py
import numpy as np
import pandas as pd
import torch
from pysam import FastaFile, TabixFile
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from .expression_dataset_final import (
    ExpressionDataset,
    add_dna_special_tokens,
    encode_dna_region,
    genome_regions,
    logtransform,
    multiplytransform,
    reverse_complement,
    tokenize_description,
)


# For ordered calls, bit 1 is ALT on haplotype 1 and bit 0 is ALT on haplotype 2.
HOM_REF, HET_01, HET_10, HOM_ALT, UNPHASED_HET, MISSING_CALL = range(6)
CATTLE_DESCRIPTION_FIELDS = {
    "Organism": "species",
    "Tissue/Cell_subtypes": "tissue or cell subtype",
    "Tissue_class/Cell_type": "reported tissue or cell class",
    "Corrected_System": "organ system",
    "Breed_Class": "breed",
    "Age": "age",
    "Sex": "sex",
}


class GTExDatasetBase(Dataset, ABC):
    """Build and serve gene–tissue groups from sample TPM and a genotype source."""

    _manifest_inputs = ()
    _open_caches = OrderedDict()
    _open_caches_pid = None
    _max_open_caches = 64
    lazy_open_files = True

    def __init__(
        self,
        gen_tokenizer=None,
        targets_path=None,
        genome=None,
        forward_intervals_path=None,
        reverse_intervals_path=None,
        loglevel=logging.WARNING,
        seed=42,
        num_before=512,
        gen_max_seq_len=1024,
        transform_targets_tpm=None,
        hash_prefix=None,
        token_len_for_fetch=10,
        text_tokenizer="intfloat/multilingual-e5-large-instruct",
        text_max_seq_len=1000,
        *,
        samples_per_item=None,
        max_overlap_fraction=0.0,
        h5_path=None,
        chrom_map=None,
        autosomes=None,
        negative_tpm="error",
        task="regression",
        vcf_workers=1,
    ):
        """Build a cache from source files or open an existing HDF5 cache.

        For a build, supply the tissue manifest, an indexed reference FASTA, and
        forward and/or reverse gene intervals. To read a cache, supply h5_path
        alone with runtime settings such as samples_per_item, the TPM transform, or task.
        CattleGTEx builds can use multiple VCF workers with a Tabix index.
        """
        if not isinstance(vcf_workers, int) or vcf_workers < 1:
            raise ValueError("vcf_workers must be a positive integer")
        if task not in ("regression", "ranking"):
            raise ValueError("task must be regression or ranking")
        if samples_per_item is not None and (not isinstance(samples_per_item, int) or samples_per_item < 1):
            raise ValueError("samples_per_item must be a positive integer or None")
        if not 0 <= max_overlap_fraction <= 1:
            raise ValueError("max_overlap_fraction must be in [0, 1]")
        if not (transform_targets_tpm is None or isinstance(transform_targets_tpm, (logtransform, multiplytransform))):
            raise ValueError("Diploid TPM supports the GENA logtransform and multiplytransform or raw TPM")
        if isinstance(transform_targets_tpm, logtransform) and not transform_targets_tpm.pseudocount > 0:
            raise ValueError("TPM pseudocount must be positive")
        if isinstance(transform_targets_tpm, multiplytransform) and not transform_targets_tpm.coefficient > 0:
            raise ValueError("TPM multiplier must be positive")

        self.seed = seed
        self.epoch = 0
        self.task = task
        self.samples_per_item = samples_per_item
        self.max_overlap_fraction = max_overlap_fraction
        self.transform_targets_tpm = transform_targets_tpm
        self._file = None
        self._owner = None
        self._pid = None
        if targets_path is None:
            if h5_path is None:
                raise ValueError("Provide targets_path to build or h5_path to read a dataset")
            self.h5_path = Path(h5_path).expanduser().resolve()
        else:
            if genome is None or gen_tokenizer is None or not (forward_intervals_path or reverse_intervals_path):
                raise ValueError("Building requires a tokenizer, genome and at least one interval file")
            if not 0 <= num_before <= gen_max_seq_len - 2 or gen_max_seq_len < 3 or token_len_for_fetch < 1 or text_max_seq_len < 1:
                raise ValueError("Invalid DNA/text sequence settings")
            if negative_tpm not in ("error", "drop"):
                raise ValueError("negative_tpm must be error or drop")
            if h5_path is None:
                if hash_prefix is not None:
                    h5_path = f"{hash_prefix}.gtex.h5"
                else:
                    self._owner = TemporaryDirectory(prefix="gena-gtex-")
                    h5_path = Path(self._owner.name) / "dataset.h5"
            logger = logging.getLogger(__name__)
            logger.setLevel(loglevel)
            settings = dict(num_before=num_before, gen_max_seq_len=gen_max_seq_len,
                            token_len_for_fetch=token_len_for_fetch, text_max_seq_len=text_max_seq_len)
            self.h5_path = self._publish_file(h5_path, lambda path: self._build(
                path, Path(targets_path), genome, forward_intervals_path, reverse_intervals_path,
                gen_tokenizer, text_tokenizer, settings, chrom_map or {}, autosomes, negative_tpm, logger, vcf_workers,
            ))

        with h5py.File(self.h5_path, "r") as store:
            if store.attrs.get("gtex_version") != 1:
                raise ValueError(f"Unsupported GTEx H5 format: {self.h5_path}")
            self.assembly = store.attrs["assembly"]
            self.dna_pad_id = int(store.attrs["dna_pad_id"])
            self.text_pad_id = int(store.attrs["text_pad_id"])
            self._tissues = store["tissue_ids"].asstr()[:].tolist()
            self.has_sample_descriptions = any(
                "sample_description_rows" in store[f"tissues/{i}"] for i in range(len(self._tissues))
            )
            self._samples = [store[f"tissues/{i}/sample_ids"].asstr()[:].tolist() for i in range(len(self._tissues))]
            self.stats = {name: json.loads(store[f"tissues/{i}"].attrs["stats"])
                          for i, name in enumerate(self._tissues)}
            groups = store["groups"][:]
        self._counts = groups[:, 2]
        self._groups = groups[:, :2]
        chunks = np.ones(len(groups), dtype=np.int64)
        if samples_per_item is not None:
            chunks = (self._counts + samples_per_item - 1) // samples_per_item
        self._ends = np.cumsum(chunks)

    @classmethod
    def _build(cls, path, targets_path, genome, forward, reverse, dna, text, settings,
               chrom_map, autosomes, negative_tpm, logger, vcf_workers=1, shard_by=None,
               shard_workers=1, scratch_dir=None):
        """Write tokenized haplotype pairs, sample TPM and tissue metadata to HDF5."""
        manifest = pd.read_csv(targets_path, dtype=str, keep_default_na=False)
        columns = ["id", "assembly", "dataset_description", "metadata", "tpm_path", *cls._manifest_inputs]
        if not set(columns).issubset(manifest.columns) or manifest.empty:
            raise ValueError(f"GTEx manifest requires {columns}")
        if manifest[columns].eq("").any().any() or not manifest.id.is_unique or manifest.assembly.nunique() != 1:
            raise ValueError("Manifest requires unique tissue IDs, one assembly, and nonempty fields")
        assembly = manifest.assembly.iloc[0]
        manifest["tpm_path"] = manifest["tpm_path"].map(lambda p: (targets_path.parent / p).resolve())
        genes = []
        for intervals, is_reverse in [(forward, False), (reverse, True)]:
            if intervals:
                frame = pd.read_csv(intervals, sep=None, engine="python",
                                    dtype={"gene_id": str, "chromosome": str, "TSS": int, "TES": int})
                genes.append(frame.assign(reverse=is_reverse))
        genes = pd.concat(genes, ignore_index=True)
        if genes.gene_id.isna().any() or not genes.gene_id.is_unique:
            raise ValueError("Expected one interval per gene ID across both strand files")
        dna = AutoTokenizer.from_pretrained(dna, trust_remote_code=True) if isinstance(dna, str) else dna
        text = AutoTokenizer.from_pretrained(text, padding_side="left") if isinstance(text, str) else text
        if None in (dna.pad_token_id, dna.cls_token_id, dna.sep_token_id, text.pad_token_id):
            raise ValueError("Expected DNA PAD/CLS/SEP and text PAD tokenizer IDs")
        options = dict(settings, dna_tokenizer=getattr(dna, "name_or_path", ""),
                       text_tokenizer=getattr(text, "name_or_path", ""))
        source_settings = dict(settings, vcf_workers=vcf_workers)
        groups = []
        shards = []
        reference_tokens, description_tokens = {}, {}
        with ExitStack() as stack:
            fasta = stack.enter_context(FastaFile(str(genome)))
            if shard_by is None:
                store = stack.enter_context(h5py.File(path, "w"))
                cls._init_store(store, assembly, manifest, dna.pad_token_id, text.pad_token_id, options)
            names = {name: name for name in fasta.references}
            for name in fasta.references:
                names.setdefault(name[3:] if name.startswith("chr") else f"chr{name}", name)
            if not set(chrom_map.values()).issubset(fasta.references):
                raise ValueError("chrom_map values must be canonical FASTA contigs")
            names.update(chrom_map)
            if autosomes is None:
                max_autosome = {"Sscrofa11.1": 18, "GRCg6a": 38, "ARS-UCD1.2": 29}.get(assembly)
                autosomes = {name for name in fasta.references
                             if (number := name[3:] if name.startswith("chr") else name).isdecimal()
                             and (max_autosome is None or 1 <= int(number) <= max_autosome)}
            else:
                autosomes = {names[name] for name in autosomes}
            if not autosomes:
                raise ValueError("No autosomes inferred from FASTA names; supply autosomes and/or chrom_map")
            autosomes = {chrom: fasta.get_reference_length(chrom) for chrom in autosomes}
            genes["chromosome"] = genes.chromosome.map(names)
            genes = genes[genes.chromosome.isin(autosomes)]
            if shard_by:
                cls._record_shard_build(path, shard_by, targets_path, genome, forward, reverse, manifest,
                                        options, names, autosomes, negative_tpm)
            for source_idx, (tpm_path, tissues) in enumerate(manifest.groupby("tpm_path", sort=False)):
                active_tissues, active_genes = tissues, genes
                if shard_by:
                    jobs = cls._shard_jobs(path, shard_by, source_idx, tissues, genes)
                    shards.extend(destination for destination, _, _ in jobs)
                    pending = []
                    for destination, rows, intervals in jobs:
                        if destination.is_file():
                            logger.info("Reusing completed CattleGTEx shard %s", destination)
                        else:
                            pending.append((destination, rows, intervals))
                    if not pending:
                        continue
                    if shard_by in ("tissue", "tissue-chromosome"):
                        wanted_tissues = {idx for _, rows, _ in pending for idx in rows.index}
                        active_tissues = tissues.loc[tissues.index.isin(wanted_tissues)]
                    if shard_by in ("chromosome", "tissue-chromosome"):
                        wanted_contigs = {intervals.chromosome.iloc[0] for _, _, intervals in pending}
                        active_genes = genes.loc[genes.chromosome.isin(wanted_contigs)]
                scratch = scratch_dir if scratch_dir is not None else (path if shard_by else path.parent)
                with cls._source(tpm_path, active_tissues, targets_path.parent, names, autosomes,
                                 active_genes, source_settings, scratch, logger) as (tpm, panel_for, sample_context):
                    if shard_by and shard_workers > 1 and len(pending) > 1:
                        cls._write_parallel_shards(
                            path, scratch, pending, active_tissues, tpm, panel_for, sample_context, targets_path.parent,
                            genome, dna, text, assembly, options, settings, negative_tpm, logger,
                            description_tokens, shard_workers,
                        )
                    elif shard_by:
                        for destination, rows, intervals in pending:
                            logger.info("Writing CattleGTEx shard %s", destination)
                            cls._publish_file(destination, lambda temporary: cls._write_shard(
                                temporary, assembly, rows.reset_index(drop=True), intervals,
                                tpm, panel_for, sample_context, targets_path.parent, fasta,
                                dna, text, options, settings, negative_tpm, logger, reference_tokens, description_tokens,
                            ))
                            logger.info("Published CattleGTEx shard %s", destination)
                    else:
                        groups.extend(cls._write_tissues(store, assembly, tissues, genes, tpm, panel_for, sample_context,
                                                       targets_path.parent, fasta, dna, text, settings, negative_tpm,
                                                       logger, reference_tokens, description_tokens))
                del tpm, panel_for, sample_context
            if shard_by:
                if not shards:
                    raise ValueError("No CattleGTEx shards for the requested intervals")
                return shards
            if not groups:
                raise ValueError("No eligible GTEx gene/sample pairs; check assembly, intervals, TPM and phase coverage")
            store["groups"] = np.asarray(sorted(groups), dtype=np.int64)

    @staticmethod
    def _init_store(store, assembly, tissues, dna_pad_id, text_pad_id, options):
        """Write the cache header and its ordered tissue IDs."""
        store.attrs.update(gtex_version=1, assembly=assembly, dna_pad_id=dna_pad_id,
                           text_pad_id=text_pad_id, tokenization=json.dumps(options))
        store.create_dataset("tissue_ids", data=tissues.id.tolist(), dtype=h5py.string_dtype("utf-8"))

    @classmethod
    def _write_shard(cls, path, assembly, tissues, genes, tpm, panel_for, sample_context, directory,
                     fasta, dna, text, options, settings, negative_tpm, logger, reference_tokens, description_tokens,
                     prepared=None, prepared_rows=None):
        """Write one self-contained HDF5 cache using the already staged inputs."""
        with h5py.File(path, "w") as store:
            text_pad_id = prepared.attrs["text_pad_id"] if prepared is not None else text.pad_token_id
            cls._init_store(store, assembly, tissues, dna.pad_token_id, text_pad_id, options)
            groups = cls._write_tissues(store, assembly, tissues, genes, tpm, panel_for, sample_context,
                                        directory, fasta, dna, text, settings, negative_tpm, logger,
                                        reference_tokens, description_tokens, prepared, prepared_rows)
            store["groups"] = np.asarray(groups, dtype=np.int64).reshape(-1, 3)

    @classmethod
    def _write_tissues(cls, store, assembly, tissues, genes, tpm, panel_for, sample_context, directory,
                       fasta, dna, text, settings, negative_tpm, logger, reference_tokens, description_tokens,
                       prepared=None, prepared_rows=None):
        """Write the same tissue and gene data for monolithic and sharded caches."""
        overlap = genes[genes.gene_id.isin(tpm.index)]
        groups = []
        for idx, row in tissues.iterrows():
            logger.info("Preparing %s %s", assembly, row.id)
            panel, columns, source_stats = panel_for(row)
            if not len(columns):
                raise ValueError(f"No genotype samples match TPM sample columns for {row.id}")
            sample_ids = [panel.samples[i] for i in columns]
            if prepared is None:
                tissue = cls._prepare_tissue(store, f"tissues/{idx}", row, sample_ids, directory, sample_context,
                                             text, settings["text_max_seq_len"], description_tokens)
            else:
                target = store.require_group("tissues")
                prepared.copy(str(prepared_rows[row.id]), target, name=str(idx))
                tissue = target[str(idx)]
            stats = Counter(
                matched_samples=len(columns), variant_rows=panel.variant_count,
                ignored_variant_rows=panel.ignored_variants, eligible_pairs=0, distinct_haplotype_pairs=0,
                missing_tpm=0, negative_tpm=0, missing_genotype=0, unresolved_phase=0, **source_stats,
            )
            expression = tpm.loc[overlap.gene_id, sample_ids].to_numpy()
            for checked, (gene, values) in enumerate(zip(overlap.itertuples(index=False), expression), 1):
                result = cls._build_gene(tissue, fasta, panel, gene, values, columns, dna, settings, negative_tpm,
                                         stats, reference_tokens)
                if result:
                    groups.append((idx, *result))
                if checked % 100 == 0 or checked == len(overlap):
                    logger.info("Prepared %s %s: %d/%d genes examined", assembly, row.id, checked, len(overlap))
            tissue.attrs["stats"] = json.dumps(dict(stats))
        return groups

    @classmethod
    def _prepare_tissue(cls, store, key, row, sample_ids, directory, sample_context,
                        tokenizer, max_length, description_tokens):
        """Write the sample IDs and text conditioning shared by a tissue's shards."""
        tissue = store.create_group(key)
        tissue.attrs["description"] = row.dataset_description
        tissue.create_dataset("sample_ids", data=sample_ids, dtype=h5py.string_dtype("utf-8"))
        cls._write_descriptions(tissue, row.id, directory / row.metadata, sample_ids, sample_context,
                                tokenizer, max_length, description_tokens)
        return tissue

    @staticmethod
    @abstractmethod
    def _source(tpm_path, tissues, directory, names, autosomes, genes, settings, scratch, logger):
        """Yield a gene-by-sample TPM frame, tissue selector and optional sample context.

        The selector returns a panel, the panel's selected sample columns and
        source statistics. Its window method returns calls in sample-by-variant
        order, reference offsets, alternate bases and optional phase sets.
        """
        raise NotImplementedError

    @staticmethod
    def _write_descriptions(tissue, tissue_id, path, sample_ids, sample_context, tokenizer, max_length,
                            description_tokens=None):
        """Tokenize each distinct description and map it to tissue sample rows."""
        shared = json.loads(path.read_text(encoding="utf-8"))
        shared_text = ExpressionDataset.make_description_from_json(shared, tissue_id, path)
        if sample_context is None:
            prompts = {shared_text: 0}
        else:
            if str(shared.get("species", "")).strip().casefold() == "cattle":
                shared.pop("species")
            prompts, sample_rows = {}, []
            for sample_id, fields in sample_context.reindex(sample_ids).to_dict("index").items():
                known = {key: value for key, value in fields.items()
                         if pd.notna(value) and value.strip().casefold() not in ("", "unknown", "na", "n/a")}
                prompt = ExpressionDataset.make_description_from_json({**shared, **known}, sample_id, path)
                sample_rows.append(prompts.setdefault(prompt, len(prompts)))
            if len(prompts) > 1:
                tissue["sample_description_rows"] = np.asarray(sample_rows, dtype=np.int32)

        variable = len(prompts) > 1
        if variable:
            for key in ("desc_input_ids", "desc_attention_mask"):
                tissue.create_dataset(key, (len(prompts),), dtype=h5py.vlen_dtype(np.dtype("int64")))
        if description_tokens is None:
            description_tokens = {}
        for prompt, row in prompts.items():
            if prompt not in description_tokens:
                tokens = tokenize_description(tokenizer, prompt, max_length)
                description_tokens[prompt] = {key: tokens[key][0].numpy() for key in ("input_ids", "attention_mask")}
            for key, values in description_tokens[prompt].items():
                if variable:
                    tissue["desc_" + key][row] = values
                else:
                    tissue["desc_" + key] = values

    @staticmethod
    def _tokenize_haplotype_regions(tokenizer, reference, offsets, alts, haplotypes, bounds,
                                    reverse, limit, keep_tail=False, reference_tokens=None, reference_key=None):
        """Tokenize distinct regional edit patterns in bounded batches and restore their row order."""
        start, stop = bounds
        left, right = offsets.searchsorted([start, stop])
        regional_edits = [edits[bisect_left(edits, left):bisect_left(edits, right)]
                          for edits in haplotypes]
        unique_edits = list(dict.fromkeys(regional_edits))
        region = reference[start:stop]
        batch_size = min(32, max(1, 1_048_576 // max(1, len(region))))
        encoded = {}
        cached = reference_tokens.get(reference_key) if reference_tokens is not None else None
        if cached is not None and () in unique_edits:
            unique_edits.remove(())
            encoded[()] = cached.tolist()
        for i in range(0, len(unique_edits), batch_size):
            keys = unique_edits[i:i + batch_size]
            sequences = []
            for edits in keys:
                edited = bytearray(region)
                for edit in edits:
                    edited[offsets[edit] - start] = alts[edit][0]
                sequence = edited.decode("ascii")
                sequences.append(reverse_complement(sequence) if reverse else sequence)
            if getattr(tokenizer, "is_fast", False):
                rows = tokenizer(sequences, padding=False, truncation=False, return_attention_mask=False,
                                 return_token_type_ids=False)["input_ids"]
                rows = (row[1:-1] for row in rows)
            else:
                rows = (encode_dna_region(tokenizer, sequence)[0] for sequence in sequences)
            for key, ids in zip(keys, rows):
                encoded[key] = ids[-limit:] if keep_tail else ids[:limit]
        if reference_tokens is not None and cached is None and () in encoded:
            reference_tokens[reference_key] = np.asarray(encoded[()], dtype=np.int32)
        return [encoded[key] for key in regional_edits]

    @staticmethod
    def _build_gene(tissue, fasta, panel, gene, values, columns, tokenizer, settings, negative_tpm, stats,
                    reference_tokens=None):
        """Store the tokenized haplotypes and eligible TPM rows for a gene and tissue."""
        stats["missing_tpm"] += int(np.isnan(values).sum())
        stats["negative_tpm"] += int((values < 0).sum())
        if negative_tpm == "error" and (values < 0).any():
            raise ValueError(f"Negative TPM for {gene.gene_id}; use negative_tpm='drop' to exclude these cells")
        selected = np.flatnonzero(values >= 0)
        if not len(selected):
            return None
        chrom, reverse = gene.chromosome, gene.reverse
        chrom_length = fasta.get_reference_length(chrom)
        start, stop = sorted((gene.TSS, gene.TES))
        if not 0 <= start < stop <= chrom_length or (gene.TSS > gene.TES) != reverse:
            raise ValueError(f"Invalid TSS/TES or strand for {gene.gene_id}")
        num_before = settings["num_before"]
        upstream, body = genome_regions(gene.TSS, gene.TES, reverse, chrom_length,
                                        num_before, settings["token_len_for_fetch"])
        start, stop = min(upstream[0], body[0]), max(upstream[1], body[1])
        ref = fasta.fetch(chrom, start, stop).upper().encode("ascii")
        calls, offsets, alts, phase_sets = panel.window(chrom, start, ref, columns[selected])
        missing = (calls == MISSING_CALL).any(axis=1)
        heterozygous = (calls == HET_01) | (calls == HET_10) | (calls == UNPHASED_HET)
        uncertain = (calls == UNPHASED_HET).any(axis=1)
        if phase_sets is not None:
            first_set = phase_sets.min(axis=1, where=heterozygous, initial=np.iinfo(np.int32).max)
            last_set = phase_sets.max(axis=1, where=heterozygous, initial=-1)
            uncertain |= first_set != last_set
        unphased = (~missing) & (heterozygous.sum(axis=1) > 1) & uncertain
        stats["missing_genotype"] += int(missing.sum())
        stats["unresolved_phase"] += int(unphased.sum())
        valid = ~(missing | unphased)
        if not valid.any():
            return None
        selected = selected[valid]
        profiles, inverse = np.unique(calls[valid], axis=0, return_inverse=True)
        haplotypes = {}
        encoded_pairs = np.empty((len(profiles), 2), dtype=np.int32)
        for i, profile in enumerate(profiles):
            first = np.flatnonzero((profile == HET_10) | (profile == HOM_ALT))
            second = np.flatnonzero((profile == HET_01) | (profile == HOM_ALT) | (profile == UNPHASED_HET))
            for side, edits in enumerate((first, second)):
                key = tuple(edits)
                encoded_pairs[i, side] = haplotypes.setdefault(key, len(haplotypes))
        limit = settings["gen_max_seq_len"] - 2
        before = ([[]] * len(haplotypes) if not num_before else
                  GTExDatasetBase._tokenize_haplotype_regions(
                      tokenizer, ref, offsets, alts, haplotypes,
                      (upstream[0] - start, upstream[1] - start), reverse, num_before, keep_tail=True,
                      reference_tokens=reference_tokens, reference_key=(gene.gene_id, "upstream"),
                  ))
        after = GTExDatasetBase._tokenize_haplotype_regions(
            tokenizer, ref, offsets, alts, haplotypes,
            (body[0] - start, body[1] - start), reverse, limit,
            reference_tokens=reference_tokens, reference_key=(gene.gene_id, "body"),
        )
        tokens = {}
        token_rows = np.empty(len(haplotypes), dtype=np.int32)
        for i, (left, right) in enumerate(zip(before, after)):
            ids = (left + right)[:limit]
            key = tuple(add_dna_special_tokens(tokenizer, ids))
            token_rows[i] = tokens.setdefault(key, len(tokens))
        lengths = np.array([len(ids) for ids in tokens], dtype=np.int32)
        token_ids = np.full((len(tokens), max(lengths)), tokenizer.pad_token_id, dtype=np.int32)
        for i, ids in enumerate(tokens):
            token_ids[i, :len(ids)] = ids
        idx = len(tissue["genes"]) if "genes" in tissue else 0
        group = tissue.create_group(f"genes/{idx}")
        group.attrs.update(gene_id=gene.gene_id, chrom=chrom, reverse=int(reverse), start=start, end=stop)
        group["sample_rows"] = selected.astype(np.int32)
        group["tpm"] = values[selected]
        pairs = token_rows[encoded_pairs[inverse.reshape(-1)]]
        group["pairs"] = pairs
        group["lengths"] = lengths
        group.create_dataset("input_ids", data=token_ids, compression="lzf", shuffle=True)
        stats["eligible_pairs"] += len(selected)
        stats["distinct_haplotype_pairs"] += int((pairs[:, 0] != pairs[:, 1]).sum())
        return idx, len(selected)

    def __len__(self):
        """Return the number of gene–tissue sample chunks."""
        return int(self._ends[-1]) if len(self._ends) else 0

    def get_num_keys(self):
        """Return the sample cap per item, or None when uncapped."""
        return self.samples_per_item

    def set_epoch(self, epoch):
        """Set the epoch used to deterministically shuffle each group's samples."""
        self.epoch = int(epoch)

    def open_files(self):
        """Open this cache lazily and bound the handles kept by a data loader process."""
        pid = os.getpid()
        owner = GTExDatasetBase
        caches = owner._open_caches
        if owner._open_caches_pid != pid:
            inherited = tuple(caches.values())
            caches.clear()
            owner._open_caches_pid = pid
            for handle in inherited:
                dataset = handle()
                if dataset is not None:
                    dataset.close()
        if self._pid != pid or self._file is None:
            self.close()
            self._file = h5py.File(self.h5_path, "r")
            self._pid = pid
        caches[id(self)] = ref(self)
        caches.move_to_end(id(self))
        while len(caches) > owner._max_open_caches:
            _, handle = caches.popitem(last=False)
            dataset = handle()
            if dataset is not None:
                dataset.close()

    def close(self):
        """Close the current process's HDF5 handle."""
        GTExDatasetBase._open_caches.pop(id(self), None)
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getstate__(self):
        """Serialize configuration without the open handle or temporary-cache owner."""
        return dict(self.__dict__, _file=None, _owner=None, _pid=None)

    def write_h5(self, path):
        """Export the prepared dataset, leaving the current backing file in place."""
        return self._publish_file(path, lambda destination: shutil.copyfile(self.h5_path, destination))

    @classmethod
    def from_h5(cls, path, **kwargs):
        """Open an existing cache as this dataset class with the given runtime settings."""
        return cls(h5_path=path, **kwargs)

    def describe(self):
        """Summarize the assembly, number of tissues and number of items."""
        return f"{self.assembly} GTEx, {len(self._tissues)} tissues, {len(self)} items"

    def __getitem__(self, index):
        """Return one GENA batch item with paired DNA inputs and one TPM target per sample.

        Both haplotype tensors have shape (sample slots, token length).
        TPM labels and their masks are populated at the CLS position.
        """
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        group_index = int(self._ends.searchsorted(index, side="right"))
        n = int(self._counts[group_index])
        slots = self.samples_per_item or n
        chunk = index - (int(self._ends[group_index - 1]) if group_index else 0)
        order = np.random.default_rng([self.seed, self.epoch, group_index]).permutation(n)
        start, stop = chunk * slots, min((chunk + 1) * slots, n)
        if start and stop == n:
            overlap = min(slots - (stop - start), math.floor(slots * self.max_overlap_fraction))
            start -= overlap
        rows = order[start:stop]
        real = len(rows)
        self.open_files()
        tissue_idx, gene_idx = self._groups[group_index]
        tissue = self._file[f"tissues/{tissue_idx}"]
        group = tissue[f"genes/{gene_idx}"]
        sample_rows = group["sample_rows"][:][rows]  # (real,)
        sample_ids = [self._samples[tissue_idx][r] for r in sample_rows]
        pairs = group["pairs"][:][rows]
        unique_ids, inverse = np.unique(pairs, return_inverse=True)
        lengths = group["lengths"][unique_ids]
        ids = torch.as_tensor(group["input_ids"][unique_ids, :int(max(lengths))], dtype=torch.long)
        attention = (torch.arange(ids.shape[1]) < torch.as_tensor(lengths)[:, None]).long()
        # Keep the CLS token visible even in masked padding rows.
        indices = torch.from_numpy(inverse.reshape(real, 2))
        indices = torch.cat((indices, indices[:1, :1].expand(slots - real, 2)), dim=0)
        first, second = indices.unbind(1)
        labels = torch.zeros((slots, ids.shape[1], 1), dtype=torch.float32)
        labels_mask = torch.zeros_like(labels, dtype=torch.bool)
        values = group["tpm"][:][rows]
        if self.transform_targets_tpm is not None:
            values = self.transform_targets_tpm(values)
        if not np.isfinite(values).all():
            raise ValueError("TPM transform produced nonfinite labels")
        labels[:real, 0, 0] = torch.as_tensor(values)
        labels_mask[:real, 0, 0] = True
        item = {
            "input_ids": ids[first],
            "attention_mask": attention[first],
            "token_type_ids": torch.zeros_like(ids[first]),
            "input_ids_2": ids[second],
            "attention_mask_2": attention[second],
            "haplotype_log_tpm": torch.full((slots,), isinstance(self.transform_targets_tpm, logtransform)),
            "labels": labels,
            "labels_mask": labels_mask,
            "selected_keys": sample_ids,
            "gene_id": [group.attrs["gene_id"]] * real,
            "tissue": self._tissues[tissue_idx],
            "assembly": self.assembly,
            "chrom": group.attrs["chrom"],
            "reverse": int(group.attrs["reverse"]),
            "start": int(group.attrs["start"]),
            "end": int(group.attrs["end"]),
            "dataset_description": [tissue.attrs["description"]] * slots,
            "dataset_flag": torch.zeros(slots, dtype=torch.float32),
        }
        description_rows = None
        if "sample_description_rows" in tissue:
            matched = tissue["sample_description_rows"][:][sample_rows]  # (real,)
            unique, first, inverse = np.unique(matched, return_index=True, return_inverse=True)
            inverse = np.pad(inverse.reshape(-1), (0, slots - real), constant_values=inverse.flat[0])  # (slots,)
            description_rows = first[inverse]  # (slots,)
            item["desc_source_rows"] = torch.as_tensor(description_rows, dtype=torch.long)  # (slots,)
            for key in ("desc_input_ids", "desc_attention_mask"):
                token_rows = [torch.as_tensor(row, dtype=torch.long) for row in tissue[key][unique]]
                item[key] = [token_rows[i] for i in inverse]
        else:
            for key in ("desc_input_ids", "desc_attention_mask"):
                item[key] = [torch.as_tensor(tissue[key][:], dtype=torch.long)] * slots
        if self.task == "ranking":
            # Equal diploid inputs can only be compared if their prompts differ.
            unordered_pairs = np.sort(pairs, axis=1)  # (real, 2)
            if description_rows is not None:
                unordered_pairs = np.column_stack((unordered_pairs, description_rows[:real]))  # (real, 3)
            _, genotype_ids = np.unique(unordered_pairs, axis=0, return_inverse=True)  # IDs (real,)
            rank_genotype_ids = torch.full((slots,), -1, dtype=torch.long)  # (slots,)
            rank_genotype_ids[:real] = torch.as_tensor(genotype_ids.reshape(-1))  # (real,)
            item.update(rank_mode=True, rank_genotype_ids=rank_genotype_ids)
        return item


    @staticmethod
    def _publish_file(path, write, staging_dir=None):
        """Write to a temporary file and publish the cache without overwriting an existing one."""
        path = Path(path).expanduser().resolve()
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=staging_dir or path.parent, prefix=f".{path.name}.",
                                suffix=".partial", delete=False) as file:
            temporary = Path(file.name)
        try:
            write(temporary)
            os.link(temporary, path)
        finally:
            temporary.unlink()
        return path

    @staticmethod
    def _read_tpm(path, samples=None, allow_unlabeled_gene_column=False):
        """Read selected gene TPM columns and validate gene IDs and values."""
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t")
            header = next(reader, [])
            first_row = next(reader, [])
        if allow_unlabeled_gene_column and len(first_row) == len(header) + 1:
            header = ["gene_id", *header]
        if len(header) < 2 or len(set(header)) != len(header) or any(not name for name in header):
            raise ValueError(f"Expected unique, nonempty gene/sample columns in {path}")
        sample_columns = [name for name in header[1:] if samples is None or name in samples]
        frame = pd.read_csv(
            path, sep="\t", header=0, names=header, index_col=0, usecols=[header[0], *sample_columns],
            dtype={header[0]: str, **dict.fromkeys(sample_columns, np.float32)},
        )
        if frame.index.hasnans or not frame.index.is_unique or np.isinf(frame.to_numpy()).any():
            raise ValueError(f"Missing/duplicate gene ID or infinite TPM in {path}")
        return frame


class CattleGTExDataset(GTExDatasetBase):
    """Read CattleGTEx TPM, tissue assignments and VCF phase into the GENA batch contract."""

    _manifest_inputs = ("vcf_path", "samples_path")

    @classmethod
    def merge_h5_shards(cls, directory, output, *, loglevel=logging.WARNING):
        """Copy completed shard data into a standalone HDF5 cache."""
        directory = Path(directory).expanduser().resolve()
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        shards = sorted(directory.glob("*.h5"))
        if not shards:
            raise ValueError(f"No completed HDF5 shards in {directory}")
        logger = logging.getLogger(__name__)
        logger.setLevel(loglevel)
        return cls._publish_file(output, lambda temporary: cls._merge_shards(temporary, shards, logger))

    @classmethod
    def _merge_shards(cls, path, shards, logger):
        """Copy tissue headers and gene groups and remap the cache's group index."""
        header = None
        tissue_ids = {}
        seen_genes = {}
        stats = {}
        staging_keys = {"matched_samples", "unmatched_metadata_samples", "variant_rows", "ignored_variant_rows"}
        with h5py.File(path, "w") as store:
            tissues = store.create_group("tissues")
            groups = store.create_dataset("groups", (0, 3), maxshape=(None, 3), dtype=np.int64)
            for i, shard in enumerate(shards, 1):
                with h5py.File(shard, "r") as source:
                    source_header = {key: source.attrs[key] for key in
                                     ("gtex_version", "assembly", "dna_pad_id", "text_pad_id", "tokenization")}
                    if source_header["gtex_version"] != 1:
                        raise ValueError(f"Unsupported GTEx HDF5 format in {shard}")
                    if header is None:
                        header = source_header
                        store.attrs.update(header)
                    elif source_header != header:
                        raise ValueError(f"Incompatible cache assembly or tokenization in {shard}")
                    names = source["tissue_ids"].asstr()[:].tolist()
                    rows = source["groups"][:]
                    if rows.ndim != 2 or rows.shape[1] != 3 or not len(names) or len(set(names)) != len(names):
                        raise ValueError(f"Invalid tissue or gene index in {shard}")
                    if ((rows[:, 0] < 0) | (rows[:, 0] >= len(names)) | (rows[:, 2] < 1)).any():
                        raise ValueError(f"Invalid group rows in {shard}")
                    for tissue_idx, name in enumerate(names):
                        old = source[f"tissues/{tissue_idx}"]
                        local = rows[rows[:, 0] == tissue_idx].copy()
                        old_genes = old.get("genes")
                        if len(local) != (len(old_genes) if old_genes is not None else 0):
                            raise ValueError(f"Gene counts disagree for {name} in {shard}")
                        if not np.array_equal(local[:, 1], np.arange(len(local))):
                            raise ValueError(f"Gene index is not consecutive for {name} in {shard}")

                        first = name not in tissue_ids
                        new_idx = tissue_ids.setdefault(name, len(tissue_ids))
                        if first:
                            source.copy(old, tissues, name=str(new_idx))
                            seen_genes[name] = set()
                            stats[name] = Counter()
                        target = tissues[str(new_idx)]
                        if not first:
                            cls._check_merge_tissue(target, old, name, shard)
                        target_genes = target.require_group("genes") if len(local) else target.get("genes")
                        offset = len(target_genes) if not first and target_genes is not None else 0
                        for gene_idx in local[:, 1]:
                            gene = old_genes[str(gene_idx)]
                            gene_id = sys.intern(str(gene.attrs["gene_id"]))
                            if gene_id in seen_genes[name]:
                                raise ValueError(f"Duplicate tissue–gene group {name} / {gene_id} in {shard}")
                            seen_genes[name].add(gene_id)
                            if not first:
                                source.copy(gene, target_genes, name=str(offset + gene_idx))
                        if len(local):
                            local[:, 0] = new_idx
                            local[:, 1] += offset
                            start = len(groups)
                            groups.resize(start + len(local), axis=0)
                            groups[start:] = local
                        for key, value in json.loads(old.attrs["stats"]).items():
                            if key in staging_keys:
                                stats[name][key] = max(stats[name][key], value)
                            else:
                                stats[name][key] += value
                logger.info("Merged %s (%d/%d)", shard.name, i, len(shards))
            if not len(groups):
                raise ValueError("Completed shards contain no eligible gene–tissue groups")
            store.create_dataset("tissue_ids", data=list(tissue_ids), dtype=h5py.string_dtype("utf-8"))
            for name, idx in tissue_ids.items():
                tissues[str(idx)].attrs["stats"] = json.dumps(dict(stats[name]))

    @staticmethod
    def _check_merge_tissue(target, source, name, shard):
        """Check sample order and description tokens before merging more genes into a tissue."""
        if target.attrs["description"] != source.attrs["description"]:
            raise ValueError(f"Incompatible description for {name} in {shard}")
        if not np.array_equal(target["sample_ids"].asstr()[:], source["sample_ids"].asstr()[:]):
            raise ValueError(f"Incompatible sample ordering for {name} in {shard}")
        for key in ("sample_description_rows", "desc_input_ids", "desc_attention_mask"):
            left, right = target.get(key), source.get(key)
            if left is None and right is None:
                continue
            equal = left is not None and right is not None and left.shape == right.shape and left.dtype == right.dtype
            if equal and left.dtype.kind == "O":
                equal = all(np.array_equal(a, b) for a, b in zip(left[:], right[:]))
            elif equal:
                equal = np.array_equal(left[:], right[:])
            if not equal:
                raise ValueError(f"Incompatible {key} for {name} in {shard}")

    @classmethod
    def write_h5_shards(cls, directory, *, targets_path, genome, gen_tokenizer,
                        text_tokenizer="intfloat/multilingual-e5-large-instruct",
                        forward_intervals_path=None, reverse_intervals_path=None,
                        shard_by="tissue", vcf_workers=1, loglevel=logging.WARNING,
                        num_before=512, gen_max_seq_len=1024, token_len_for_fetch=10,
                        text_max_seq_len=1000, chrom_map=None, autosomes=None, negative_tpm="error",
                        shard_workers=1, scratch_dir=None):
        """Build standalone, restartable HDF5 caches, optionally in separate processes."""
        if shard_by not in ("tissue", "chromosome", "tissue-chromosome"):
            raise ValueError("shard_by must be tissue, chromosome or tissue-chromosome")
        if not isinstance(vcf_workers, int) or vcf_workers < 1:
            raise ValueError("vcf_workers must be a positive integer")
        if not isinstance(shard_workers, int) or shard_workers < 1:
            raise ValueError("shard_workers must be a positive integer")
        if not (forward_intervals_path or reverse_intervals_path):
            raise ValueError("Building requires at least one interval file")
        if not 0 <= num_before <= gen_max_seq_len - 2 or gen_max_seq_len < 3 or token_len_for_fetch < 1 or text_max_seq_len < 1:
            raise ValueError("Invalid DNA/text sequence settings")
        if negative_tpm not in ("error", "drop"):
            raise ValueError("negative_tpm must be error or drop")
        settings = dict(num_before=num_before, gen_max_seq_len=gen_max_seq_len,
                        token_len_for_fetch=token_len_for_fetch, text_max_seq_len=text_max_seq_len)
        directory = Path(directory).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        if scratch_dir is not None:
            scratch_dir = Path(scratch_dir).expanduser().resolve()
            scratch_dir.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(__name__)
        logger.setLevel(loglevel)
        return cls._build(directory, Path(targets_path).expanduser().resolve(), genome, forward_intervals_path,
                          reverse_intervals_path, gen_tokenizer, text_tokenizer, settings, chrom_map or {},
                          autosomes, negative_tpm, logger, vcf_workers, shard_by, shard_workers, scratch_dir)

    @staticmethod
    def _shard_jobs(directory, shard_by, source_idx, tissues, genes):
        """Give every tissue or chromosome partition a stable filename."""
        contigs = list(genes.groupby("chromosome", sort=False))
        slugs = {idx: re.sub(r"[^A-Za-z0-9_-]+", "-", tissue) for idx, tissue in tissues.id.items()}
        if shard_by == "tissue":
            return [(directory / f"{idx:03d}-{slug}.h5", tissues.loc[[idx]], genes) for idx, slug in slugs.items()]
        if shard_by == "tissue-chromosome":
            return [
                (directory / f"{idx:03d}-{slug}.{i:02d}-{re.sub(r'[^A-Za-z0-9_-]+', '-', chrom)}.h5",
                 tissues.loc[[idx]], intervals)
                for idx, slug in slugs.items() for i, (chrom, intervals) in enumerate(contigs)
            ]
        return [(directory / f"{source_idx:02d}-{i:02d}-{re.sub(r'[^A-Za-z0-9_-]+', '-', chrom)}.h5", tissues, intervals)
                for i, (chrom, intervals) in enumerate(contigs)]

    @classmethod
    def _write_parallel_shards(cls, directory, scratch, pending, tissues, tpm, panel_for, sample_context, input_dir,
                               genome, dna, text, assembly, options, settings, negative_tpm, logger,
                               description_tokens, workers):
        """Stage the shared TPM and tissue headers once, then run independent HDF5 writers."""
        with TemporaryDirectory(prefix=".cattle-shared-", dir=scratch) as shared, \
                TemporaryDirectory(prefix=".cattle-h5-", dir=directory) as staging:
            shared = Path(shared)
            tpm_path = shared / "tpm.npy"
            np.save(tpm_path, tpm.to_numpy(copy=False), allow_pickle=False)
            header_path = shared / "tissues.h5"
            prepared_rows, tissue_columns = {}, {}
            with h5py.File(header_path, "w") as headers:
                headers.attrs["text_pad_id"] = text.pad_token_id
                for idx, row in tissues.iterrows():
                    panel, columns, stats = panel_for(row)
                    prepared_rows[row.id] = idx
                    tissue_columns[row.id] = columns, stats
                    cls._prepare_tissue(headers, str(idx), row, [panel.samples[i] for i in columns],
                                        input_dir, sample_context, text, settings["text_max_seq_len"], description_tokens)
            panel_files = panel._share_sites(shared)
            state = dict(
                tpm_path=tpm_path, gene_ids=tpm.index, sample_ids=tpm.columns, header_path=header_path,
                prepared_rows=prepared_rows, tissue_columns=tissue_columns, panel_files=panel_files,
                genome=str(genome), dna=dna, assembly=assembly, options=options, settings=settings,
                negative_tpm=negative_tpm, loglevel=logger.level, staging_dir=Path(staging),
            )
            jobs = sorted(pending, key=lambda job: len(job[2]) * sum(len(tissue_columns[tissue][0])
                                                                    for tissue in job[1].id), reverse=True)
            workers = min(workers, len(jobs))
            logger.info("Writing %d CattleGTEx shards with %d processes", len(jobs), workers)
            with get_context("spawn").Pool(workers, initializer=_CattleShardWriter.configure, initargs=(state,)) as pool:
                for done, destination in enumerate(pool.imap_unordered(_CattleShardWriter.write, jobs), 1):
                    logger.info("Published CattleGTEx shard %s (%d/%d)", destination, done, len(jobs))

    @classmethod
    def _record_shard_build(cls, directory, shard_by, targets_path, genome, forward, reverse, manifest,
                            options, names, autosomes, negative_tpm):
        """Reject incompatible reuse of a directory while allowing identical rebuilds."""
        inputs = {Path(genome).resolve()}
        for column in ("metadata", "tpm_path", *cls._manifest_inputs):
            inputs.update((targets_path.parent / item).resolve() for item in manifest[column])
        stamps = {}
        for source in sorted(inputs):
            stat = source.stat()
            stamps[str(source)] = [stat.st_size, stat.st_mtime_ns]
        specification = {
            "shard_by": shard_by, "manifest": hashlib.sha256(targets_path.read_bytes()).hexdigest(),
            "genome": str(Path(genome).resolve()),
            "intervals": [hashlib.sha256(Path(interval).read_bytes()).hexdigest() if interval else None
                          for interval in (forward, reverse)],
            "tokenization": options, "contig_names": names, "autosomes": autosomes,
            "negative_tpm": negative_tpm, "inputs": stamps,
        }
        path = directory / "build.json"
        if path.is_file():
            if json.loads(path.read_text(encoding="utf-8")) != specification:
                raise ValueError(f"CattleGTEx shard inputs or settings changed for {directory}; use a new directory")
        else:
            if any(directory.glob("*.h5")):
                raise FileExistsError(f"Existing HDF5 files without build.json in {directory}; use a new directory")
            cls._publish_file(path, lambda temporary: temporary.write_text(json.dumps(specification, indent=2),
                                                                           encoding="utf-8"))

    @staticmethod
    @contextmanager
    def _source(tpm_path, tissues, directory, names, autosomes, genes, settings, scratch, logger):
        """Pair TPM and tissue assignments with a shared phased VCF staged on disk."""
        sources = tissues[["vcf_path", "samples_path"]].drop_duplicates()
        if len(sources) != 1:
            raise ValueError("One CattleGTEx VCF and sample metadata file must be shared per TPM matrix")
        source = sources.iloc[0]
        vcf = directory / source.vcf_path
        workers = settings["vcf_workers"]
        index = CattleGTExDataset._vcf_index(vcf) if workers > 1 else None
        metadata = CattleGTExDataset._read_sample_table(directory / source.samples_path)
        assignments = metadata["tissue"]
        sample_context = metadata.reindex(columns=list(CATTLE_DESCRIPTION_FIELDS)).rename(columns=CATTLE_DESCRIPTION_FIELDS)
        selected = set(assignments.index[assignments.isin(tissues.id)])
        with TemporaryDirectory(prefix=".cattle-genotypes-", dir=scratch) as temporary:
            with CattleGTExDataset._open_vcf(vcf) as stream:
                samples, has_ps = CattleGTExDataset._vcf_header(stream)
                tpm = CattleGTExDataset._read_tpm(tpm_path, selected.intersection(samples), allow_unlabeled_gene_column=True)
                matched = set(tpm.columns)
                for tissue in tissues.id:
                    if not matched.intersection(assignments.index[assignments == tissue]):
                        raise ValueError(f"No genotype samples match TPM sample columns for {tissue}")
                windows = CattleGTExDataset._gene_windows(genes[genes.gene_id.isin(tpm.index)], autosomes, settings)
                logger.info("Reading phased CattleGTEx VCF for %d samples with %d worker(s)", len(matched), workers)
                if index is not None:
                    stream.close()
                panel = _PhasedPanel(
                    stream, samples, has_ps, matched, names, autosomes, windows, Path(temporary),
                    vcf=vcf, index=index, workers=workers, logger=logger,
                )

            try:
                yield tpm, partial(CattleGTExDataset._panel_for, panel=panel, assignments=assignments), sample_context
            finally:
                panel.genotypes.clear()


    @staticmethod
    def _panel_for(row, *, panel, assignments):
        """Select the VCF sample columns and count unmatched metadata IDs for one tissue."""
        tissue_ids = assignments.index[assignments == row.id]
        columns = np.flatnonzero(pd.Index(panel.samples).isin(tissue_ids))
        return panel, columns, {"unmatched_metadata_samples": len(tissue_ids) - len(columns)}


    @staticmethod
    def write_cattle_targets(path, *, sample_metadata, vcf, tpm, tissues=None):
        """Write the training manifest and per-tissue descriptions from the release inputs.

        If tissues is omitted, include every tissue with samples shared by the
        metadata, VCF and TPM files. Return the new manifest path.
        """
        path, sample_metadata, vcf, tpm = (Path(p).expanduser().resolve() for p in (path, sample_metadata, vcf, tpm))
        assignments = CattleGTExDataset._sample_metadata(sample_metadata)
        with CattleGTExDataset._open_vcf(vcf) as stream:
            samples, _ = CattleGTExDataset._vcf_header(stream)
        opener = gzip.open if tpm.suffix == ".gz" else open
        with opener(tpm, "rt", encoding="utf-8-sig", newline="") as stream:
            tpm_columns = set(next(csv.reader(stream, delimiter="\t"), []))
        available = set(assignments.reindex([sample for sample in samples if sample in tpm_columns]).dropna())
        tissues = sorted(available) if tissues is None else list(dict.fromkeys(tissues))
        if not tissues or set(tissues) - available:
            raise ValueError(f"Requested tissues without matched metadata, VCF and TPM: {set(tissues) - available}")
        directory = path.parent / (path.stem + "_descriptions")
        directory.mkdir(parents=True, exist_ok=True)
        fields = ["id", "assembly", "dataset_description", "metadata", "vcf_path", "tpm_path", "samples_path"]
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for i, tissue in enumerate(tissues):
                description = directory / f"{i}.json"
                description.write_text(json.dumps({"tissue": tissue, "assay": "RNA-seq"}),
                                       encoding="utf-8")
                writer.writerow([tissue, "ARS-UCD1.2", "CattleGTEx Phase 1", description, vcf, tpm, sample_metadata])
        return path

    @staticmethod
    def _open_vcf(path):
        """Open a plain or gzip-compressed VCF as a binary stream."""
        return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")

    @staticmethod
    def _vcf_index(path):
        """Find the Tabix index for parallel reads of a BGZF VCF."""
        for extension in (".tbi", ".csi"):
            index = path.with_name(path.name + extension)
            if index.is_file():
                return index
        raise ValueError(f"vcf_workers > 1 requires a Tabix-indexed BGZF VCF: {path}")

    @staticmethod
    def _vcf_header(stream):
        """Read unique normalized sample IDs and detect a declared PS field."""
        has_ps = False
        for line in stream:
            if line.startswith(b"##FORMAT=<ID=PS,"):
                has_ps = True
            if line.startswith(b"#CHROM\t"):
                ids = line.decode().rstrip("\r\n").split("\t")[9:]
                normalized = [re.sub(r"[._]bqsr$", "", sid) for sid in ids]
                if not normalized or "" in normalized or len(normalized) != len(set(normalized)):
                    raise ValueError("Missing or duplicate sample IDs after removing the VCF BQSR suffix")
                return normalized, has_ps
            if not line.startswith(b"#"):
                break
        raise ValueError("Expected a VCF header with sample columns")

    @staticmethod
    def _release_workbook(path, columns, required=None):
        """Read selected columns from the portal workbook's worksheet XML."""
        required = set(columns if required is None else required)
        # The portal workbook has a readable sheet XML but an invalid sheet relationship.
        with zipfile.ZipFile(path) as book:
            shared = []
            if "xl/sharedStrings.xml" in book.namelist():
                root = ET.fromstring(book.read("xl/sharedStrings.xml"))
                shared = ["".join(node.text or "" for node in item.findall(".//{*}t"))
                          for item in root.findall("{*}si")]
            with book.open("xl/worksheets/sheet1.xml") as sheet:
                selected, rows = {}, []
                for _, element in ET.iterparse(sheet, events=("end",)):
                    if not element.tag.endswith("}row"):
                        continue
                    heading = not selected
                    row = {}
                    for cell in element.findall("{*}c"):
                        col = cell.attrib["r"].rstrip("0123456789")
                        if not heading and col not in selected:
                            continue
                        value = cell.findtext("{*}v")
                        if cell.get("t") == "s" and value is not None:
                            value = shared[int(value)]
                        elif cell.get("t") == "inlineStr":
                            value = "".join(node.text or "" for node in cell.findall(".//{*}t"))
                        if heading and value in columns:
                            selected[col] = value
                        elif not heading:
                            row[selected[col]] = value
                    if heading and required.difference(selected.values()):
                        raise ValueError(f"CattleGTEx metadata workbook is missing fields {required.difference(selected.values())}")
                    if not heading:
                        rows.append(row)
                    element.clear()
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _sample_metadata(path):
        """Load a unique sample-to-tissue lookup from portal Excel or CSV/TSV metadata."""
        return CattleGTExDataset._read_sample_table(path)["tissue"]

    @staticmethod
    def _read_sample_table(path):
        """Read the join fields and available biological description fields by sample ID."""
        if path.suffix.lower() == ".xlsx":
            required = ["BioSample", "Corrected_Tissue"]
            frame = CattleGTExDataset._release_workbook(path, [*required, *CATTLE_DESCRIPTION_FIELDS], required).rename(
                columns={"BioSample": "sample_id", "Corrected_Tissue": "tissue"},
            )
        else:
            separator = "," if path.suffix.lower() == ".csv" else "\t"
            frame = pd.read_csv(path, sep=separator, dtype=str)
        columns = ["sample_id", "tissue", *(key for key in CATTLE_DESCRIPTION_FIELDS
                                           if key in frame and frame[key].notna().any())]
        frame = frame[columns].dropna(subset=["sample_id", "tissue"]).drop_duplicates()
        if frame.sample_id.duplicated().any():
            raise ValueError(f"Conflicting tissue or description fields for a sample in {path}")
        return frame.set_index("sample_id")

    @staticmethod
    def write_sample_metadata_tsv(workbook):
        """Export the join and biological description fields, or reuse their TSV."""
        workbook = Path(workbook).expanduser().resolve()
        if workbook.suffix.lower() != ".xlsx":
            raise ValueError("Expected an .xlsx sample metadata workbook")
        path = workbook.with_suffix(".model_metadata.tsv")
        if path.is_file():
            return path
        metadata = CattleGTExDataset._read_sample_table(workbook)
        try:
            return CattleGTExDataset._publish_file(path, lambda temporary: metadata.to_csv(temporary, sep="\t"))
        except FileExistsError:
            if not path.is_file():
                raise
            return path

    @staticmethod
    def _gene_windows(genes, autosomes, settings):
        """Merge the strand-aware genomic windows for the genes in this cache."""
        intervals = {}
        for gene in genes.itertuples(index=False):
            chrom, tss, tes = gene.chromosome, gene.TSS, gene.TES
            if not (0 <= min(tss, tes) < max(tss, tes) <= autosomes[chrom]) or (tss > tes) != gene.reverse:
                raise ValueError(f"Invalid TSS/TES or strand for {gene.gene_id}")
            upstream, body = genome_regions(tss, tes, gene.reverse, autosomes[chrom],
                                            settings["num_before"], settings["token_len_for_fetch"])
            intervals.setdefault(chrom, []).append((min(upstream[0], body[0]), max(upstream[1], body[1])))
        windows = {}
        for chrom, ranges in intervals.items():
            starts, ends = [], []
            for start, end in sorted(ranges):
                if ends and start <= ends[-1]:
                    ends[-1] = max(ends[-1], end)
                else:
                    starts.append(start)
                    ends.append(end)
            windows[chrom] = starts, ends
        return windows

    @staticmethod
    def _decode_vcf_calls(fmt, raw, n_samples, columns, has_ps):
        """Decode selected diploid genotypes and any explicit phase blocks."""
        # The Phase 1 release has a GT-only, fixed-width record layout.
        if fmt == b"GT" and len(raw) == n_samples * 4 - 1:
            data = np.frombuffer(raw + b"\t", dtype=np.uint8).reshape(n_samples, 4)[columns]
            a, sep, b, tab = data.T
            if ((np.isin(a, (48, 49, 46)) & np.isin(b, (48, 49, 46))
                 & ((sep == 124) | (sep == 47)) & (tab == 9)).all()):
                calls = 2 * (a == 49).astype(np.uint8) + (b == 49)
                calls[(sep == 47) & (a != b)] = UNPHASED_HET
                calls[(a == 46) | (b == 46)] = MISSING_CALL
                return calls, None
        keys = fmt.split(b":")
        if b"GT" not in keys:
            raise ValueError("VCF record does not carry GT")
        samples = raw.split(b"\t")
        if len(samples) != n_samples:
            raise ValueError("VCF record does not match the number of sample columns")
        gt_col = keys.index(b"GT")
        ps_col = keys.index(b"PS") if b"PS" in keys else None
        if ps_col is not None and not has_ps:
            raise ValueError("VCF records use PS without declaring it in the header")
        phase_sets = np.full(len(columns), -1, dtype=np.int32) if ps_col is not None else None
        calls = np.full(len(columns), MISSING_CALL, dtype=np.uint8)
        code = {b"0|0": HOM_REF, b"0/0": HOM_REF, b"0|1": HET_01, b"1|0": HET_10,
                b"1|1": HOM_ALT, b"1/1": HOM_ALT, b"0/1": UNPHASED_HET, b"1/0": UNPHASED_HET}
        for i, column in enumerate(columns):
            values = samples[column].split(b":")
            gt = values[gt_col] if gt_col < len(values) else b"."
            calls[i] = code.get(gt, MISSING_CALL)
            if phase_sets is not None and calls[i] in (HET_01, HET_10) and ps_col < len(values) and values[ps_col] != b".":
                ps = int(values[ps_col])
                if not 0 <= ps <= np.iinfo(np.int32).max:
                    raise ValueError(f"Invalid VCF phase set {ps}")
                phase_sets[i] = ps
        return calls, phase_sets


class _CattleShardWriter:
    """Keep only worker-local handles and reuse their read-only build inputs."""

    @classmethod
    def configure(cls, state):
        """Bind paths and tokenizer settings in a spawned writer process."""
        os.environ.setdefault("RAYON_NUM_THREADS", "1")
        logging.basicConfig(format="%(asctime)s [%(process)d] %(message)s")
        cls.logger = logging.getLogger(__name__)
        cls.logger.setLevel(state["loglevel"])
        cls.state = state
        cls.tpm = None
        cls.reference_tokens = {}

    @classmethod
    def write(cls, job):
        """Build and atomically publish one independent HDF5 file."""
        state = cls.state
        destination, tissues, genes = job
        if cls.tpm is None:
            values = np.load(state["tpm_path"], mmap_mode="r", allow_pickle=False)
            cls.tpm = pd.DataFrame(values, index=state["gene_ids"], columns=state["sample_ids"], copy=False)
        panel = _PhasedPanel._open_shared(state["panel_files"], genes.chromosome.unique())

        def panel_for(row):
            """Select the cached sample columns and metadata stats for one tissue."""
            return panel, *state["tissue_columns"][row.id]

        with FastaFile(state["genome"]) as fasta, h5py.File(state["header_path"], "r") as prepared:
            CattleGTExDataset._publish_file(destination, lambda temporary: CattleGTExDataset._write_shard(
                temporary, state["assembly"], tissues.reset_index(drop=True), genes, cls.tpm,
                panel_for, None, None, fasta, state["dna"], None, state["options"], state["settings"],
                state["negative_tpm"], cls.logger, cls.reference_tokens, None, prepared, state["prepared_rows"],
            ), staging_dir=state["staging_dir"])
        return destination


class _PhasedPanel:
    """Stage compact phased genotypes for local window queries."""

    def __init__(self, stream, all_samples, has_ps, selected, names, autosomes, windows, directory,
                 *, vcf=None, index=None, workers=1, logger=None):
        """Stage packed calls from one stream or independent indexed contigs."""
        columns = np.array([i for i, sid in enumerate(all_samples) if sid in selected])
        self.samples = [all_samples[i] for i in columns]
        stage_args = (len(all_samples), has_ps, columns, names, autosomes, windows)
        if index is None:
            staged = self._stage_lines(stream, directory, *stage_args)
        else:
            staged = self._stage_indexed(vcf, index, workers, directory, logger, *stage_args)
        self.variant_count, self.ignored_variants, seen_contigs, sites = staged
        if not seen_contigs:
            raise ValueError("No VCF contigs match FASTA autosomes; check chrom_map")
        self.genotypes = {}
        for chrom, (gt_path, ps_path, positions, refs, alts) in sites.items():
            calls = np.memmap(gt_path, dtype=np.uint8, mode="r", shape=(len(positions), (len(columns)+1)//2))
            phase_sets = np.memmap(ps_path, dtype=np.int32, mode="r", shape=(len(positions), len(columns))) if has_ps else None
            self.genotypes[chrom] = positions, refs, alts, calls, phase_sets

    def _share_sites(self, directory):
        """Export small site tables alongside the paths of the already packed calls."""
        paths = {}
        for i, (chrom, (positions, refs, alts, calls, phase_sets)) in enumerate(self.genotypes.items()):
            positions_path = directory / f"{i}.positions.npy"
            alleles_path = directory / f"{i}.alleles.npy"
            np.save(positions_path, positions, allow_pickle=False)
            alleles = np.stack((np.frombuffer(refs, dtype="S1"), np.frombuffer(alts, dtype="S1")))
            np.save(alleles_path, alleles, allow_pickle=False)
            paths[chrom] = positions_path, alleles_path, calls.filename, phase_sets.filename if phase_sets is not None else None
        return self.samples, self.variant_count, self.ignored_variants, paths

    @classmethod
    def _open_shared(cls, shared, contigs):
        """Map just the contigs needed by a shard without reading the original VCF."""
        panel = cls.__new__(cls)
        panel.samples, panel.variant_count, panel.ignored_variants, paths = shared
        n = len(panel.samples)
        panel.genotypes = {}
        for chrom in contigs:
            if chrom not in paths:
                continue
            pos_path, alleles_path, gt_path, ps_path = paths[chrom]
            positions = np.load(pos_path, mmap_mode="r", allow_pickle=False)
            refs, alts = np.load(alleles_path, mmap_mode="r", allow_pickle=False)
            calls = np.memmap(gt_path, dtype=np.uint8, mode="r", shape=(len(positions), (n+1)//2))
            ps = np.memmap(ps_path, dtype=np.int32, mode="r", shape=(len(positions), n)) if ps_path is not None else None
            panel.genotypes[chrom] = positions, refs, alts, calls, ps
        return panel

    @staticmethod
    def _stage_indexed(vcf, index, workers, directory, logger, n_samples, has_ps, columns,
                       names, autosomes, windows):
        """Run one job per canonical contig and collect the packed-file paths."""
        contigs = {}
        with TabixFile(str(vcf), index=str(index)) as source:
            for raw in source.contigs:
                contigs.setdefault(names.get(raw, raw), []).append(raw)
        if not contigs:
            raise ValueError(f"No contigs in Tabix index: {index}")
        # Aliases share one worker so ordering checks run across all their records.
        jobs = [(tuple(raw), directory / f"contig-{i}") for i, raw in enumerate(contigs.values())]
        stage = partial(_PhasedPanel._stage_contig, vcf, index, n_samples, has_ps, columns,
                        names, autosomes, windows)
        variant_count, ignored_variants = 0, 0
        seen_contigs, sites = set(), {}
        # Spawn keeps the parent's open HDF5 and FASTA handles out of the workers.
        with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            for done, (raw, (count, ignored, seen, packed)) in enumerate(pool.imap_unordered(stage, jobs), 1):
                variant_count += count
                ignored_variants += ignored
                seen_contigs.update(seen)
                sites.update(packed)
                logger.info("Staged CattleGTEx contig %s (%d/%d)", ", ".join(raw), done, len(jobs))
        return variant_count, ignored_variants, seen_contigs, sites

    @staticmethod
    def _stage_contig(vcf, index, n_samples, has_ps, columns, names, autosomes, windows, job):
        """Open the indexed input in the worker and stage its assigned contig records."""
        raw_contigs, directory = job
        directory.mkdir()
        with TabixFile(str(vcf), index=str(index)) as source:
            lines = (line.encode() for raw in raw_contigs for line in source.fetch(raw))
            return raw_contigs, _PhasedPanel._stage_lines(
                lines, directory, n_samples, has_ps, columns, names, autosomes, windows,
            )

    @staticmethod
    def _stage_lines(stream, directory, n_samples, has_ps, columns, names, autosomes, windows):
        """Validate, filter and pack a stream of VCF records without opening HDF5."""
        variant_count, ignored_variants = 0, 0
        sites = {}
        seen_contigs = set()
        previous = {}
        with ExitStack() as stack:
            streams = {}
            for line in stream:
                if not line.strip():
                    continue
                variant_count += 1
                raw_chrom, pos, _, ref, alt, _, _, _, fmt, values = line.split(b"\t", 9)
                chrom = names.get(raw_chrom.decode())
                if chrom not in autosomes:
                    continue
                seen_contigs.add(chrom)
                if chrom not in windows:
                    continue
                pos = int(pos) - 1
                if not 0 <= pos < autosomes[chrom]:
                    raise ValueError(f"VCF position outside FASTA contig {chrom}:{pos + 1}")
                starts, ends = windows[chrom]
                window = bisect_right(starts, pos) - 1
                if window < 0 or pos >= ends[window]:
                    continue
                if pos <= previous.get(chrom, -1):
                    raise ValueError(f"Unsorted or duplicate VCF position at {chrom}:{pos + 1}")
                previous[chrom] = pos
                ref, alt = ref.upper(), alt.upper()
                bases = (b"A", b"C", b"G", b"T")
                if ref not in bases or alt not in bases or ref == alt:
                    ignored_variants += 1
                    continue
                if chrom not in streams:
                    prefix = directory / str(len(sites))
                    gt_path, ps_path = prefix.with_suffix(".gt"), prefix.with_suffix(".ps")
                    gt_file = stack.enter_context(gt_path.open("wb"))
                    ps_file = stack.enter_context(ps_path.open("wb")) if has_ps else None
                    sites[chrom] = (gt_path, ps_path, [], bytearray(), bytearray())
                    streams[chrom] = gt_file, ps_file
                gt_file, ps_file = streams[chrom]
                calls, phase_sets = CattleGTExDataset._decode_vcf_calls(fmt, values.rstrip(b"\r\n"), n_samples, columns, has_ps)
                packed = calls[::2].copy()
                packed[:len(calls)//2] |= calls[1::2] << 4
                gt_file.write(packed.tobytes())
                if ps_file is not None:
                    if phase_sets is None:
                        phase_sets = np.full(len(columns), -1, dtype=np.int32)
                    ps_file.write(phase_sets.tobytes())
                _, _, positions, refs, alts = sites[chrom]
                positions.append(pos)
                refs.extend(ref)
                alts.extend(alt)
        packed = {chrom: (gt, ps, np.asarray(positions), bytes(refs), bytes(alts))
                  for chrom, (gt, ps, positions, refs, alts) in sites.items()}
        return variant_count, ignored_variants, seen_contigs, packed

    def window(self, chrom, start, reference, columns):
        """Return ordered GTs, site offsets, ALT bases and optional phase sets for a genomic span."""
        if chrom not in self.genotypes:
            return np.empty((len(columns), 0), dtype=np.uint8), np.empty(0, dtype=np.int64), np.empty(0, dtype="S1"), None
        positions, refs, alts, calls, phase_sets = self.genotypes[chrom]
        left, right = positions.searchsorted([start, start + len(reference)])
        offsets = positions[left:right] - start
        mismatch = np.frombuffer(reference, dtype="S1")[offsets] != np.frombuffer(refs, dtype="S1")[left:right]
        if mismatch.any():
            bad = offsets[np.flatnonzero(mismatch)[0]]
            raise ValueError(f"VCF REF does not match FASTA at {chrom}:{start + bad + 1}")
        data = (calls[left:right, columns // 2] >> (4 * (columns % 2))) & 15
        ps = None if phase_sets is None else phase_sets[left:right, columns].T
        return data.T, offsets, np.frombuffer(alts, dtype="S1")[left:right], ps
