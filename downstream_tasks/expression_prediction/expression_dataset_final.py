import datetime
import torch
from torch.utils.data import Dataset, ConcatDataset
from typing import Optional, Dict, List, Tuple, Any

import pyBigWig as bw
import pickle

import pandas as pd
import os
import numpy as np
import hashlib

import logging
from pysam import FastaFile
import re
import h5py
import tqdm
import sys
import json
from transformers import AutoTokenizer
from multiprocessing import Pool
#from downstream_tasks.expression_prediction.datasets.src.utils import convert_fm_relative_path_to_absolute_path
from pathlib import Path

def convert_fm_relative_path_to_absolute_path(path, file_mappings_path):
	"given a relative path of file and a file_mappings_path, return the absolute path"
	if os.path.isfile(file_mappings_path):
		base_path = os.path.abspath(os.path.dirname(file_mappings_path))
	elif os.path.isdir(file_mappings_path):
		base_path = os.path.abspath(file_mappings_path)
	else:
		raise ValueError(f"Invalid base_path for metadata file: {file_mappings_path}")
	return os.path.abspath(os.path.join(base_path, path))

def genome_regions(tss, tes, reverse, chromosome_length, num_before, token_len_for_fetch):
    flank = num_before * token_len_for_fetch
    if reverse:
        return (tss, min(tss + flank, chromosome_length)), (tes, tss)
    return (max(tss - flank, 0), tss), (tss, tes)


def reverse_complement(sequence):
    return sequence.translate(str.maketrans('ACGTN', 'TGCAN'))[::-1]


def encode_dna_region(tokenizer, sequence):
    encoding = tokenizer.encode_plus(sequence, return_offsets_mapping=True)
    return encoding["input_ids"][1:-1], encoding["offset_mapping"][1:-1]


def add_dna_special_tokens(tokenizer, input_ids):
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    assert cls_id is not None and sep_id is not None, "Tokenizer must have CLS/SEP"
    return [cls_id, *input_ids, sep_id]


def tokenize_description(tokenizer, text, max_length):
    return tokenizer(text, padding=False, truncation=True, max_length=max_length, return_tensors="pt")

class ExpressionDataset(Dataset):
    def __init__(
        self,
        gen_tokenizer,
        targets_path: str,
        genome: str,
        forward_intervals_path: str = None,
        reverse_intervals_path: str = None,
        loglevel: int = logging.WARNING,
        seed: int = 42,
        num_before: int = 512,
        gen_max_seq_len: int = 1024,
        transform_targets_bw=None,
        transform_targets_tpm=None,
        bw : str = "",
        tpm : str = "",
        hash_prefix = None,
        n_keys: Optional[int] = None,
        token_len_for_fetch: int = 10,
        norm_bw = False,
        text_tokenizer: str = "intfloat/multilingual-e5-large-instruct",
        text_max_seq_len: int = 1000
    ):

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(level=loglevel)

        assert sys.version_info >= (3, 8), "Python 3.8+ required"

        if isinstance(gen_tokenizer, str):
            self.gen_tokenizer = AutoTokenizer.from_pretrained(gen_tokenizer, trust_remote_code=True)
        else:
            self.gen_tokenizer = gen_tokenizer

        self.token_len_for_fetch = token_len_for_fetch

        self.gen_max_seq_len = gen_max_seq_len
        self.genome = genome
        self._genome_sizes_map = {}
        self._genome_sizes_base_dir = None
        genome_sizes_path = Path(self.genome).expanduser().parent.parent / "genome_sizes.tsv"
        if genome_sizes_path.exists():
            self._genome_sizes_base_dir = genome_sizes_path.parent
            df_sizes = pd.read_csv(genome_sizes_path, sep="\t")
            for p, size in zip(df_sizes["path"], df_sizes["size"]):
                if pd.isna(p) or pd.isna(size):
                    continue
                genome_path = Path(str(p)).expanduser()
                if not genome_path.is_absolute():
                    genome_path = self._genome_sizes_base_dir / genome_path
                self._genome_sizes_map[str(genome_path.resolve())] = size

        self.seed = seed
        np.random.seed(self.seed)
        
        self.bw = bw
        self.tpm = tpm
        self.norm_bw = norm_bw 
        
        self.targets_path = targets_path

        self.num_before = num_before
        self.transform_targets_bw = transform_targets_bw
        self.transform_targets_tpm = transform_targets_tpm

        assert forward_intervals_path is not None or reverse_intervals_path is not None, "Either forward_intervals_path or reverse_intervals_path must be provided"
        self.intervals_hash = self._name_and_size(forward_intervals_path) + "|" + self._name_and_size(reverse_intervals_path)
        if hash_prefix is None:
            self.hash_prefix = os.path.dirname(forward_intervals_path) if forward_intervals_path is not None else os.path.dirname(reverse_intervals_path)
            self.hash_prefix = os.path.join(self.hash_prefix, "dataset_hash")
        else:
            self.hash_prefix = hash_prefix

        self.read_paths()
        self._bw_key_to_col = {k: i for i, k in enumerate(self.paths.keys())}
        
        forward_genes = pd.read_csv(forward_intervals_path, sep=None, engine="python") if forward_intervals_path is not None else pd.DataFrame()
        forward_genes["strand"] = "+"
        reverse_genes = pd.read_csv(reverse_intervals_path, sep=None, engine="python") if reverse_intervals_path is not None else pd.DataFrame()
        reverse_genes["strand"] = "-"
        self.genes = pd.concat([forward_genes, reverse_genes], ignore_index=True)

        if n_keys is None:
            n_keys = len(self.paths.keys())
        self.n_keys = n_keys

        self.n_cell_chunks = ((len(self.paths.keys()) - 1) // n_keys) + 1
        self.all_keys = list(self.paths.keys())
        self.epoch = 0

        self.files_opened = False
        self.sequences = None
        self.h5_cache_path = self.get_hash_path() + ".h5"

        if os.path.exists(self.h5_cache_path):
            self.h5_cache = h5py.File(self.h5_cache_path, "r")
        else:
            self._ensure_sequences_open("token cache precomputation")
            self.precompute_tokenization()


        if self.bw:
            self.signals_cache_path = self.get_signals_hash_path() + ".h5"
            if os.path.exists(self.signals_cache_path):
                self.signals_cache = h5py.File(self.signals_cache_path, "r")
            else:
                self.precompute_signals()
                   
        if self.tpm:
            assert all(self.paths[k][1] is not None for k in self.paths), "TPM paths are not set for some of the keys"
            tpm_hash_path = self.get_tpm_hash_path()
            if os.path.exists(tpm_hash_path):
                self.logger.debug(f"Loading tpm cache from {tpm_hash_path}")
                self.tpm_lookup = pickle.load(open(tpm_hash_path, "rb"))
                assert len(self.tpm_lookup) == len(self.paths), "Number of tpm cache and paths are not the same"
                assert all(key in self.tpm_lookup for key in self.paths.keys()), "All keys in paths must be in tpm cache"
                for key, value in self.tpm_lookup.items():
                    assert pd.isna(value).sum().sum()==0, f"TPM cache contains NaN values for {key}"
            else:
                self.tpm_cache = {}
                for key, (bw_paths, tpm_path) in tqdm.tqdm(self.paths.items()):
                    self.logger.debug(f"Reading tpm from {tpm_path}")
                    tpm_df = pd.read_csv(tpm_path, dtype=np.float32)
                    self.tpm_cache[key] = tpm_df
                self.tpm_lookup = {}
                for key, tpm_df in self.tpm_cache.items():
                    self.tpm_lookup[key] = tpm_df.T.set_index(tpm_df.columns)
                pickle.dump(self.tpm_lookup, open(tpm_hash_path, "wb"))

        self.valid_indices = []
        if self.bw and not self.tpm: 
            self.valid_indices = list(range(len(self.genes)))   
        else:
            self._compute_valid_indices()
        
        self.text_tokenizer = AutoTokenizer.from_pretrained(
    text_tokenizer,
    padding_side="left"
)
        self.text_max_seq_len = text_max_seq_len
        self.text_data = {}  
        self.text_data_keys = set()
        self.desc_h5_cache_path = self.get_desc_hash_path(
            targets_path, text_tokenizer, text_max_seq_len
        )

        if os.path.exists(self.desc_h5_cache_path):
            self.desc_h5_cache = h5py.File(self.desc_h5_cache_path, "r")
        else:
            self.load_descriptions_from_json(targets_path)
            self.precompute_descriptions()
            self.desc_h5_cache = h5py.File(self.desc_h5_cache_path, "r")

    def _name_and_size(self, p: str) -> str:
        if p is None:
            return "None|0"
        path = str(p)
        name = Path(path).name
        try:
            size = os.path.getsize(path)  # bytes
        except OSError:
            if path == self.genome and self._genome_sizes_base_dir is not None:
                genome_path = Path(path).expanduser()
                if not genome_path.is_absolute():
                    genome_path = self._genome_sizes_base_dir / genome_path
                genome_size = self._genome_sizes_map.get(str(genome_path.resolve()))
                if genome_size is not None:
                    return f"{name}|{genome_size}"
            raise FileNotFoundError(f"File not found for hashing: {path}")
        return f"{name}|{size}"

    def _compute_valid_indices(self):
        self.logger.debug("Computing valid indices...")
        if not self.tpm:
            self.valid_indices = list(range(len(self.genes)))
            self.logger.info(f"TPM disabled — using all {len(self.valid_indices)} genes as valid")
            return

        for idx in range(len(self.genes)):
            gene_id = self.genes.iloc[idx]['gene_id']
            has_tpm_data = False
            for key in self.paths.keys():
                if gene_id in self.tpm_lookup[key].index:
                    has_tpm_data = True
                    break
            if has_tpm_data:
                self.valid_indices.append(idx)
        self.logger.info(f"Found {len(self.valid_indices)} valid samples out of {len(self.genes)}")

    def _ensure_sequences_open(self, required_for: str = "sequence access"):
        if self.sequences is not None:
            return
        if not self.genome or not os.path.exists(self.genome):
            raise FileNotFoundError(
                f"Genome fasta is required for {required_for}, but was not found: {self.genome}"
            )
        self.sequences = FastaFile(self.genome)
        
    def get_hash_path(self):
        m = hashlib.blake2b(digest_size=8)
        input_strings = []
        
        input_str = str('tokens')
        m.update(input_str.encode("utf-8"))
        input_strings.append(input_str)
        
        input_str = str(self.intervals_hash)
        m.update(input_str.encode("utf-8"))
        input_strings.append(input_str)
        
        input_str = self._name_and_size(self.genome)
        m.update(input_str.encode("utf-8"))
        input_strings.append(input_str)
        
        input_str = str(self.num_before)
        m.update(input_str.encode("utf-8"))
        input_strings.append(input_str)
        
        if self.token_len_for_fetch != 10: # 8 was default in first version of the dataset; TODO: remove at some point
            input_str = str(self.token_len_for_fetch)
            m.update(input_str.encode("utf-8"))
            input_strings.append(input_str)
            
        self.logger.debug(f"Hash inputs: {input_strings}")
        self.logger.debug(f"constructed hash suffix: {m.hexdigest()}")
        hash_suffix = m.hexdigest()
        hash_path = str(self.hash_prefix) + "." + hash_suffix
        return hash_path

    def get_signals_hash_path(self):
        m = hashlib.blake2b(digest_size=8)
        m.update(str('signals').encode("utf-8"))
        m.update(str(self.intervals_hash).encode("utf-8"))
        m.update(self._name_and_size(self.targets_path).encode("utf-8"))
        m.update(self._name_and_size(self.genome).encode("utf-8"))
        m.update(str(self.num_before).encode("utf-8"))
        m.update(str(self.gen_max_seq_len).encode("utf-8"))
        if self.norm_bw:
            m.update(str("norm_bw").encode("utf-8"))
        target_ids = "".join(sorted(list(self.paths.keys())))
        m.update(str(target_ids).encode("utf-8"))
        hash_suffix = m.hexdigest()
        return str(self.hash_prefix) + ".signal." + hash_suffix
    
    def get_tpm_hash_path(self):
        signals_hash_path = self.get_signals_hash_path()
        return self.hash_prefix + ".tpm." + signals_hash_path[len(self.hash_prefix) + len(".signal."):]
    
    def get_desc_hash_path(self, targets_path, text_tokenizer, text_max_seq_len):
        tokenizer_tag = text_tokenizer.replace("/", "_")
        descriptions_dir = Path(__file__).resolve().parent / "descriptions"
        descriptions_dir.mkdir(parents=True, exist_ok=True)
        targets_tag = hashlib.blake2b(
            self._name_and_size(targets_path).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        desc_cache_name = (
            f"{Path(targets_path).name}.{targets_tag}.{tokenizer_tag}.{text_max_seq_len}.description.h5"
        )
        return str(descriptions_dir / desc_cache_name)

    def get_num_keys(self):
        return len(self.paths.keys())

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _stable_gene_seed(self, gene_id: str) -> int:
        h = hashlib.blake2b(
            f"{self.seed}|{self.epoch}|{gene_id}".encode("utf-8"),
            digest_size=8
        )
        return int.from_bytes(h.digest(), "little") % (2**32)

    def _get_gene_key_order(self, gene_id: str) -> List[str]:
        rng = np.random.default_rng(self._stable_gene_seed(gene_id))
        perm = rng.permutation(len(self.all_keys))
        return [self.all_keys[i] for i in perm]

    def _get_selected_keys_for_gene(self, gene_id: str, chunk_idx: int) -> List[str]:
        ordered_keys = self._get_gene_key_order(gene_id)
        start_idx = chunk_idx * self.n_keys
        end_idx = min(start_idx + self.n_keys, len(ordered_keys))
        return ordered_keys[start_idx:end_idx]

        
    def read_paths(self):
        self.paths: Dict[str, List[Any]] = {}
        self.logger.info(f"Reading paths from {self.targets_path}")
        df = pd.read_csv(self.targets_path)
        
        self.dataset_description = df.iloc[0]['dataset_description']

        assert not df["id"].duplicated().any(), "Found duplicated id in targets_path"

        if self.bw:
            forward_colname = "forward_"+self.bw
            reverse_colname = "reverse_"+self.bw
            assert not pd.isna(df[forward_colname]).any(), f"{forward_colname} is NaN for some targets"
            assert not pd.isna(df[reverse_colname]).any(), f"{reverse_colname} is NaN for some targets"
            forward_paths = df[forward_colname].apply(lambda x: convert_fm_relative_path_to_absolute_path(x, self.targets_path)).values
            reverse_paths = df[reverse_colname].apply(lambda x: convert_fm_relative_path_to_absolute_path(x, self.targets_path)).values
            self.paths = {k:[{"+": forward_paths[ind], "-": reverse_paths[ind]}] for ind,k in enumerate(df["id"])}
            
            if self.norm_bw:
                self.logger.info("Reading metadata for normalization of bigwig tracks")
                meta_list = []
                dir_path = os.path.dirname(self.targets_path)
                for _, row in df.iterrows():
                    json_path = os.path.abspath(os.path.join(dir_path, row['metadata']))
                    with open(json_path, 'r') as f:
                        metadata = json.load(f)
                        meta_list.append(metadata)
                meta_df = pd.DataFrame(meta_list, index=df['id'])
                self.coverage_norm = {
                    k: {
                        "+": meta_df.loc[k]["forward_total_coverage"],
                        "-": meta_df.loc[k]["reverse_total_coverage"]
                    }
                    for k in df['id']
                }
        else:
            self.paths = {k:[{"+": None, "-": None}] for ind,k in enumerate(df["id"])}

        if self.tpm:
            tpm_colname = self.tpm
            assert not pd.isna(df[tpm_colname]).any(), f"{tpm_colname} is NaN for some targets"
            tpm_paths = df[tpm_colname].apply(lambda x: convert_fm_relative_path_to_absolute_path(x, self.targets_path)).values
            for ind,k in enumerate(df["id"]):
                self.paths[k].append(tpm_paths[ind])
        else:
            for ind,k in enumerate(df["id"]):
                self.paths[k].append(None)

        self.files_opened = False

    def precompute_tokenization(self):
        self.logger.info(f"Precomputing tokenization to {self.h5_cache_path}")
        temp_path = f"{self.h5_cache_path}.{os.getpid()}.temp"
        
        try:
            with h5py.File(temp_path, "w") as h5f:
                pbar = tqdm.tqdm(total=len(self.genes), desc="Tokenizing sequences")
                for idx in range(len(self.genes)):
                    gene_id = self.genes.iloc[idx]['gene_id']
                    _, tokens_df = self.tokenize_genome(idx)
                    
                    gene_group = h5f.create_group(gene_id)
                    gene_group.create_dataset('input_ids', data=tokens_df["token_id"].values.astype(np.int32))
                    gene_group.create_dataset('starts', data=tokens_df["start"].values.astype(np.int64))
                    gene_group.create_dataset('ends', data=tokens_df["end"].values.astype(np.int64))
                    gene_group.attrs['strand'] = self.genes.iloc[idx]['strand']
                    gene_group.attrs['chrom'] = tokens_df["chrom"].iloc[0]
                    
                    if idx % 100 == 0:  
                        h5f.flush()
                    
                    pbar.update(1)
                    
                pbar.close()
                h5f.flush()
            
            os.rename(temp_path, self.h5_cache_path)
            self.h5_cache = h5py.File(self.h5_cache_path, "r")
            
        except Exception as e:
            self.logger.error(f"Error creating cache: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
    
    def check_bw_genome_consistency(self, bw_handler, sequences):
        fasta_ref_lengths = {k:v for k, v in zip(sequences.references, sequences.lengths)}
        bw_ref_lengths = {k:v for k, v in bw_handler.chroms().items()}
        common_refs = set(fasta_ref_lengths.keys()) & set(bw_ref_lengths.keys())
        assert len(common_refs) > 0, f"No common references found in genome and bigwig file. Genome: {list(fasta_ref_lengths.keys())}, Bigwig: {list(bw_ref_lengths.keys())}. Genome mismatch?"
        for ref in common_refs:
            if fasta_ref_lengths[ref] != bw_ref_lengths[ref]:
                raise ValueError(f"Length of {ref} in genome and bigwig file are different. Ref: {ref}, Genome: {fasta_ref_lengths[ref]}, Bigwig: {bw_ref_lengths[ref]}")

    def open_files(self):
        """Open the bigWigs and build a fast key->col mapping."""
        if not self.bw or self.files_opened:
            return
        if getattr(self, "signals_cache", None) is not None:
            self.files_opened = True
            return
        self._ensure_sequences_open("bigWig/genome consistency checks")
        self.bigWigHandlers: Dict[str, Dict[str, Any]] = {}
        for k, (v1, v2) in self.paths.items():
            try:
                self.bigWigHandlers[k] = {strand: bw.open(path) for strand, path in v1.items()}
                for bw_handler in self.bigWigHandlers[k].values():
                    self.check_bw_genome_consistency(bw_handler, self.sequences)
            except Exception:
                self.logger.exception(f"Error opening bigwig file for key={k}, v1={v1}")

        self.files_opened = True

    def reverse_complement(self, sequence):
        complement = str.maketrans('ACGTN', 'TGCAN')
        return sequence.translate(complement)[::-1]

    def tokenize_genome(self, i):
        self._ensure_sequences_open("genome tokenization")
        row = self.genes.iloc[i]  
        chrom = row["chromosome"] 
        start = row["TSS"]
        end = row["TES"] 
        strand = row["strand"]
        reverse = 0 if strand == "+" else 1
        token_lengths = []
        
        if self.num_before > 0: 
            if (reverse == 0): # forward strand
                try:
                    sequence = self.sequences.fetch(chrom, max(start - self.num_before * self.token_len_for_fetch, 0), start).upper()
                except ValueError as e:
                    self.logger.error(f"Error sequence {i}")
            else: # reverse strand
                chrom_length = self.sequences.get_reference_length(chrom)
                try:
                    sequence = self.sequences.fetch(chrom, start, min(start + self.num_before * self.token_len_for_fetch, chrom_length)).upper()
                    sequence = self.reverse_complement(sequence)
                except ValueError as e:
                    self.logger.error(f"Error sequence {i}")
                
            encoded_sequence = self.gen_tokenizer.encode_plus(sequence, return_offsets_mapping=True)
            encoded_sequence['input_ids'] = encoded_sequence['input_ids'][1:-1]
            encoded_sequence['offset_mapping'] = encoded_sequence['offset_mapping'][1:-1]
            if len(encoded_sequence['input_ids']) < self.num_before:
                self.logger.warning(f"Trying to tokenize seq before TSS, but it's too short: {len(encoded_sequence['input_ids'])} < {self.num_before}; {chrom}: {start}-{end} ({strand})")
            tokens_before = encoded_sequence['input_ids'][-self.num_before:]
            mapping = encoded_sequence['offset_mapping'][-self.num_before:]
            
            for i, (start_i, end_i) in enumerate(mapping):
                token_id = tokens_before[i]
                if (token_id == 5):
                    if i > 0:
                        length = end_i - mapping[i-1][1] 
                    else:
                        length = end_i
                else:
                    length = end_i - start_i  
                token = self.gen_tokenizer.decode([token_id])  
                token_lengths.append((token_id, token, length))
    
        if reverse == 0:
            start_gene = start - sum(t[2] for t in token_lengths)
        else:
            start_gene = end
    
        if reverse == 0:
            try:
                sequence = self.sequences.fetch(chrom, start, end).upper()
            except ValueError as e:
                self.logger.error(f"Error sequence {i}")
        else:
            try:
                sequence = self.sequences.fetch(chrom, end, start).upper()
                sequence = self.reverse_complement(sequence)
            except ValueError as e:
                self.logger.error(f"Error sequence {i}")
        
        encoded_sequence = self.gen_tokenizer.encode_plus(sequence, return_offsets_mapping=True)
        tokens_before = encoded_sequence['input_ids'][1:-1]
        mapping = encoded_sequence['offset_mapping'][1:-1]
       
        for i, (start_i, end_i) in enumerate(mapping):
            token_id = tokens_before[i]
            if (token_id == 5):
                if i > 0:
                    length = end_i - mapping[i-1][1] 
                else:
                    length = end_i
            else:
                length = end_i - start_i 
            token = self.gen_tokenizer.decode([token_id])  
            token_lengths.append((token_id, token, length))
            
        if reverse == 1: 
            token_lengths.reverse()
        token_lengths_df = pd.DataFrame(token_lengths, columns=['token_id', 'token', 'length'])
        token_lengths_df['start'] = token_lengths_df['length'].cumsum().shift(fill_value=0) + start_gene 
        token_lengths_df['end'] = token_lengths_df['start'] + token_lengths_df['length']
        token_lengths_df['chrom'] = chrom
        if reverse == 1: 
            token_lengths_df = token_lengths_df[::-1].reset_index(drop=True)
        return start_gene, token_lengths_df

    # def process_region_signals(self, bw_handler, chrom, starts, ends, l, strand):
    #     reverse = 0 if strand == "+" else 1

    #     signals = np.zeros(l, dtype=np.float32)
        
    #     if reverse == 0:
    #         region_start = int(starts[0])
    #         region_end = int(ends[-1])
    #     else:
    #         region_start = int(starts[-1])
    #         region_end = int(ends[0])
        
    #     if region_start >= region_end:
    #         return signals
            
    #     try:
    #         intervals = bw_handler.intervals(chrom, region_start, region_end)
    #         if not intervals:
    #             return signals
                
    #         region_size = region_end - region_start
    #         position_values = np.zeros(region_size, dtype=np.float32)
    #         for interval_start, interval_end, value in intervals:
    #             rel_start = max(0, interval_start - region_start)
    #             rel_end = min(region_size, interval_end - region_start)
    #             if rel_start < rel_end:
    #                 position_values[rel_start:rel_end] = value
            
    #         for j in range(l):
    #             token_start = max(0, int(starts[j]) - region_start)
    #             token_end = min(region_size, int(ends[j]) - region_start)
    #             if token_start < token_end:
    #                 signals[j] = np.sum(position_values[token_start:token_end])
    #     except Exception as e:
    #         self.logger.error(f"Error processing signals for {chrom}:{region_start}-{region_end}: {e}")
    #     return signals

    def process_region_signals(self, bw_handler, chrom, starts, ends, l, strand):
        reverse = 0 if strand == "+" else 1
        signals = np.zeros(l, dtype=np.float32)

        if reverse == 0:
            region_start, region_end = int(starts[0]), int(ends[-1])
        else:
            region_start, region_end = int(starts[-1]), int(ends[0])

        if region_start >= region_end:
            return signals

        intervals = bw_handler.intervals(chrom, region_start, region_end)
        if not intervals:
            return signals

        region_size = region_end - region_start
        pos = np.zeros(region_size, dtype=np.float32)

        for s, e, v in intervals:
            rs = max(0, s - region_start)
            re = min(region_size, e - region_start)
            if rs < re:
                pos[rs:re] = v

        pref = np.empty(region_size + 1, dtype=np.float32)
        pref[0] = 0.0
        np.cumsum(pos, out=pref[1:])   # pref[i] = sum(pos[:i])

        ts = np.clip(starts[:l].astype(np.int64) - region_start, 0, region_size)
        te = np.clip(ends[:l].astype(np.int64)   - region_start, 0, region_size)
        return pref[te] - pref[ts]

    def precompute_signals(self):
        self.logger.info(f"Precomputing signals to {self.signals_cache_path}")
        temp_path = f"{self.signals_cache_path}.{os.getpid()}.temp"
        
        try:
            if not self.files_opened:
                self.open_files()

            with h5py.File(temp_path, "w") as h5f:
                pbar = tqdm.tqdm(total=len(self.genes), desc="Computing signals")
                
                for idx in range(len(self.genes)):
                    gene_id = self.genes.iloc[idx]['gene_id']
                    gene_group = self.h5_cache[gene_id]
                    
                    input_ids = np.array(gene_group['input_ids'])
                    starts = np.array(gene_group['starts'])
                    ends = np.array(gene_group['ends'])
                    chrom  = gene_group.attrs['chrom']
                    strand = gene_group.attrs['strand']

                    assert strand == self.genes.iloc[idx]['strand']
                    assert chrom == self.genes.iloc[idx]['chromosome']

                    l = min(len(input_ids), self.gen_max_seq_len)
                    
                    bigwig_signals = np.zeros((l, len(self.bigWigHandlers)), dtype=np.float32)

                    for i_key, (key, bw_pair) in enumerate(self.bigWigHandlers.items()):
                        track_signals = self.process_region_signals(bw_pair[strand], chrom, starts[:l], ends[:l], l, strand)
                    
                        if self.norm_bw:
                            try:
                                norm_factor = self.coverage_norm[key][strand]
                                if norm_factor > 0:
                                    track_signals /= norm_factor
                                else:
                                    self.logger.warning(f"Zero normalization factor for {key}, strand {strand}")
                            except KeyError:
                                self.logger.warning(f"Missing normalization factor for {key}, strand {strand}")
                    
                        bigwig_signals[:, i_key] = track_signals

                    
                    signals_group = h5f.create_group(gene_id)
                    signals_group.create_dataset('signals', data=bigwig_signals)
                    
                    if idx % 100 == 0: 
                        h5f.flush()
                    
                    pbar.update(1)
                
                pbar.close()
                h5f.flush()
            
            os.rename(temp_path, self.signals_cache_path)
            self.signals_cache = h5py.File(self.signals_cache_path, "r")
            
        except Exception as e:
            self.logger.error(f"Error creating signals cache: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise

    def load_descriptions_from_json(self, targets_path):
        df = pd.read_csv(targets_path)
        base_dir = os.path.dirname(targets_path)
        for idx, row in df.iterrows():
            description_id = row["id"]
            metadata_path = row["metadata"]
            full_metadata_path = metadata_path if os.path.isabs(metadata_path) else os.path.join(base_dir, metadata_path)
            if not os.path.exists(full_metadata_path):
                raise ValueError(f"Metadata file not found for id '{description_id}': {full_metadata_path}")
            with open(full_metadata_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            desc = ExpressionDataset.make_description_from_json(meta, description_id, full_metadata_path)
            self.text_data[description_id] = desc
        self.text_data_keys = set(self.text_data.keys())

    @staticmethod
    def make_description_from_json(meta, description_id, meta_path):
        if not meta or not isinstance(meta, dict) or len(meta) == 0:
            raise ValueError(f"No description data in metadata for id '{description_id}', file: {meta_path}")
        line_texts = []
        for k, v in meta.items():
            k = k.replace('_', ' ')
            v = str(v).replace('_', ' ')
            clean_k = re.sub(r'^(Characteristics|Chracteristics|Charateristics|Parameter)\\s*', '', k)
            clean_k = re.sub(r'\\[|\\]', '', clean_k).strip()
            clean_k = clean_k if clean_k else k
            clean_v = str(v).replace('"', '').strip()
            line_texts.append(f'{clean_k} is {clean_v}.')
        if not line_texts:
            raise ValueError(f"No description text generated for id '{description_id}', file: {meta_path}")
        return " ".join(line_texts)


    def precompute_descriptions(self):
        print("Precomputing description tokens to {}".format(self.desc_h5_cache_path))
        temp_path = "{}.{}.temp".format(self.desc_h5_cache_path, os.getpid())
        with h5py.File(temp_path, "w") as h5f:
            for description_id, text in tqdm.tqdm(self.text_data.items(), desc="Tokenizing descriptions"):
                encoding = self.text_tokenizer(
                    text,
                    padding=False,
                    truncation=True,
                    max_length=self.text_max_seq_len,
                    return_tensors="pt"    
                )

                grp = h5f.create_group(str(description_id))
                grp.create_dataset("input_ids", data=encoding["input_ids"][0])
                grp.create_dataset("attention_mask", data=encoding["attention_mask"][0])
            h5f.flush()
        os.rename(temp_path, self.desc_h5_cache_path)

    def __len__(self):
        return len(self.valid_indices) * self.n_cell_chunks

    def __getitem__(self, idx):
        gene_idx = idx // self.n_cell_chunks
        chunk_idx = idx % self.n_cell_chunks

        original_idx = self.valid_indices[gene_idx]
        gene_id = self.genes.iloc[original_idx]['gene_id']
        gene_group = self.h5_cache[gene_id]
        selected_keys = self._get_selected_keys_for_gene(gene_id, chunk_idx)
        n_real = len(selected_keys)

        if self.bw and not self.files_opened:
            self.open_files()

        n_tokens = gene_group["input_ids"].shape[0]
        L = min(n_tokens, self.gen_max_seq_len - 2)
        assert L>0, f"Empty token sequence for gene_id={gene_id}"
        
        input_ids = gene_group["input_ids"][:L]
        starts    = gene_group["starts"][:L]
        ends      = gene_group["ends"][:L]
        chrom  = gene_group.attrs['chrom']
        strand    = gene_group.attrs['strand']
        assert strand == self.genes.iloc[original_idx]['strand']
        assert chrom == self.genes.iloc[original_idx]['chromosome']

        cls_id = self.gen_tokenizer.cls_token_id
        sep_id = self.gen_tokenizer.sep_token_id
        assert (cls_id is not None) and (sep_id is not None), "Tokenizer must have CLS/SEP"

        tok = torch.as_tensor(input_ids, dtype=torch.long)
        seq_input_ids = torch.cat([tok.new_tensor([cls_id]), tok, tok.new_tensor([sep_id])], dim=0)
        seq_attn_mask = torch.ones(seq_input_ids.size(0), dtype=torch.long)
        seq_token_types = torch.zeros(seq_input_ids.size(0), dtype=torch.long)

        batch_input_ids   = seq_input_ids.unsqueeze(0).expand(self.n_keys, -1)
        batch_attn_mask   = seq_attn_mask.unsqueeze(0).expand(self.n_keys, -1)
        batch_token_types = seq_token_types.unsqueeze(0).expand(self.n_keys, -1)

        labels = torch.zeros((self.n_keys, L + 2, 1), dtype=torch.float32)
        labels_mask = torch.zeros((self.n_keys, L + 2, 1), dtype=torch.bool)

        if self.bw:
            if self.signals_cache is not None:
                bigwig_signals = np.array(self.signals_cache[gene_id]['signals'])  
            else:
                N_tracks = len(self.bigWigHandlers)
                bigwig_signals = np.zeros((L, N_tracks), dtype=np.float32)
                for i_key, (key, bw_pair) in enumerate(self.bigWigHandlers.items()):
                    bigwig_signals[:, i_key] = self.process_region_signals(
                        bw_pair[strand], chrom, starts, ends, L, strand
                    )
            cols = [self._bw_key_to_col[k] for k in selected_keys]
            bw_np = bigwig_signals[:L, cols].T  # (n_keys, L)
            if self.transform_targets_bw is not None:
                bw_np = self.transform_targets_bw(bw_np)
            labels[:n_real, 1:1+L, 0] = torch.from_numpy(bw_np)
            labels_mask[:n_real, 1:1+L, 0] = True

        tpm_values = np.full(self.n_keys, np.nan, dtype=np.float32)
        if self.tpm:
            for i_key, key in enumerate(selected_keys):
                if gene_id in self.tpm_lookup[key].index:
                    tpm_values[i_key] = float(self.tpm_lookup[key].loc[gene_id].iloc[0])
            if self.transform_targets_tpm is not None:
                tpm_values = self.transform_targets_tpm(tpm_values)

        tpm_mask = ~np.isnan(tpm_values)                                   # (n_keys,)
        tpm_filled = np.where(tpm_mask, tpm_values, 0.0).astype(np.float32)

        filtered_keys = [k for k, m in zip(selected_keys, tpm_mask) if m]

        labels[:, 0, 0] = torch.from_numpy(tpm_filled)
        labels_mask[:, 0, 0] = torch.from_numpy(tpm_mask).bool()

        reverse = 0 if strand == "+" else 1
        if reverse == 0 :
            start_coord = starts[0]
            end_coord   = ends[L-1]
        else:
            start_coord = starts[L-1]
            end_coord   = ends[0]

        valid_tpm_count = int(np.count_nonzero(~np.isnan(tpm_values)))

        desc_input_ids = []
        desc_attention_mask = []
        for key in selected_keys:
            grp = self.desc_h5_cache[str(key)]
            ids = torch.tensor(grp["input_ids"][()], dtype=torch.long)      
            mask = torch.tensor(grp["attention_mask"][()], dtype=torch.long) 
            desc_input_ids.append(ids)
            desc_attention_mask.append(mask)

        pad_text = "this is just padding"
        pad_enc = self.text_tokenizer(
            pad_text,
            add_special_tokens=True,
            truncation=True,
            max_length=self.text_max_seq_len,
            padding=False,
            return_tensors="pt"
        )

        self._pad_desc_ids  = pad_enc["input_ids"][0].to(torch.long)         # (Dp,)
        self._pad_desc_mask = pad_enc["attention_mask"][0].to(torch.long)    # (Dp,)

        n_missing = self.n_keys - len(desc_input_ids)
        for _ in range(n_missing):
            desc_input_ids.append(self._pad_desc_ids.clone())
            desc_attention_mask.append(self._pad_desc_mask.clone())


        # n_missing = self.n_keys - len(desc_input_ids)
        # for _ in range(n_missing):
        #     desc_input_ids.append(torch.tensor([20], dtype=torch.long))  
        #     desc_attention_mask.append(torch.tensor([1], dtype=torch.long))

        if self.bw and not self.tpm: 
            features_selected_keys = []
        else:
            features_selected_keys = filtered_keys

        features = {
            "input_ids": batch_input_ids,          
            "attention_mask": batch_attn_mask,    
            "token_type_ids": batch_token_types,  
            "labels": labels,                    
            "labels_mask": labels_mask,                    
            "selected_keys": filtered_keys,      
            "gene_id": [gene_id] * len(filtered_keys),       
            # "name": self.genes.iloc[original_idx]['gene_name'],
            "chrom": chrom,
            "reverse": reverse,
            "start": start_coord,
            "end": end_coord,
            "dataset_description": [self.dataset_description] * self.n_keys,
            "dataset_flag": torch.ones(self.n_keys, dtype=torch.float32),
            "desc_input_ids": desc_input_ids,         
            "desc_attention_mask": desc_attention_mask
        }

        return features

    def __del__(self):
        try:
            if hasattr(self, 'sequences') and self.sequences is not None:
                self.sequences.close()
        except Exception:
            pass
        try:
            if hasattr(self, 'h5_cache') and self.h5_cache is not None:
                self.h5_cache.close()
        except Exception:
            pass
        try:
            if hasattr(self, 'signals_cache') and self.signals_cache is not None:
                self.signals_cache.close()
        except Exception:
            pass
        try:
            if hasattr(self, 'bigWigHandlers'):
                for d in self.bigWigHandlers.values():
                    for h in d.values():
                        try:
                            h.close()
                        except Exception:
                            pass
        except Exception:
            pass

    def describe(self):
        result = f"ExpressionDataset(n_genes={len(self.valid_indices)}, n_cell_types={len(self.paths.keys())}, n_chunks={self.n_cell_chunks}, bw={self.bw}, tpm={self.tpm}"
        if hasattr(self, 'dataset_description'):
            result += f", dataset_description={self.dataset_description}"
        result += ")"
        return result

def worker_init_fn(worker_id):
    worker_info = torch.utils.data.get_worker_info()
    dataset = worker_info.dataset
    if isinstance(dataset, ConcatDataset):
        for ds in dataset.datasets:
            if hasattr(ds, 'open_files'):
                ds.open_files()
    else:
        if hasattr(dataset, 'open_files'):
            dataset.open_files()

class logtransform():
    def __init__(self, pseudocount=0.01):
        self.pseudocount = pseudocount
        self.rounddigits = int(abs(np.log(pseudocount)))

    def __call__(self, x):
        return np.log(x + self.pseudocount)

    def reverse(self, x):
        return np.round(np.exp(x) - self.pseudocount, self.rounddigits)


class multiplytransform():
    def __init__(self, coefficient=1.0):
        self.coefficient = float(coefficient)

    def __call__(self, x):
        return x * self.coefficient

    def reverse(self, x):
        if self.coefficient == 0:
            raise ValueError("Cannot reverse multiplytransform with coefficient=0")
        return x / self.coefficient


class ExpressionDatasetMode2(ExpressionDataset):
    def __init__(
        self,
        gen_tokenizer,
        targets_path: str,
        genome: str,
        forward_intervals_path: str = None,
        reverse_intervals_path: str = None,
        loglevel: int = logging.WARNING,
        seed: int = 42,
        num_before: int = 100,
        gen_max_seq_len: int = 1008,
        transform_targets_bw=None,
        transform_targets_tpm=None,
        bw: str = "",
        tpm: str = "",
        hash_prefix=None,
        n_keys: Optional[int] = None,
        token_len_for_fetch: int = 10,
        norm_bw=False,
        text_tokenizer: str = "intfloat/multilingual-e5-large-instruct",
        text_max_seq_len: int = 1000
    ):

        super().__init__(
            gen_tokenizer=gen_tokenizer,
            targets_path=targets_path,
            genome=genome,
            forward_intervals_path=forward_intervals_path,
            reverse_intervals_path=reverse_intervals_path,
            loglevel=loglevel,
            seed=seed,
            num_before=num_before,
            gen_max_seq_len=gen_max_seq_len,
            transform_targets_bw=transform_targets_bw,
            transform_targets_tpm=transform_targets_tpm,
            bw=bw,
            tpm=tpm,
            hash_prefix=hash_prefix,
            n_keys=n_keys, 
            token_len_for_fetch=token_len_for_fetch,
            norm_bw=norm_bw,
            text_tokenizer = text_tokenizer,
            text_max_seq_len = text_max_seq_len
        )
        if n_keys is None:
            df_targets = pd.read_csv(targets_path)
            n_keys = len(df_targets)
        self.n_keys = n_keys
        self.num_gene_chunks = (len(self.valid_indices) + self.n_keys - 1) // self.n_keys
        self.all_keys = list(self.paths.keys())
        pad_id = getattr(self.gen_tokenizer, "pad_token_id", None)
        self._pad_id = 0 if pad_id is None else pad_id
        self._pad_desc_ids = torch.tensor([20], dtype=torch.long)
        self._pad_desc_mask = torch.tensor([1], dtype=torch.long)

    def _stable_cell_seed(self, cell_id: str) -> int:
        h = hashlib.blake2b(
            f"{self.seed}|{self.epoch}|{cell_id}".encode("utf-8"),
            digest_size=8
        )
        return int.from_bytes(h.digest(), "little") % (2**32)

    def _get_cell_gene_order(self, cell_id: str) -> List[int]:
        rng = np.random.default_rng(self._stable_cell_seed(cell_id))
        perm = rng.permutation(len(self.valid_indices))
        return [self.valid_indices[i] for i in perm]

    def _get_selected_gene_indices_for_cell(self, cell_id: str, chunk_idx: int) -> List[int]:
        ordered_gene_indices = self._get_cell_gene_order(cell_id)
        start_idx = chunk_idx * self.n_keys
        end_idx = min(start_idx + self.n_keys, len(ordered_gene_indices))
        return ordered_gene_indices[start_idx:end_idx]

    @staticmethod
    def _pad_to_len(t: torch.Tensor, L: int, fill):
        if t.shape[0] == L:
            return t
        out = torch.full((L,) + t.shape[1:], fill, dtype=t.dtype)
        out[: t.shape[0]] = t
        return out

    def __len__(self):
        return len(self.all_keys) * self.num_gene_chunks

    def __getitem__(self, idx):
        cell_chunk = idx // self.num_gene_chunks
        gene_chunk = idx % self.num_gene_chunks
        cell_id = self.all_keys[cell_chunk]

        gene_indices = self._get_selected_gene_indices_for_cell(cell_id, gene_chunk)
        n_real = len(gene_indices)
        assert n_real > 0, "Empty gene_indices chunk"

        if self.bw and not self.files_opened:
            self.open_files()

        cls_id = self.gen_tokenizer.cls_token_id or self.gen_tokenizer.bos_token_id
        sep_id = self.gen_tokenizer.sep_token_id or self.gen_tokenizer.eos_token_id
        assert (cls_id is not None) and (sep_id is not None), "Tokenizer must have CLS/SEP"

        col = self._bw_key_to_col[cell_id] if (self.bw and self._bw_key_to_col) else None

        seqs, attns, toktypes = [], [], []
        labels_list, masks_list = [], []
        tpm_list = []

        # names, gene_ids, chroms = [], [], []
        gene_ids, chroms = [], []
        reverses, starts_meta, ends_meta = [], [], []
        lengths = []

        for gi in gene_indices:
            row = self.genes.iloc[gi]
            gene_id = row["gene_id"]
            gene_group = self.h5_cache[gene_id]

            n_tokens = gene_group["input_ids"].shape[0]
            L = min(n_tokens, self.gen_max_seq_len - 2)
            assert L > 0, f"Empty token sequence for gene_id={gene_id}"

            input_ids = gene_group["input_ids"][:L]
            starts    = gene_group["starts"][:L]
            ends      = gene_group["ends"][:L]
            chrom  = gene_group.attrs['chrom']
            strand = gene_group.attrs["strand"]
            assert strand == row["strand"]
            assert chrom  == row["chromosome"]

            tok = torch.as_tensor(input_ids, dtype=torch.long)
            seq = torch.cat([tok.new_tensor([cls_id]), tok, tok.new_tensor([sep_id])], dim=0)  # (L+2,)
            attn = torch.ones(seq.size(0), dtype=torch.long)
            tokt = torch.zeros(seq.size(0), dtype=torch.long)

            seqs.append(seq)
            attns.append(attn)
            toktypes.append(tokt)
            lengths.append(seq.size(0))

            lab2 = torch.zeros(seq.size(0), 1, dtype=torch.float32)
            msk2 = torch.zeros(seq.size(0), 1, dtype=torch.bool)

            if self.bw:
                assert col is not None
                if getattr(self, "signals_cache", None) is not None:
                    lab_np = self.signals_cache[gene_id]["signals"][:L, col].astype(np.float32, copy=False)  # (L,)
                else:
                    bw_handler = self.bigWigHandlers[cell_id][strand]
                    lab_np = self.process_region_signals(bw_handler, chrom, starts, ends, L, strand)  # (L,)

                if self.transform_targets_bw is not None:
                    lab_np = self.transform_targets_bw(lab_np[:, None]).squeeze(-1)

                lab2[1:1+L, 0] = torch.from_numpy(lab_np)
                msk2[1:1+L, 0] = True

            labels_list.append(lab2)
            masks_list.append(msk2)

            reverse = 0 if strand == "+" else 1
            if reverse == 0:
                start_coord = int(starts[0])
                end_coord   = int(ends[L-1])
            else:
                start_coord = int(starts[L-1])
                end_coord   = int(ends[0])

            gene_ids.append(gene_id)
            # names.append(row["gene_name"])
            chroms.append(chrom)
            reverses.append(int(reverse))
            starts_meta.append(start_coord)
            ends_meta.append(end_coord)

            if self.tpm:
                try:
                    tpm_list.append(float(self.tpm_lookup[cell_id].loc[gene_id].iloc[0]))
                except KeyError:
                    tpm_list.append(np.nan)
            else:
                tpm_list.append(np.nan)

        Lmax = max(lengths) if lengths else 2

        batch_input_ids   = torch.stack([self._pad_to_len(x, Lmax, self._pad_id) for x in seqs], dim=0)
        batch_attn_mask   = torch.stack([self._pad_to_len(x, Lmax, 0) for x in attns], dim=0)
        batch_token_types = torch.stack([self._pad_to_len(x, Lmax, 0) for x in toktypes], dim=0)
        batch_labels      = torch.stack([self._pad_to_len(x, Lmax, 0.0) for x in labels_list], dim=0)
        batch_mask        = torch.stack([self._pad_to_len(x, Lmax, False) for x in masks_list], dim=0)

        current_bs = batch_input_ids.shape[0]
        if current_bs < self.n_keys:
            pad_rows = self.n_keys - current_bs
            batch_input_ids   = torch.cat([batch_input_ids, torch.full((pad_rows, Lmax), self._pad_id, dtype=torch.long)], dim=0)
            batch_attn_mask   = torch.cat([batch_attn_mask, torch.zeros((pad_rows, Lmax), dtype=torch.long)], dim=0)
            batch_token_types = torch.cat([batch_token_types, torch.zeros((pad_rows, Lmax), dtype=torch.long)], dim=0)
            batch_labels      = torch.cat([batch_labels, torch.zeros((pad_rows, Lmax, 1), dtype=torch.float32)], dim=0)
            batch_mask        = torch.cat([batch_mask, torch.zeros((pad_rows, Lmax, 1), dtype=torch.bool)], dim=0)

            tpm_list.extend([np.nan] * pad_rows)

        tpm_values = np.asarray(tpm_list, dtype=np.float32)
        if self.transform_targets_tpm is not None:
            tpm_values = np.asarray(self.transform_targets_tpm(tpm_values), dtype=np.float32)

        tpm_t  = torch.from_numpy(tpm_values)    
        tpm_ok = ~torch.isnan(tpm_t)                       
        batch_labels[:, 0, 0] = torch.where(tpm_ok, tpm_t, torch.zeros_like(tpm_t))
        batch_mask[:, 0, 0]   = tpm_ok

        grp = self.desc_h5_cache[str(cell_id)]
        desc_ids = torch.tensor(grp["input_ids"][()], dtype=torch.long)
        desc_msk = torch.tensor(grp["attention_mask"][()], dtype=torch.long)
        desc_input_ids = [desc_ids.clone() for _ in range(self.n_keys)]
        desc_attention_mask = [desc_msk.clone() for _ in range(self.n_keys)]

        if self.bw and not self.tpm: 
            features_gene_id = []
        else:
            features_gene_id = gene_ids

        features = {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attn_mask,
            "token_type_ids": batch_token_types,
            "labels": batch_labels,
            "labels_mask": batch_mask,
            "selected_keys": [cell_id] * len(features_gene_id),
            "gene_id": features_gene_id,
            # "name": names,
            "chrom": chroms,
            "reverse": reverses,
            "start": starts_meta,
            "end": ends_meta,
            "dataset_description": [self.dataset_description] * self.n_keys,
            "dataset_flag": torch.zeros(self.n_keys, dtype=torch.float32),  
            "desc_input_ids": desc_input_ids,
            "desc_attention_mask": desc_attention_mask,
        }
        return features


class FixedDescriptionsMixin:
    """
    Fix for the bug in make_description_from_json.

    In ExpressionDataset.make_description_from_json the regexes are written with a DOUBLED
    backslash inside raw strings:
        r'^(Characteristics|...|Parameter)\\s*'  -> requires a literal backslash after the prefix
        r'\\[|\\]'                              -> means "a backslash, then the class [|\\]"
    Both compile without errors but do nothing: the prefix is not stripped and the brackets
    are not removed. As a result keys like 'Characteristics [cell type]' end up in the
    description as is (this affects e.g. ATACseq_Egor_Human, where every file has such keys).

    The mixin does NOT change the behaviour of the old classes: they stay as they were, so
    already trained models keep reading exactly the same descriptions.

    It does three things:
      1. correct regexes;
      2. calls make_description_from_json through self — the base load_descriptions_from_json
         hardcodes it as ExpressionDataset.make_description_from_json, so overriding the
         staticmethod alone would not be enough;
      3. a separate description cache path (.fixeddesc) — otherwise the new descriptions
         would be written into the same h5 that the old models read.
    """

    @staticmethod
    def make_description_from_json(meta, description_id, meta_path):
        if not meta or not isinstance(meta, dict) or len(meta) == 0:
            raise ValueError(f"No description data in metadata for id '{description_id}', file: {meta_path}")
        line_texts = []
        for k, v in meta.items():
            k = k.replace('_', ' ')
            v = str(v).replace('_', ' ')
            clean_k = re.sub(r'^(Characteristics|Chracteristics|Charateristics|Parameter)\s*', '', k)
            clean_k = re.sub(r'[\[\]]', '', clean_k).strip()
            clean_k = clean_k if clean_k else k
            clean_v = str(v).replace('"', '').strip()
            line_texts.append(f'{clean_k} is {clean_v}.')
        if not line_texts:
            raise ValueError(f"No description text generated for id '{description_id}', file: {meta_path}")
        return " ".join(line_texts)

    def load_descriptions_from_json(self, targets_path):
        # a copy of the base version; the only difference is the call through self instead of
        # the hardcoded ExpressionDataset.make_description_from_json
        df = pd.read_csv(targets_path)
        base_dir = os.path.dirname(targets_path)
        for idx, row in df.iterrows():
            description_id = row["id"]
            metadata_path = row["metadata"]
            full_metadata_path = metadata_path if os.path.isabs(metadata_path) else os.path.join(base_dir, metadata_path)
            if not os.path.exists(full_metadata_path):
                raise ValueError(f"Metadata file not found for id '{description_id}': {full_metadata_path}")
            with open(full_metadata_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            desc = self.make_description_from_json(meta, description_id, full_metadata_path)
            self.text_data[description_id] = desc
        self.text_data_keys = set(self.text_data.keys())

    def get_desc_hash_path(self, targets_path, text_tokenizer, text_max_seq_len):
        base = super().get_desc_hash_path(targets_path, text_tokenizer, text_max_seq_len)
        return base.replace(".description.h5", ".fixeddesc.description.h5")


class ExpressionDatasetFixedDesc(FixedDescriptionsMixin, ExpressionDataset):
    """ExpressionDataset with a fixed make_description_from_json."""
    pass


class ExpressionDatasetMode2FixedDesc(FixedDescriptionsMixin, ExpressionDatasetMode2):
    """ExpressionDatasetMode2 with a fixed make_description_from_json."""
    pass


class MethylationDataset(ExpressionDatasetFixedDesc):
    """
    WGBS methylation (WGBS_human).

    BigWig semantics (verified on GSM5652176/GSM5652177):
      * the track holds ONLY CpGs, each as an interval of exactly 2 bp (C and G), with the same
        value on both bases;
      * a value in [0, 1] is the methylation fraction (beta) in this sample;
      * a value == -1 means the CpG exists but has no coverage in THIS sample -> signal undefined;
      * a position absent from the track (.values() -> nan) is a non-CpG (or has no coverage in any
        sample) -> undefined;
      * the set of CpG positions is identical across samples, only the -1 positions differ.

    The per-token target is the MEAN over the defined CpGs inside that token.
    A token without a single defined CpG -> NaN -> excluded from the loss via labels_mask.
    """

    def __init__(self, *args, **kwargs):
        assert not kwargs.get("norm_bw", False), (
            "norm_bw does not apply to methylation: the value is already normalised (a 0..1 "
            "fraction), and WGBS metadata has no forward/reverse_total_coverage"
        )
        # beta is already in [0, 1], so a logtransform makes no sense here. The key requirement
        # is that the transform MUST PRESERVE NaN: NaN marks tokens without defined CpGs, and
        # labels_mask is built from them in __getitem__. Check this by probing, not by type.
        _tr = kwargs.get("transform_targets_bw")
        if _tr is not None:
            _probe = _tr(np.array([np.nan, 0.5], dtype=np.float32))
            assert np.isnan(np.asarray(_probe)[0]), (
                f"transform_targets_bw={_tr!r} does not preserve NaN. NaN marks tokens without "
                "defined CpGs; if it is overwritten they enter the loss as real values."
            )
        assert not kwargs.get("tpm"), "MethylationDataset only works with bw targets"
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx):
        """
        The base class sets labels_mask=True unconditionally, but here 0 is a real value
        (the CpG is covered and unmethylated), not "no data". Tokens without defined CpGs arrive
        from process_region_signals as NaN and must be removed from the loss.

        NaN must be zeroed in labels: the loss computes unreduced_loss * labels_mask, and
        NaN * 0 = NaN, so a single unmasked NaN would poison the sum over the whole batch.

        `&` preserves the original mask semantics: padding rows [n_real:] and the CLS/SEP
        positions are already False and stay that way.
        """
        features = super().__getitem__(idx)
        labels = features["labels"]
        undefined = torch.isnan(labels)
        features["labels"] = torch.nan_to_num(labels, nan=0.0)
        features["labels_mask"] = features["labels_mask"] & ~undefined
        return features

    def get_signals_hash_path(self):
        # discriminator so that a signal cache computed with the SUM is not reused
        return super().get_signals_hash_path() + ".cpgmean"

    def process_region_signals(self, bw_handler, chrom, starts, ends, l, strand):
        """
        Mean over the defined CpGs per token (instead of the sum used by the base class).

        Two prefix arrays instead of one: the sum of values and the count of defined positions.
        mean = sum / count; when count == 0 -> NaN (the token goes under the mask).

        Positions untouched by any interval (non-CpG) stay (0, 0) and affect neither the
        numerator nor the denominator. A CpG with value -1 is skipped entirely.

        Each CpG spans exactly 2 bases with the same value, so sum/count over bases is
        numerically equal to the mean over CpGs. The only deviation is a CpG split by a token
        boundary: it enters each neighbouring token with weight 1/2.
        """
        reverse = 0 if strand == "+" else 1

        if reverse == 0:
            region_start, region_end = int(starts[0]), int(ends[-1])
        else:
            region_start, region_end = int(starts[-1]), int(ends[0])

        out = np.full(l, np.nan, dtype=np.float32)
        if region_start >= region_end:
            return out

        intervals = bw_handler.intervals(chrom, region_start, region_end)
        if not intervals:
            return out

        region_size = region_end - region_start
        val = np.zeros(region_size, dtype=np.float64)
        cnt = np.zeros(region_size, dtype=np.float64)

        for s, e, v in intervals:
            if v < 0:  # -1: a CpG with no coverage in this sample -> undefined
                continue
            rs = max(0, s - region_start)
            re = min(region_size, e - region_start)
            if rs < re:
                val[rs:re] = v
                cnt[rs:re] = 1.0

        pref_v = np.concatenate(([0.0], np.cumsum(val)))
        pref_c = np.concatenate(([0.0], np.cumsum(cnt)))

        ts = np.clip(np.asarray(starts[:l], dtype=np.int64) - region_start, 0, region_size)
        te = np.clip(np.asarray(ends[:l], dtype=np.int64) - region_start, 0, region_size)

        sum_tok = pref_v[te] - pref_v[ts]
        cnt_tok = pref_c[te] - pref_c[ts]

        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(cnt_tok > 0, sum_tok / cnt_tok, np.nan).astype(np.float32)
        return out
class TSSWindowMixin:
    """Symmetric token window around the TSS.

    The base class takes num_before tokens upstream of the TSS and then the
    gene body TSS..TES, so the downstream extent varies with gene length.
    Here both sides are fixed in tokens: num_before upstream and num_after
    downstream, and TES is ignored entirely.

    As in the base class, token_len_for_fetch is only a rough bytes-per-token
    estimate used to fetch enough raw sequence before tokenizing; the exact
    boundaries come from the tokenizer offsets.

    num_after defaults to gen_max_seq_len - num_before, so the two sides
    together fill the whole context. The token cache path gets an .afterN
    suffix so these windows never share a cache with the base class.
    """

    def __init__(self, *args, num_after=None, **kwargs):
        self._num_after_arg = num_after
        super().__init__(*args, **kwargs)

    @property
    def num_after(self):
        if getattr(self, '_num_after_arg', None) is None:
            return max(0, self.gen_max_seq_len - self.num_before)
        return self._num_after_arg

    def get_hash_path(self):
        return super().get_hash_path() + f".after{self.num_after}"

    def _tokens_from(self, seq, take_last, limit):
        """Tokenize seq and keep `limit` tokens from the tail or the head."""
        enc = self.gen_tokenizer.encode_plus(seq, return_offsets_mapping=True)
        ids = enc['input_ids'][1:-1]
        mapping = enc['offset_mapping'][1:-1]
        if len(ids) < limit:
            self.logger.warning(
                f"window shorter than requested: {len(ids)} < {limit} tokens")
        if take_last:
            ids, mapping = ids[-limit:], mapping[-limit:]
        else:
            ids, mapping = ids[:limit], mapping[:limit]

        out = []
        for i, (s_i, e_i) in enumerate(mapping):
            tid = ids[i]
            if tid == 5:                      # unknown token: same rule as the base class
                length = e_i - mapping[i - 1][1] if i > 0 else e_i
            else:
                length = e_i - s_i
            out.append((tid, self.gen_tokenizer.decode([tid]), length))
        return out

    def tokenize_genome(self, i):
        self._ensure_sequences_open("genome tokenization")
        row = self.genes.iloc[i]
        chrom = row["chromosome"]
        tss = int(row["TSS"])
        reverse = 0 if row["strand"] == "+" else 1
        chrom_length = self.sequences.get_reference_length(chrom)

        span_before = self.num_before * self.token_len_for_fetch
        span_after = self.num_after * self.token_len_for_fetch

        before, after = [], []

        if self.num_before > 0:
            if reverse == 0:
                seq = self.sequences.fetch(chrom, max(tss - span_before, 0), tss).upper()
            else:
                seq = self.sequences.fetch(chrom, tss, min(tss + span_before, chrom_length)).upper()
                seq = self.reverse_complement(seq)
            before = self._tokens_from(seq, take_last=True, limit=self.num_before)

        if self.num_after > 0:
            if reverse == 0:
                seq = self.sequences.fetch(chrom, tss, min(tss + span_after, chrom_length)).upper()
            else:
                seq = self.sequences.fetch(chrom, max(tss - span_after, 0), tss).upper()
                seq = self.reverse_complement(seq)
            after = self._tokens_from(seq, take_last=False, limit=self.num_after)

        token_lengths = before + after          # reading order

        # leftmost genomic coordinate of the window
        if reverse == 0:
            start_gene = tss - sum(t[2] for t in before)
        else:
            start_gene = tss - sum(t[2] for t in after)

        if reverse == 1:
            token_lengths = list(reversed(token_lengths))

        df = pd.DataFrame(token_lengths, columns=['token_id', 'token', 'length'])
        df['start'] = df['length'].cumsum().shift(fill_value=0) + start_gene
        df['end'] = df['start'] + df['length']
        df['chrom'] = chrom
        if reverse == 1:
            df = df[::-1].reset_index(drop=True)
        return start_gene, df


class ExpressionDatasetTSSWindow(TSSWindowMixin, ExpressionDatasetFixedDesc):
    """ExpressionDatasetFixedDesc with a symmetric token window around the TSS."""
    pass


class ExpressionDatasetMode2TSSWindow(TSSWindowMixin, ExpressionDatasetMode2FixedDesc):
    """ExpressionDatasetMode2FixedDesc with a symmetric token window around the TSS."""
    pass


class MethylationDatasetTSSWindow(TSSWindowMixin, MethylationDataset):
    """MethylationDataset with a symmetric token window around the TSS.

    Keeps the methylation signal handling of MethylationDataset (mean over the
    defined CpGs per token, NaN tokens masked out of the loss) and replaces the
    windowing: the region is num_before tokens upstream and num_after
    downstream of the TSS instead of TSS..TES from the interval file.

    With num_before=0 this gives exactly gen_max_seq_len tokens starting at the
    interval start, so a fixed-length window can be had without re-cutting the
    interval files.
    """
    pass
