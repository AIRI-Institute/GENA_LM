"""Collation and model inputs for the expression fine-tuning runner."""

import torch
from torch.nn.functional import pad


HAPLOTYPE_KEYS = ("input_ids_2", "attention_mask_2", "haplotype_log_tpm")


def collate_expression_batch(batch, dna_pad_id, text_pad_id):
    dna_length = max(item["input_ids"].shape[1] for item in batch)
    slots = max(item["input_ids"].shape[0] for item in batch)
    text_length = max(1, max(ids.numel() for item in batch for ids in item["desc_input_ids"]))
    has_haplotypes = any("input_ids_2" in item for item in batch)
    has_sample_descriptions = any("desc_source_rows" in item for item in batch)
    dna_pad = {"input_ids": dna_pad_id, "attention_mask": 0, "token_type_ids": 0}
    if has_haplotypes:
        dna_pad.update(input_ids_2=dna_pad_id, attention_mask_2=0)
    metadata = ("gene_id", "selected_keys", "dataset_description", "name", "chrom",
                "reverse", "start", "end")
    result = {key: [item[key] for item in batch if key in item] for key in metadata}
    if any("tissue" in item for item in batch):
        result["tissue"] = [item.get("tissue") for item in batch]
    result.update({key: [] for key in (*dna_pad, "labels", "labels_mask", "dataset_flag",
                                      "desc_input_ids", "desc_attention_mask")})
    if has_haplotypes:
        result["haplotype_log_tpm"] = []
    if has_sample_descriptions:
        result["desc_source_rows"] = []
    tpm = []
    for item in batch:
        extra = slots - item["input_ids"].shape[0]
        padded_rows = {}
        for key, value in dna_pad.items():
            primary_key = key[:-2] if key.endswith("_2") else key
            tensor = item[key] if key in item else item[primary_key]
            tensor = pad(tensor, (0, dna_length - tensor.shape[1]), value=value)
            padded_rows[key] = tensor[:1]
            result[key].append(torch.cat((tensor, padded_rows[primary_key].expand(extra, -1)), dim=0))
        for key in ("labels", "labels_mask"):
            tensor = item[key]
            result[key].append(pad(tensor, (0, 0, 0, dna_length - tensor.shape[1], 0, extra)))
        flag = item["dataset_flag"]
        result["dataset_flag"].append(torch.cat((flag, flag[:1].expand(extra))))
        if has_sample_descriptions:
            source_rows = item.get("desc_source_rows")  # (N_item,)
            if source_rows is None:
                source_rows = torch.arange(len(flag)) * flag[0].bool()  # (N_item,)
            result["desc_source_rows"].append(pad(source_rows, (0, extra), value=0))  # (N,)
        if has_haplotypes:
            result["haplotype_log_tpm"].append(pad(
                item.get("haplotype_log_tpm", torch.zeros_like(flag, dtype=torch.bool)), (0, extra),
            ))
        for key, value in (("desc_input_ids", text_pad_id), ("desc_attention_mask", 0)):
            rows = [pad(tensor, (text_length - tensor.numel(), 0), value=value) for tensor in item[key]]
            result[key].append(torch.stack(rows + rows[:1] * extra))
        if "tpm" in item:
            tpm.append(pad(item["tpm"], (0, extra)))

    for key in result.keys() - {*metadata, "tissue"}:
        result[key] = torch.stack(result[key])
    if tpm:
        result["tpm"] = torch.stack(tpm)
    if any(item.get("rank_mode", False) for item in batch):
        result["rank_mode"] = torch.tensor([item.get("rank_mode", False) for item in batch],
                                           dtype=torch.bool)  # (B,)
        if any("rank_genotype_ids" in item for item in batch):
            genotype_ids = torch.full((len(batch), slots), -1, dtype=torch.long)  # (B, N)
            for row, item in enumerate(batch):
                if "rank_genotype_ids" in item:
                    ids = item["rank_genotype_ids"]  # (N_item,)
                    genotype_ids[row, :ids.numel()] = ids  # (N_item,)
            result["rank_genotype_ids"] = genotype_ids  # (B, N)
    return result


def expression_model_batch(batch):
    keys = ("input_ids", "attention_mask", "labels_mask", "dataset_flag", "labels",
            "gene_id", "selected_keys", "dataset_description", "desc_input_ids", "desc_attention_mask")
    result = {key: batch[key] for key in keys}
    result.update({key: batch[key] for key in (*HAPLOTYPE_KEYS, "tissue", "rank_mode", "rank_genotype_ids", "desc_source_rows")
                   if key in batch})
    return result
