import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import TokenClassifierOutput
# from src.gena_lm.modeling_bert import BertPreTrainedModel, BertModel
from typing import Optional
from dataclasses import dataclass
from transformers import AutoModel, BertConfig, ModernBertModel
from transformers.utils import cached_file
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_warning()

@dataclass
class ExpressionModelOutput(TokenClassifierOutput):
    labels_reshaped: Optional[torch.FloatTensor] = None
    labels_mask_reshaped: Optional[torch.FloatTensor] = None
    cls_loss: Optional[torch.FloatTensor] = None
    other_loss: Optional[torch.FloatTensor] = None
    deviation_loss: Optional[torch.FloatTensor] = None
    multinomial_loss: Optional[torch.FloatTensor] = None
    rank_scores: Optional[torch.FloatTensor] = None  # (B, N)
    rank_loss: Optional[torch.FloatTensor] = None  # ()
    rank_regression_loss: Optional[torch.FloatTensor] = None  # ()
   
class ExpActivation(nn.Module):
    def forward(self, x):
        return torch.exp(x)  # same shape as x
        
def cls_deviation_from_mean_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    labels_mask: torch.Tensor,
    n_keys: int,
    group_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Loss on matching deviations from the mean: deviations of logits from the group mean
    should match deviations of labels from the group mean (CLS only, mask=1 only).

    For each n_keys: group mean is computed only over positions with mask == 1.
    loss = MSE(logit_dev - label_dev) over masked positions in each group.

    logits: (B*N, L, 1)
    labels: (B*N, L, 1)
    labels_mask: (B*N, L, 1)
    n_keys: N — group size
    """
    B = logits.shape[0] // n_keys
    cls_logits = logits[:, 0:1, :]   # (B*N, 1, 1)
    cls_labels = labels[:, 0:1, :]   # (B*N, 1, 1)
    cls_mask = labels_mask[:, 0:1, :]  # (B*N, 1, 1)

    cls_logits = cls_logits.view(B, n_keys, 1, 1)   # (B, N, 1, 1)
    cls_labels = cls_labels.view(B, n_keys, 1, 1)   # (B, N, 1, 1)
    cls_mask = cls_mask.view(B, n_keys, 1, 1)       # (B, N, 1, 1)

    cnt = cls_mask.sum(dim=1, keepdim=True).clamp(min=1e-8)  # (B, 1, 1, 1)
    mean_logits = (cls_logits * cls_mask).sum(dim=1, keepdim=True) / cnt   # (B, 1, 1, 1)
    mean_labels = (cls_labels * cls_mask).sum(dim=1, keepdim=True) / cnt   # (B, 1, 1, 1)

    logit_dev = (cls_logits - mean_logits) * cls_mask   # (B, N, 1, 1)
    label_dev = (cls_labels - mean_labels) * cls_mask   # (B, N, 1, 1)
    dev_sq = (logit_dev - label_dev).pow(2)             # (B, N, 1, 1)

    loss_per_group = dev_sq.sum(dim=1) / cnt.squeeze(1)  # (B, 1, 1)
    group_has_mask = (cls_mask.sum(dim=1) > 0).view(B)  # (B,)
    if group_mask is not None:
        group_has_mask = group_has_mask & group_mask.to(cls_mask.device).bool().view(B)  # (B,)
    if group_has_mask.sum() == 0:
        return logits.new_zeros(())  # ()
    return loss_per_group[group_has_mask].mean()  # ()


def cls_multinomial_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    labels_mask: torch.Tensor,
    n_keys: int,
    min_target_max: float = 2.0,
    group_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Multinomial (NLL) loss over each n_keys for CLS token only.
    In each group of n: masked log_softmax(logits) and NLL w.r.t. target distribution
    (labels normalized per group only over positions with mask == 1).
    Positions with mask 0 participate neither in target nor in softmax normalization.

    logits:       (B*N, L, 1)
    labels:       (B*N, L, 1)
    labels_mask:  (B*N, L, 1)
    n_keys:       N — group size
    """
    B = logits.shape[0] // n_keys

    # CLS-only (B*N, 1) -> (B*N,)
    cls_logits = logits[:, 0:1, :].squeeze(-1).squeeze(-1)      # (B*N,)
    cls_labels = labels[:, 0:1, :].squeeze(-1).squeeze(-1)      # (B*N,)
    cls_mask   = labels_mask[:, 0:1, :].squeeze(-1).squeeze(-1) # (B*N,)

    # (B, N)
    cls_logits = cls_logits.view(B, n_keys)  # (B, N)
    cls_labels = cls_labels.view(B, n_keys)  # (B, N)
    cls_mask   = cls_mask.view(B, n_keys)  # (B, N)

    mask_bool = cls_mask > 0  # (B, N)
    group_has_mask = mask_bool.any(dim=1)  # (B,)
    if group_mask is not None:
        group_has_mask = group_has_mask & group_mask.to(cls_mask.device).bool().view(B)  # (B,)
    if group_has_mask.sum() == 0:
        return logits.new_zeros(())  # ()
    
       
    target_max = (cls_labels * cls_mask).max(dim=1).values  # (B,)
    keep = group_has_mask & (target_max > min_target_max)  # (B,)
    if keep.sum() == 0:
        return logits.new_zeros(())  # ()

    # G is the number of groups with a usable target distribution.
    cls_logits = cls_logits[keep]  # (G, N)
    cls_labels = cls_labels[keep]  # (G, N)
    cls_mask   = cls_mask[keep]  # (G, N)
    mask_bool  = mask_bool[keep]  # (G, N)

    eps = 1e-8
    w = cls_logits.masked_fill(~mask_bool, 0.0)  # (G, N)
    w_sum = w.sum(dim=1, keepdim=True).clamp(min=eps)  # (G, 1)

    p = w / w_sum  # (G, N)
    log_probs = torch.log(p.clamp(min=eps))  # (G, N)
    log_probs = log_probs.masked_fill(~mask_bool, 0.0)  # (G, N)

    target = cls_labels * cls_mask  # (G, N)
    target_sum = target.sum(dim=1, keepdim=True).clamp(min=eps)  # (G, 1)
    target = target / target_sum  # (G, N)

    nll_per_group = -(target * log_probs).sum(dim=1)  # (G,)

    return nll_per_group.mean()  # ()


def cls_pairwise_rank_loss(scores, targets, valid, genotype_ids=None):
    """Average pairwise logistic loss over comparable pairs and then over nonempty groups.

    Inputs are (R, N), with R ranking groups and N sample slots per group.
    Nonnegative genotype IDs identify identical diploid sequences and descriptions within a group.
    """
    left, right = torch.triu_indices(scores.size(1), scores.size(1), offset=1,
                                    device=scores.device)  # each (P,), P = N*(N-1)/2
    scores = scores.float()  # (R, N)
    targets = targets.float()  # (R, N)
    target_delta = targets[:, left] - targets[:, right]  # (R, P)
    comparable = valid[:, left] & valid[:, right] & (target_delta != 0)  # (R, P)
    if genotype_ids is not None:
        left_id, right_id = genotype_ids[:, left], genotype_ids[:, right]  # each (R, P)
        same_input = (left_id >= 0) & (left_id == right_id)  # (R, P)
        comparable = comparable & ~same_input  # (R, P)
    score_delta = scores[:, left] - scores[:, right]  # (R, P)
    margin = (target_delta.sign() * score_delta).masked_fill(~comparable, 0.0)  # (R, P)
    pair_loss = F.softplus(-margin).masked_fill(~comparable, 0.0)  # (R, P)
    pair_count = comparable.sum(dim=1)  # (R,)
    group_loss = pair_loss.sum(dim=1) / pair_count.clamp_min(1)  # (R,)
    return group_loss.sum() / (pair_count > 0).sum().clamp_min(1)  # ()


class ExpressionCounts(nn.Module):
    """
    Predict token activity and optionally rank samples within each group.

    B is the number of groups, N the sample or track slots per group, L the
    DNA token length, and D the description token length.
    DNA, descriptions, and targets accept either (B, N, ...) or (B*N, ...) input.
    Each (B, N) dataset_flag block uses 1 for shared DNA or 0 for shared description.
    Optional rank_mode has shape (B,) and uses the diploid CLS score and target.
    The output logits retain shape (B*N, L, 1) for all modes.
    """

    def __init__(
        self,
        config,
        hf_model_name_decoder,
        loss_fct=nn.MSELoss(reduction="none"),
        activation = nn.Identity(),
        num_encoder_layers = 3,
        nhead = 8,
        weight = 1,
        hidden_ff = 1024,
        bert_cpt = '/mnt/nfs_dna/DNALM/trained_models/bert_base_512_t2t_1000G_bs256_lr_1e-04_fp16/model_best.pth',
        hf: bool = False,
        hf_model_name: str = "AIRI-Institute/gena-lm-bert-large-t2t",
        desc_model_name: str = "intfloat/multilingual-e5-large-instruct",
        use_deviation_loss: bool = False,
        use_multinomial_loss: bool = False,
        weight_deviation_loss: float = 1.0,
        weight_multinomial_loss: float = 1.0,
        dropout_prob: float = 0.1,
        max_position_embeddings: int = None,
        max_position_embeddings_decoder: int = None,
        freeze_dna_encoder: bool = False,
        rank_weight: float = 1.0,
        rank_regression_weight: float = 0.0,
    ):
        super().__init__()

        if not math.isfinite(rank_weight) or rank_weight <= 0:
            raise ValueError("rank_weight must be positive and finite")
        if not math.isfinite(rank_regression_weight) or rank_regression_weight < 0:
            raise ValueError("rank_regression_weight must be nonnegative and finite")

        def _is_main_process():
            return (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            )

        updated_state_dict = None

        # 1) DNA model (GENA) 
        if hf:
            model_name = hf_model_name.lower()

            if "modern" in model_name:
                if _is_main_process():
                    print(f"Using ModernGENA from {hf_model_name}")
                _encoder_overrides = {}
                if max_position_embeddings is not None:
                    _encoder_overrides["max_position_embeddings"] = max_position_embeddings
                self.bert, info = ModernBertModel.from_pretrained(
                    hf_model_name,
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2",
                    attention_dropout=dropout_prob,
                    embedding_dropout=dropout_prob,
                    mlp_dropout=dropout_prob,
                    output_loading_info=True,
                    **_encoder_overrides,
                )
                config = self.bert.config
                if _is_main_process():
                    print("missing:", len(info["missing_keys"]), info["missing_keys"][:10])
                    print("unexpected:", len(info["unexpected_keys"]), info["unexpected_keys"][:10])
                    print("mismatched:", info.get("mismatched_keys", [])[:5])
                    print(
                        "bert dropouts:",
                        {
                            "attention_dropout": config.attention_dropout,
                            "embedding_dropout": config.embedding_dropout,
                            "mlp_dropout": config.mlp_dropout,
                        }
                    )

            elif "gena" in model_name:
                if _is_main_process():
                    print(f"Using GENA from {hf_model_name}")
                hf_config = BertConfig.from_pretrained(hf_model_name)
                self.bert = BertModel(hf_config, add_pooling_layer=False)
                weights_path = cached_file(hf_model_name, "pytorch_model.bin")
                state_dict = torch.load(weights_path, map_location="cpu")
                updated_state_dict = {
                    k.replace("bert.", ""): v
                    for k, v in state_dict.items()
                    if k.startswith("bert.")
                }
                config = hf_config

            else:
                raise ValueError(
                    f"Unsupported hf_model_name: {hf_model_name}. "
                )
        else:
            self.bert = BertModel(config, add_pooling_layer=False)
            checkpoint = torch.load(bert_cpt, map_location="cpu")
            state_dict = checkpoint["model_state_dict"]
            updated_state_dict = {k.replace("bert.", ""): v for k, v in state_dict.items()}
            missing_k, unexpected_k = self.bert.load_state_dict(updated_state_dict, strict=False)

        if updated_state_dict is not None:
            missing_k, unexpected_k = self.bert.load_state_dict(updated_state_dict, strict=False)
            if len(missing_k) != 0 and _is_main_process():
                print(f"{missing_k} were not loaded from checkpoint! These parameters were randomly initialized.")
            if len(unexpected_k) != 0 and _is_main_process():
                print(f"{unexpected_k} were found in checkpoint, but model is not expecting them!")

        # Optionally freeze the whole DNA encoder (self.bert). Kept in eval()
        # so dropout/stochastic layers stay off even while the outer model
        # trains, independent of calls to .train() elsewhere.
        self.freeze_dna_encoder = freeze_dna_encoder
        if freeze_dna_encoder:
            for p in self.bert.parameters():
                p.requires_grad = False
            self.bert.eval()
            if _is_main_process():
                frozen_params = sum(p.numel() for p in self.bert.parameters())
                print(f"[dna encoder] frozen: {frozen_params:,} params (requires_grad=False)")

        self.config = config

        # 2) Description model (qwen)
        self.desc_model_name = desc_model_name
        self.desc_model = AutoModel.from_pretrained(
            self.desc_model_name,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            attention_dropout=dropout_prob,
        )

        # torch_dtype=torch.bfloat16,
        
        if _is_main_process():
            print(
                "qwen dropouts:",
                {
                    "attention_dropout": self.desc_model.config.attention_dropout,
                }
            )

        for p in self.desc_model.parameters():
            p.requires_grad = False

        backbone = getattr(self.desc_model, "model", None)
        if backbone is None:
            backbone = self.desc_model

        layers = getattr(backbone, "layers", None)
        if layers is None:
            raise RuntimeError("Could not find layers in desc_model (expected .model.layers). Check model architecture.")

        #unfreeze last 4 blocks
        k = 4
        k = min(k, len(layers)) 

        for block in layers[-k:]:
            for p in block.parameters():
                p.requires_grad = True

        if hasattr(backbone, "norm") and backbone.norm is not None:
            for p in backbone.norm.parameters():
                p.requires_grad = True

        for block in layers[:-k]:
            block.eval()
        for block in layers[-k:]:
            block.train()

        if hasattr(backbone, "norm") and backbone.norm is not None:
            backbone.norm.train()

        if _is_main_process():
            unfrozen_blocks = []
            for i, block in enumerate(layers):
                if any(p.requires_grad for p in block.parameters()):
                    unfrozen_blocks.append(i)

            print(f"[desc_model] unfrozen transformer blocks: {unfrozen_blocks} (total blocks={len(layers)})")

            if hasattr(backbone, "norm") and backbone.norm is not None:
                norm_trainable = any(p.requires_grad for p in backbone.norm.parameters())
                norm_params = sum(p.numel() for p in backbone.norm.parameters() if p.requires_grad)
                print(f"[desc_model] backbone.norm trainable: {norm_trainable} (trainable params={norm_params:,})")
            else:
                print("[desc_model] backbone.norm: not found")

            total_trainable = sum(p.numel() for p in self.desc_model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.desc_model.parameters())
            print(f"[desc_model] trainable params: {total_trainable:,} / {total_params:,}")

            names = [n for n, p in self.desc_model.named_parameters() if p.requires_grad]
            print(f"[desc_model] trainable tensors: {len(names)}")
            for n in names[:30]:
                print("  -", n)
            if len(names) > 30:
                print(f"  - ... (+{len(names)-30} more)")

        # 3) Projection if dimensions do not match
        self.gen_hidden_size = config.hidden_size
        self.desc_hidden_size = self.desc_model.config.hidden_size
        self.dna_ln = nn.LayerNorm(self.gen_hidden_size)  # weight, bias: (H_dna,)
        self.desc_ln = nn.LayerNorm(self.gen_hidden_size)  # weight, bias: (H_dna,)

        # 4) Decoder
        if _is_main_process():
            print(f"Using ModernBERT for dercoder from {hf_model_name_decoder}")
        _decoder_overrides = {}
        if max_position_embeddings_decoder is not None:
            _decoder_overrides["max_position_embeddings"] = max_position_embeddings_decoder
        self.decoder, info2 = ModernBertModel.from_pretrained(
                hf_model_name_decoder,
                trust_remote_code=True,
                attn_implementation="flash_attention_2",
                attention_dropout=dropout_prob,
                embedding_dropout=dropout_prob,
                mlp_dropout=dropout_prob,
                output_loading_info=True,
                **_decoder_overrides,
            )
        if _is_main_process():
            print("missing:", len(info2["missing_keys"]), info2["missing_keys"][:10])
            print("unexpected:", len(info2["unexpected_keys"]), info2["unexpected_keys"][:10])
            print("mismatched:", info2.get("mismatched_keys", [])[:5])
            print(
                "decoder dropouts:",
                {
                    "attention_dropout": self.decoder.config.attention_dropout,
                    "embedding_dropout": self.decoder.config.embedding_dropout,
                    "mlp_dropout": self.decoder.config.mlp_dropout,
                }
            )




        # 6) Loss
        self.activation = activation
        self.loss_fct = loss_fct
        self.weight = weight

        self.use_deviation_loss = use_deviation_loss
        self.use_multinomial_loss = use_multinomial_loss
        self.weight_deviation_loss = weight_deviation_loss
        self.weight_multinomial_loss = weight_multinomial_loss
        self.rank_weight = rank_weight
        self.rank_regression_weight = rank_regression_weight

        dtype = next(self.bert.parameters()).dtype
        device = next(self.bert.parameters()).device

        self.desc_proj = nn.Linear(self.desc_hidden_size, self.gen_hidden_size, device=device, dtype=dtype)
        # Projection weight: (H_dna, H_desc). Bias: (H_dna,).

        # 5) Classifier
        self.classifier = nn.Linear(self.decoder.config.hidden_size, 1, device=device, dtype=dtype)
        # Classifier weight: (1, H_dec). Bias: (1,).


        if hasattr(self.decoder, "embeddings") and hasattr(self.decoder.embeddings, "tok_embeddings"):
            self.decoder.embeddings.tok_embeddings.weight.requires_grad_(False)


    def train(self, mode: bool = True):
        """Keep a frozen DNA encoder in eval mode during outer training."""
        super().train(mode)
        if getattr(self, "freeze_dna_encoder", False):
            self.bert.eval()
        return self

    def forward(
        self,
        input_ids=None,              # (B, N, L) or (B*N, L)
        attention_mask=None,         # (B, N, L) or (B*N, L)
        labels_mask=None,            # (B, N, L, 1) or (B*N, L, 1)
        labels=None,                 # (B, N, L, 1) or (B*N, L, 1)
        return_dict=None,
        desc_input_ids=None,         # (B, N, D) or (B*N, D)
        desc_attention_mask=None,    # (B, N, D) or (B*N, D)
        dataset_flag=None,           # (B, N): 1 -> INPUTS duplicates; 0 -> DESC duplicates
        input_ids_2=None,            # (B, N, L) or (B*N, L)
        attention_mask_2=None,       # (B, N, L) or (B*N, L)
        haplotype_log_tpm=None,      # (B, N) or (B*N,)
        rank_mode=None,              # (B,) bool
        rank_genotype_ids=None,      # (B, N) optional IDs local to each group
        desc_source_rows=None,       # (B, N) representative slot indices local to each group
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if dataset_flag is None:
            raise ValueError("dataset_flag must be provided and shaped (B, N)")
        
        B, N = dataset_flag.shape

        # 1) Reshape
        if input_ids is not None and input_ids.dim() == 3:          # (B, N, L) -> (B*N, L)
            if input_ids.shape[:2] != (B, N):
                raise ValueError(f"input_ids has shape {tuple(input_ids.shape)}, but dataset_flag is {(B, N)}")
            input_ids = input_ids.reshape(B * N, input_ids.shape[-1])

        if attention_mask is not None and attention_mask.dim() == 3: # (B, N, L) -> (B*N, L)
            attention_mask = attention_mask.reshape(B * N, attention_mask.shape[-1])

        if labels is not None and labels.dim() == 4:                 # (B, N, L, 1) -> (B*N, L, 1)
            labels = labels.reshape(B * N, labels.shape[-2], labels.shape[-1])

        if labels_mask is not None and labels_mask.dim() == 4:       # (B, N, L, 1) -> (B*N, L, 1)
            labels_mask = labels_mask.reshape(B * N, labels_mask.shape[-2], labels_mask.shape[-1])

        if desc_input_ids is not None and desc_input_ids.dim() == 3:                              # (B, N, D) -> (B*N, D)
            desc_input_ids = desc_input_ids.reshape(B * N, desc_input_ids.shape[-1])

        if desc_attention_mask is not None and desc_attention_mask.dim() == 3:                              # (B, N, D) -> (B*N, D)
            desc_attention_mask = desc_attention_mask.reshape(B * N, desc_attention_mask.shape[-1])

        # 2) DNA model, remove duplicates
        src = input_ids 
        if src is None:
            raise ValueError("input_ids must be provided")
        device = src.device
        BxN, seq_len = src.shape[:2]
        if B * N != BxN:
            raise ValueError(f"Batch mismatch: dataset_flag {tuple(dataset_flag.shape)} vs input_ids rows {BxN}")
        if rank_mode is not None:
            if not isinstance(rank_mode, torch.Tensor) or rank_mode.shape != (B,) or rank_mode.dtype != torch.bool:
                raise ValueError("rank_mode must be a boolean tensor shaped (B,)")
            rank_mode = rank_mode.to(device)  # (B,)
        ranking = rank_mode is not None and bool(rank_mode.any())  # scalar flag
        if ranking and labels is not None and labels_mask is None:
            raise ValueError("Ranking targets require labels_mask")
        if ranking and rank_genotype_ids is not None and rank_genotype_ids.shape != (B, N):
            raise ValueError("rank_genotype_ids must be shaped (B, N)")

        # B1 groups share DNA. B0 groups share descriptions. B1 + B0 = B.
        flag = dataset_flag.to(device).bool()  # (B, N)
        block_flag = flag[:, 0]  # (B,)
        idx_all = torch.arange(BxN, device=device)  # (B*N,)
        idx_grid = idx_all.view(B, N)  # (B, N)

        rep_inputs_idx = idx_grid[block_flag, 0]  # (B1,)
        unique_inputs_idx_mode2 = idx_grid[~block_flag, :].reshape(-1)  # (B0*N,)
        idx_unique_inputs = torch.cat([unique_inputs_idx_mode2, rep_inputs_idx], dim=0)  # (U_dna,)

        pos_in_compact = torch.full((BxN,), -1, dtype=torch.long, device=device)  # (B*N,)
        pos_in_compact[idx_unique_inputs] = torch.arange(idx_unique_inputs.numel(), device=device)  # (U_dna,)

        map_inputs = torch.empty(BxN, dtype=torch.long, device=device)  # (B*N,)
        map_inputs[unique_inputs_idx_mode2] = pos_in_compact[unique_inputs_idx_mode2]  # (B0*N,)
        if rep_inputs_idx.numel() > 0:
            rows_dup = idx_grid[block_flag, :].reshape(-1)  # (B1*N,)
            rep_pos = pos_in_compact[rep_inputs_idx]  # (B1,)
            map_inputs[rows_dup] = rep_pos.repeat_interleave(N)  # (B1*N,)

        if (map_inputs < 0).any():
            bad = (map_inputs < 0).nonzero(as_tuple=True)[0][:20]  # (up to 20,)
            raise RuntimeError(
                f"map_inputs has -1 indices : {bad.tolist()}. "
                "Check dataset_flag/idx_unique_inputs mapping."
            )

        dna_ids = input_ids[idx_unique_inputs]  # (U_dna, L)
        dna_mask = attention_mask[idx_unique_inputs]  # (U_dna, L)
        # S is the number of rows with a distinct second haplotype.
        second_rows = None
        if input_ids_2 is not None:
            if attention_mask_2 is None:
                raise ValueError("Second haplotypes require attention_mask_2")
            input_ids_2 = input_ids_2.reshape(BxN, seq_len)  # (B*N, L)
            attention_mask_2 = attention_mask_2.reshape(BxN, seq_len)  # (B*N, L)
            different = ((input_ids_2 != input_ids) | (attention_mask_2 != attention_mask)).any(dim=1)  # (B*N,)
            if (different & flag.reshape(-1)).any():
                raise ValueError("Distinct haplotypes require dataset_flag=0")
            second_rows = different.nonzero(as_tuple=True)[0]  # (S,)
            dna_ids = torch.cat((dna_ids, input_ids_2[second_rows]))  # (U_dna+S, L)
            dna_mask = torch.cat((dna_mask, attention_mask_2[second_rows]))  # (U_dna+S, L)

        bert_outputs = self.bert(
                input_ids=dna_ids,
                attention_mask=dna_mask,
                return_dict=True,
            )
        seq_compact = bert_outputs.last_hidden_state  # (U_dna+S, L, H_dna)
        sequence_output = seq_compact[map_inputs]  # (B*N, L, H_dna)

        # 3) Description model, remove duplicates.
        if desc_source_rows is not None:
            if desc_source_rows.shape != (B, N) or desc_source_rows.dtype != torch.long:
                raise ValueError("desc_source_rows must be a long tensor shaped (B, N)")
            desc_source_rows = desc_source_rows.to(device)  # (B, N)
            if ((desc_source_rows < 0) | (desc_source_rows >= N)).any():
                raise ValueError("desc_source_rows must index slots within the same group")
            source_rows = (idx_grid[:, :1] + desc_source_rows).reshape(-1)  # (B*N,)
            idx_unique_desc, map_desc = torch.unique(source_rows, return_inverse=True)  # (U_desc,), (B*N,)
        else:
            unique_desc_idx = idx_grid[block_flag, :].reshape(-1)  # (B1*N,)
            rep_desc_idx = idx_grid[~block_flag, 0]  # (B0,)
            idx_unique_desc = torch.cat([unique_desc_idx, rep_desc_idx], dim=0)  # (U_desc,)

            pos_in_compact = torch.full((BxN,), -1, dtype=torch.long, device=device)  # (B*N,)
            pos_in_compact[idx_unique_desc] = torch.arange(idx_unique_desc.numel(), device=device)  # (U_desc,)
            map_desc = torch.empty((BxN,), dtype=torch.long, device=device)  # (B*N,)
            if unique_desc_idx.numel() > 0:
                map_desc[unique_desc_idx] = pos_in_compact[unique_desc_idx]  # (B1*N,)
            if rep_desc_idx.numel() > 0:
                rows_dup = idx_grid[~block_flag, :].reshape(-1)  # (B0*N,)
                rep_pos = pos_in_compact[rep_desc_idx]  # (B0,)
                map_desc[rows_dup] = rep_pos.repeat_interleave(N)  # (B0*N,)

            if (map_desc < 0).any():
                bad = (map_desc < 0).nonzero(as_tuple=True)[0][:20]  # (up to 20,)
                raise RuntimeError(f"map_desc has -1 indices: {bad.tolist()}")

        desc_out = self.desc_model(
                input_ids=desc_input_ids[idx_unique_desc],  # (U_desc, D)
                attention_mask=desc_attention_mask[idx_unique_desc],  # (U_desc, D)
                return_dict=True,
                )
        desc_pooled = desc_out.last_hidden_state[:, -1]  # (U_desc, H_desc)
        desc_pooled = self.desc_proj(desc_pooled)  # (U_desc, H_dna)
        desc_pooled = desc_pooled.to(sequence_output.dtype)  # (U_desc, H_dna)
        desc_output = desc_pooled[map_desc]  # (B*N, H_dna)


        # M = B*N + S decoder rows, with second haplotypes appended after the first B*N.
        if second_rows is not None and second_rows.numel():
            sequence_output = torch.cat((sequence_output, seq_compact[len(idx_unique_inputs):]))  # (M, L, H_dna)
            desc_output = torch.cat((desc_output, desc_output[second_rows]))  # (M, H_dna)
            attention_mask = torch.cat((attention_mask, attention_mask_2[second_rows]))  # (M, L)

        sequence_output = self.dna_ln(sequence_output)  # (M, L, H_dna)
        desc_output = self.desc_ln(desc_output)  # (M, H_dna)
        desc_broadcast = desc_output[:, None, :] * attention_mask[:, :, None].to(sequence_output.dtype)  # (M, L, H_dna)
        sequence_output = sequence_output + desc_broadcast  # (M, L, H_dna)


        # 4) Decoder
        dec_out = self.decoder(
            inputs_embeds=sequence_output,  # (M, L, H_dna)
            attention_mask=attention_mask,  # (M, L)
            return_dict=True,
        )
        decoder_output = dec_out.last_hidden_state  # (M, L, H_dec)
        logits = self.activation(self.classifier(decoder_output))  # (M, L, 1)

        if second_rows is not None and second_rows.numel():
            first = logits[:BxN]  # (B*N, L, 1)
            a, b = first[second_rows, 0], logits[BxN:, 0]  # each (S, 1)
            average = a * 0.5 + b * 0.5  # (S, 1)
            if haplotype_log_tpm is not None:
                # log(mean(TPM) + pseudocount) in the model's target scale.
                dtype = torch.promote_types(a.dtype, torch.float32)
                log_average = (torch.logaddexp(a.to(dtype), b.to(dtype)) - math.log(2)).to(a.dtype)  # (S, 1)
                use_log = haplotype_log_tpm.reshape(-1)[second_rows, None]  # (S, 1)
                average = torch.where(use_log, log_average, average)  # (S, 1)
            cls = first[:, 0].index_copy(0, second_rows, average)  # (B*N, 1)
            logits = torch.cat((cls[:, None], first[:, 1:]), dim=1)  # (B*N, L, 1)
            decoder_output = decoder_output[:BxN]  # (B*N, L, H_dec)

        # 5) Loss
        rank_scores = logits[:, 0, 0].reshape(B, N) if ranking else None  # (B, N)
        loss = rank_loss = rank_regression_loss = None
        labels_reshaped = labels_mask_reshaped = cls_loss = deviation_loss = multinomial_loss = other_loss = None

        if labels is not None:
            labels_reshaped = labels.to(logits.device)  # (B*N, L, 1)
            labels_mask_reshaped = labels_mask.to(logits.device) if labels_mask is not None else None  # (B*N, L, 1)

            # R is the number of ranking groups. K = (B-R)*N regression rows.
            regression_logits, regression_labels = logits, labels_reshaped  # each (B*N, L, 1)
            regression_mask = labels_mask_reshaped  # (B*N, L, 1)
            regression_groups = block_flag  # (B,)
            if ranking:
                scores = rank_scores[rank_mode]  # (R, N)
                targets = labels_reshaped[:, 0, 0].reshape(B, N)[rank_mode]  # (R, N)
                valid = labels_mask_reshaped[:, 0, 0].reshape(B, N)[rank_mode] > 0  # (R, N)
                genotype_ids = rank_genotype_ids.to(device)[rank_mode] if rank_genotype_ids is not None else None  # (R, N)
                rank_loss = cls_pairwise_rank_loss(scores, targets, valid, genotype_ids)  # ()

                if self.rank_regression_weight:
                    # V is the count of labeled CLS slots in the ranking groups.
                    rank_prediction = scores[valid].float().reshape(-1, 1, 1)  # (V, 1, 1)
                    rank_target = targets[valid].float().reshape(-1, 1, 1)  # (V, 1, 1)
                    rank_error = self.loss_fct(rank_prediction, rank_target)  # (V, 1, 1)
                    rank_regression_loss = rank_error.sum() / valid.sum().clamp_min(1)  # ()

                regression_rows = (~rank_mode).repeat_interleave(N)  # (B*N,)
                regression_logits = logits[regression_rows]  # (K, L, 1)
                regression_labels = labels_reshaped[regression_rows]  # (K, L, 1)
                regression_mask = labels_mask_reshaped[regression_rows]  # (K, L, 1)
                regression_groups = block_flag[~rank_mode]  # (B-R,)

            if regression_mask is not None and regression_mask.sum().item() > 0:
                unreduced_loss = self.loss_fct(regression_logits, regression_labels)  # (K, L, 1)
                cls_mask = regression_mask[:, 0:1, :]  # (K, 1, 1)
                other_mask = regression_mask[:, 1:, :]  # (K, L-1, 1)

                if cls_mask.sum().item() > 0:
                    cls_loss = (unreduced_loss[:, 0:1, :] * cls_mask).sum() / (cls_mask.sum() + 1e-8)  # ()

                    if self.use_deviation_loss:
                        deviation_loss = cls_deviation_from_mean_loss(
                            regression_logits, regression_labels, regression_mask,
                            n_keys=N, group_mask=regression_groups,
                        )  # ()
                    if self.use_multinomial_loss:
                        multinomial_loss = cls_multinomial_loss(
                            regression_logits, regression_labels, regression_mask,
                            n_keys=N, group_mask=regression_groups,
                        )  # ()

                if other_mask.sum().item() > 0:
                    other_loss = (unreduced_loss[:, 1:, :] * other_mask).sum() / (other_mask.sum() + 1e-8)  # ()

                if cls_loss is not None and other_loss is not None:
                    loss = cls_loss + self.weight * other_loss  # ()
                elif cls_loss is not None:
                    loss = cls_loss
                elif other_loss is not None:
                    loss = self.weight * other_loss  # ()

                if loss is not None:
                    if deviation_loss is not None:
                        loss = loss + self.weight_deviation_loss * deviation_loss  # ()
                    if multinomial_loss is not None:
                        loss = loss + self.weight_multinomial_loss * multinomial_loss  # ()

            if rank_loss is not None:
                rank_objective = self.rank_weight * rank_loss  # ()
                if rank_regression_loss is not None:
                    rank_objective = rank_objective + self.rank_regression_weight * rank_regression_loss  # ()
                loss = rank_objective if loss is None else loss + rank_objective  # ()

        if loss is None and labels is not None:
            loss = logits.sum() * 0.0  # ()

        if not return_dict:
            return (loss, logits)

        hidden_states_out = (decoder_output,)

        return ExpressionModelOutput(
            loss=loss,
            logits=logits,
            hidden_states=hidden_states_out,
            attentions=bert_outputs.attentions,
            labels_reshaped=labels_reshaped,
            labels_mask_reshaped=labels_mask_reshaped,
            cls_loss=cls_loss,
            other_loss=other_loss,
            deviation_loss=deviation_loss,
            multinomial_loss=multinomial_loss,
            rank_scores=rank_scores,
            rank_loss=rank_loss,
            rank_regression_loss=rank_regression_loss,
        )
