# Guide: data preparation and model fine-tuning

Instructions for `GENA_LM/downstream_tasks/expression_prediction`.

The order of work is always the same:

```
data  → file_mappings + metadata      (section 2)
      → qnorm                         (section 3)
      → experiment config             (section 4)
      → cache precompute              (section 5)
      → training                      (section 6)
```

If the data is already prepared and you only need to fine-tune the model, go to sections 4–6.

---

## 1. Environment

### 1.1. Variables

Everything hinges on `GENALM_HOME`, which is expected to contain a `GENA_LM` folder:

```
$GENALM_HOME/
├── GENA_LM/                # repository, expression branch
├── models/                 # backbones and decoders
├── runs/                   # checkpoints are written here
├── soft/t5-experiments/    # trainer wrapper
```

```bash
export GENALM_HOME=/path/to/your/workdir
export EP="$GENALM_HOME/GENA_LM/downstream_tasks/expression_prediction"
```

In the configs the same thing is written as `${oc.env:GENALM_HOME}` → `${HOME_PATH}`.

### 1.2. Installing the environment

```bash
conda create -n expression python=3.11
conda activate expression
pip install -r "$EP/requirements.txt"

mkdir -p "$GENALM_HOME/soft" && cd "$GENALM_HOME/soft"
git clone --branch feat/trainer_with_accelerate https://github.com/yurakuratov/t5-experiments.git
cd t5-experiments
sed -i 's/requirements-lm-tools.txt/requirements-lm-tools-accel.txt/' setup.py
python -m pip install -e .
```

Additionally: `pip install qnorm` for normalizing tabular data (3.1); `pyBigWig` and `matplotlib` for bigWig (3.2).

### 1.3. Layout of the main folder

```
expression_prediction/
├── configs/                       # experiments (*.yaml); configs/legacy/ is an archive
├── datasets/
│   ├── data/                      # <DATASET>/, genomes/, file_mappings/, tpm/, bw/
│   ├── src/                       # data preparation scripts and tabular qnorm
│   └── README.md                  # where to download ready-made data from
├── intervals/                     # intervals + dataset_hash.*.h5 caches
├── descriptions/                  # description embedding caches
├── src/precompute_datasets.py     # cache warm-up
├── expression_dataset_final.py    # dataset classes
├── expression_model_final.py      # ExpressionCounts model
├── run_expression_finetuning_final.py
└── finetune_expression.sh         # training launcher
```

---

## 2. Preparing datasets

### 2.1. Dataset folder

```
$EP/datasets/data/<DATASET_NAME>/
├── file_mappings.csv          # dataset index
├── metadata/<sample>.json     # one per track
└── tpm/<sample>.csv           # or cpm/ — 1×N tables; for coverage, bigWig files instead
```

After normalization, `<sample>_qnorm.csv` and `file_mappings_qnorm.csv` appear alongside them — the originals are left untouched.

### 2.2. `file_mappings.csv`

| Column | Description |
|---|---|
| `id` | unique track ID; usually an md5 of the metadata contents |
| `metadata` | path to the metadata json |
| `assay` | CAGE, ATAC, RNAseq, scRNA, snRNA… |
| `genome` | `hg38`, `mm10`, `GCF_...` |
| `processed` | who prepared the data |
| `dataset_description` | dataset description; metric names are built from it (4.5) |
| tabular: `csv` / `tsv` / `CPM` / `tpm` | the column name is specified in the config via the `tpm:` field |
| `forward_bw`, `reverse_bw` | for coverage |

```csv
id,tpm,metadata,assay,genome,dataset_description,processed
Aspc_r1,./tpm/Aspc_r1.csv,./metadata/Aspc_r1.json,RNAseq,hg38,homebrew,Galya
```

**All paths inside are relative to `file_mappings.csv` itself.** The folder can be moved as a whole without editing anything.

Do not mix tracks of different types in one dataset (bw only / tpm only / both) — each type gets its own config block. When merging your file_mappings with someone else's, use `combine_filemapping()` from `datasets/src/utils.py`: it merges by `id` and does not overwrite other people's rows.

### 2.3. `metadata/<sample>.json`

Required:

- **cell type** or **tissue type** — `cell_type` / `tissue`;
- **assay**;
- **`genome`** — must match the `genome` column in file_mappings.

`id` is not required. For `norm_bw: True` you additionally need `forward_total_coverage` and `reverse_total_coverage` (3.3).

Field names are not standardized — what matters is the content, because the track description used for embeddings is assembled from the metadata. The more specific the cell type and conditions, the better the model tells tracks apart: given the same input sequence, the description is the only thing that distinguishes them.

```json
{"id": "0a36d0933f0d32fdfd074a86a576af22", "genome": "hg38", "cell_type": "Type II myofibres",
 "assay": "scRNA", "tissue": "muscle",
 "description": "Count matrix for celltype psudobulks. Genes are Gene Symbols and values are in CPM"}
```

The schema can be entirely different — in `RNAseq_homebrew` there is no `id` field at all, and the cell type lives in `Characteristics [Cell type]`, yet it is a working dataset.


### 2.4. Genome and intervals

For the human hg38 and mouse mm10 genomes, we have all files prepared in this repo. See [intervals](intervals) for ready files and [README](datasets/README.md) in the datasets folder for instructions about how they were produced.

For other species, you need to prepare the following layout:

```
$EP/datasets/data/genomes/<genome>/
├── <genome>.fa                 # required
├── <genome>.chrom.sizes        # recommended
└── <genome>_genes.csv          # annotation: same columns as the intervals, plus split
```

```
$EP/intervals/<genome>.<split>.<strand>.csv
```

`<split>`: `train` | `valid` | `test`, `<strand>`: `forward` | `reverse`. **The separator is a tab.** Required columns: `gene_id`, `strand`, `chromosome`, `TSS`, `TES`; `gene_name` is desirable. For multi-species the layout is nested: `intervals/<ASSEMBLY>/<ASSEMBLY>.train.forward.tsv`.

Note that we have recommended genomes for many species [here](https://github.com/minjaf/ExpressionPredict/blob/main/data/available_genomes.tsv)

---

## 3. Qnorm

Different experiments arrive on different scales: different sequencing depth, different protocol, different lab. Without aligning them the model learns to tell protocols apart rather than biology. Qnorm brings all tracks to a common distribution.

Check the [Qnorm reference catalog](QNORM_REFERENCES.md) for your signal type and genome assembly before choosing a command.

- If a compatible reference is listed, use the apply-only command for its format.
- If no compatible reference is listed, use the build-and-apply command for your data type.
- If you are unsure which reference to use, contact the Expression Prediction team.

Run the commands from `$EP/datasets/src/`. The local reference catalog is `../data/qnorm_references/`.

### 3.1. TPM/CPM

| Saved reference | Fixed gene annotation, one assembly | No common gene annotation, multiple assemblies |
|---|---|---|
| No | `qnorm_tpm_data.py` (§3.1.1) | `qref_norm.py` (§3.1.3) |
| Yes | `qnorm_tpm_data.py --apply-reference` (§3.1.2) | `apply_ref.py` (§3.1.4) |

#### 3.1.1. Build and apply a single-assembly reference

**What do I need?**

- `--filemappings_paths` — the `file_mappings.csv` with raw TPM/CPM paths. Use the same `genome` for all samples.
- `--annotation` — the local `*_genes.csv` from [s3://genalm/expr/gene_annotations/](s3://genalm/expr/gene_annotations/). The script uses its coordinates to match genes to intervals. The default is `../data/genomes/<genome>/<genome>_genes.csv`.
- `--intervals_prefix` — the local prefix of six tab-delimited CSVs with a `split` column (`train/valid/test × forward/reverse`) from [s3://genalm/expr/final/intervals/](s3://genalm/expr/final/intervals/). Use `human.` for hg38, `mouse.` for mm10, or `mouse_mm39.` for GRCm39.
- `--reference-dir` — the local catalog where the reference is saved.
- `--tpm-col` — the column in `file_mappings.csv` with paths to expression tables. The example uses `tpm`.

**How do I use it?**

```bash
python qnorm_tpm_data.py \
  --filemappings_paths ../data/my_dataset/file_mappings.csv \
  --annotation ../data/genomes/hg38/hg38_genes.csv \
  --intervals_prefix ../../intervals/human. \
  --reference-dir ../data/qnorm_references \
  --tpm-col tpm
```

Pass all input mappings after a single `--filemappings_paths` flag. To rebuild just the reference from a previous run, repeat its build command with the original inputs and parameters and add `--reference-only`.

**What will I get?**

- `<sample>_qnorm.csv` beside each source sample and `file_mappings_qnorm.csv` beside each input mapping.
- Raw and normalized matrices `file_mappings_tpms.csv` and `file_mappings_tpms_qnorm.csv` beside the first input mapping.
- `qnorm_reference.npz` and `manifest.txt` in the next numbered folder under `rna/<genome>/`.

Upload the reference files to [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/) and add a row to the [Qnorm reference catalog](QNORM_REFERENCES.md).

#### 3.1.2. Apply a saved single-assembly reference

**What do I need?**

- `--apply-reference` — local path to `qnorm_reference.npz` saved in §3.1.1 or downloaded from [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/).
- `--filemappings_paths` — the `file_mappings.csv` for the new samples. Use the same assembly and expression units and supply a finite value for each versioned gene ID in the archive.
- `--tpm-col` — the column with paths to expression tables.

**How do I use it?**

```bash
python qnorm_tpm_data.py \
  --apply-reference /abs/path/qnorm_reference.npz \
  --filemappings_paths ../data/new_dataset/file_mappings.csv \
  --tpm-col tpm
```

**What will I get?**

- `<sample>_qnorm_ref.csv` with normalized values for the genes retained in the reference.
- `file_mappings_qnorm.csv` with paths to the normalized tables.

#### 3.1.3. Build and apply a reference without a common annotation

**What do I need?**

- First argument — a `file_mappings.csv` with paths to expression tables from sets without a common annotation.
- `--tpm-col` — the column with paths to expression tables.
- `--suffix` — the suffix for output files.

**How do I use it?**

```bash
python qref_norm.py ../data/multispecies/file_mappings.csv --tpm-col tpm --suffix _qref
```

**What will I get?**

- Normalized tables and `file_mappings_qref.csv` with their paths. Zero values are preserved.
- `file_mappings_qref_ref.npy` for new samples and a reference copy in `file_mappings_qref_ref.csv`.

Upload the reference files to [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/) and add a row to the [Qnorm reference catalog](QNORM_REFERENCES.md).

#### 3.1.4. Apply a saved reference without a common annotation

**What do I need?**

- First argument — local path to the saved `*_ref.npy` from `qref_norm.py`. The shared S3 catalog is [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/).
- Second argument — a `file_mappings.csv` pointing to one-row CSVs for the new samples.
- `--tpm-col` — the column with paths to expression tables.
- `--suffix` — the suffix for output files.

**How do I use it?**

```bash
python apply_ref.py /abs/path/file_mappings_qref_ref.npy \
  ../data/new_dataset/file_mappings.csv --tpm-col tpm --suffix _qref
```

**What will I get?**

- `<sample>_qref.csv` and `file_mappings_qref.csv`. The saved reference is applied to positive finite values.

### 3.2. bigWig

| Saved reference | Per chromosome, one assembly | Global, shared across assemblies |
|---|---|---|
| No | `qnorm_bw.py` (§3.2.1) | `qnorm_bw_global_reference.py` (§3.2.3) |
| Yes | `qnorm_bw_apply_chrom_references.py` (§3.2.2) | `qnorm_bw_apply_reference.py` (§3.2.4) |

#### 3.2.1. Build and apply per-chromosome references

**What do I need?**

- `--input` — a table with absolute paths to bigWigs from one assembly.
- `--bw-col` — the column with bigWig paths. For separate forward and reverse signals, choose the relevant strand column.
- `--out-table` — path to the output table.
- `--blacklist` — optional BED for your assembly with regions to exclude from the calculation and output tracks. On DNA, the project’s BED files are in `../data/black_list/`.
- `--chrom-jobs` — the number of chromosome workers.

**How do I use it?**

```bash
python qnorm_bw.py \
  --input /abs/path/bw_table.csv --bw-col bw \
  --out-table /abs/path/bw_table_qnorm.csv \
  --blacklist /abs/path/assembly_blacklist.bed --chrom-jobs 4
```

**What will I get?**

- Normalized bigWigs and the `--out-table` with a `qnorm_bw` column.
- A `qnorm_ref_<chrom>.tsv.gz` for each chromosome beside the `--input` table.

Upload the reference files to [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/) and add a row to the [Qnorm reference catalog](QNORM_REFERENCES.md).

#### 3.2.2. Apply saved per-chromosome curves

**What do I need?**

- `--input` — a table with paths to new bigWigs.
- `--bw-col` — the column with bigWig paths.
- `--ref-dir` — local folder with the saved curves. The shared S3 catalog is [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/). With `forward/` and `reverse/`, both references apply to every track. For a single strand, specify its subfolder and the corresponding bigWig column.
- `--out-table` — path to the output table.
- `--blacklist-bed` — the same BED if it was used to build the reference. On DNA, the project’s BED files are in `../data/black_list/`.
- `--workers` — the number of worker processes.

**How do I use it?**

```bash
python qnorm_bw_apply_chrom_references.py \
  --input /abs/path/new_dataset/file_mappings.csv --bw-col bw \
  --ref-dir /abs/path/per_chromosome_reference \
  --out-table /abs/path/new_dataset/bw_qnorm.csv \
  --blacklist-bed /abs/path/assembly_blacklist.bed --workers 4
```

**What will I get?**

- Normalized bigWigs and the `--out-table` with `qnorm_bw_<label>` columns.
- `<out-table stem>.references.json` with the applied references and settings.

#### 3.2.3. Build and apply a global reference

**What do I need?**

- `--input` — one table with absolute paths to bigWigs from every assembly that needs a shared scale.
- `--bw-col` — the column with bigWig paths.
- `--out-table` — path to the output table.
- `--ref-chrom-count` — the maximum number of usable chunks per track when building the reference.
- `--chrom-jobs` — the number of worker processes.

**How do I use it?**

```bash
python qnorm_bw_global_reference.py \
  --input /abs/path/all_tracks.csv --bw-col bw \
  --out-table /abs/path/all_tracks_qnorm.csv \
  --ref-chrom-count 5 --chrom-jobs 4
```

**What will I get?**

- Normalized bigWigs and the `--out-table` with a `qnorm_bw` column.
- `qnorm_ref_global.tsv.gz` beside the `--input` table.

Upload the reference files to [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/) and add a row to the [Qnorm reference catalog](QNORM_REFERENCES.md).

#### 3.2.4. Apply a saved global reference

**What do I need?**

- `--input` — a table with absolute paths to the new bigWigs.
- `--bw-col` — the column with bigWig paths.
- `--ref` — local path to the global `.tsv.gz` reference. The shared S3 catalog is [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/). Use the same file for each new assembly or batch.
- `--out-table` — path to the output table.
- `--chrom-jobs` — the number of worker processes.

**How do I use it?**

```bash
python qnorm_bw_apply_reference.py \
  --input /abs/path/new_tracks.csv --bw-col bw \
  --ref /abs/path/qnorm_ref_global.tsv.gz \
  --out-table /abs/path/new_tracks_qnorm.csv --chrom-jobs 4
```

**What will I get?**

- Normalized bigWigs and the `--out-table` with a `qnorm_bw` column.

### 3.3. Coverage scaling with `norm_bw`

**What do I need?**

- `bw` — the column with bigWig paths.
- `norm_bw: true` — enables coverage scaling. Sample metadata must contain `forward_total_coverage` or `reverse_total_coverage`.

**How do I use it?**

```yaml
train_dataset_my_dataset:
  bw: bw
  norm_bw: true
```

After changing `norm_bw`, rebuild the signal cache (§5). The option is unavailable for `MethylationDataset`.

**What will I get?**

- The dataset divides the signal by total coverage at read time. This works with raw and normalized bigWigs.

---

## 4. Config

Hydra/OmegaConf YAML in `$EP/configs/`. Use the current `final_*.yaml` files as a starting point; everything in `configs/legacy/` is an archive and should not be copied from.

### 4.1. Header

```yaml
TASK_NAME: expression/my_experiment       # determines where checkpoints go
HOME_PATH: ${oc.env:GENALM_HOME}
MODEL_PATH_ROOT: ${HOME_PATH}/runs/${TASK_NAME}
```

The run's output ends up in `$GENALM_HOME/runs/expression/my_experiment/<timestamp>/`. **Change `TASK_NAME` for every experiment** — otherwise runs will pile up in one folder.

### 4.2. Model

```yaml
model_kwargs:
  _target_: builtins.dict
  hf: True
  hf_model_name: "${HOME_PATH}/models/<backbone>"          # or a model name from the HF Hub
  hf_model_name_decoder: "${HOME_PATH}/models/<decoder>"
  desc_model_name: "Qwen/Qwen3-Embedding-0.6B"
```

Check that the backbone and the decoder are present in `$GENALM_HOME/models/` before launching — otherwise you will crash only after the caches have been warmed up.

#### Freezing the DNA encoder

`model_kwargs.freeze_dna_encoder: true` pins the whole DNA backbone (`self.bert`)
to `requires_grad=False` and keeps it in `.eval()` for the entire run — including
later calls to `model.train()`, so dropout and other stochastic layers in the
frozen part never turn back on. Everything else (decoder, description model,
cross-attention) still trains normally. Default is `false`; omit the key
entirely for the old behaviour.

```yaml
model_kwargs:
  _target_: builtins.dict
  hf: True
  hf_model_name: "${HOME_PATH}/models/<backbone>"
  hf_model_name_decoder: "${HOME_PATH}/models/<decoder>"
  desc_model_name: "Qwen/Qwen3-Embedding-0.6B"
  freeze_dna_encoder: true
```

Useful when the backbone is already well-trained and you only want to adapt the
decoder/description side to a new dataset mix, or when GPU memory is tight and
you can drop the DNA encoder's gradients and optimizer state.

### 4.3. Dataset blocks

#### How they are named

Each dataset is a separate top-level key, and the prefix decides everything:

- `train_dataset_<any suffix>` → goes into training;
- `valid_dataset_<any suffix>` → goes into validation.

The suffix after the prefix affects nothing, it is there for readability. There can be any number of blocks of each kind — all `train_dataset*` are combined into one training set, all `valid_dataset*` into the validation set.

#### What every block must have

| Field | Meaning |
|---|---|
| `_target_` | dataset class, see below |
| `targets_path` | the **normalized** file_mappings (`*_qnorm.csv` / `*_qref.csv`), not the original |
| `genome` | path to the `.fa` |
| `forward_intervals_path`, `reverse_intervals_path` | intervals for the relevant assembly; `train` in train blocks, `valid` in valid blocks |
| `gen_max_seq_len` | input length in tokens; must match `input_seq_len` |
| `num_before` | how many tokens to take to the left of the TSS |

#### How tabular and coverage blocks differ

This is the main difference between blocks — which field defines the target:

| | tabular (TPM/CPM) | coverage (bigWig) |
|---|---|---|
| target field | `tpm: <column name>` | `bw: bw` |
| where the data is read from | the `csv` / `tsv` / `CPM` / `tpm` column in file_mappings | the `forward_bw` and `reverse_bw` columns |
| typical `num_before` | `512` | `0` |
| transform | `transform_targets_tpm` | `transform_targets_bw` |

Tabular:

```yaml
valid_dataset_human:
  _target_: downstream_tasks.expression_prediction.expression_dataset_final.ExpressionDatasetFixedDesc
  forward_intervals_path: "${HOME_PATH}/.../intervals/human.valid.forward.csv"
  reverse_intervals_path: "${HOME_PATH}/.../intervals/human.valid.reverse.csv"
  targets_path: "${HOME_PATH}/.../datasets/data/file_mappings/<...>_qnorm.csv"
  genome: "${HOME_PATH}/.../datasets/data/genomes/hg38/hg38.fa"
  tpm: csv
  num_before: 512
  gen_max_seq_len: 1024
  transform_targets_tpm:
    _target_: downstream_tasks.expression_prediction.expression_dataset_final.logtransform
    pseudocount: 1
```

Coverage — the same required fields, but a different target and transform:

```yaml
train_dataset_atac_human:
  _target_: downstream_tasks.expression_prediction.expression_dataset_final.ExpressionDatasetFixedDesc
  forward_intervals_path: "${HOME_PATH}/.../intervals/human.train.cre_modernbert.100k.csv"
  reverse_intervals_path: "${HOME_PATH}/.../intervals/human.train.reverse.cre_modernbert.100k.csv"
  targets_path: "${HOME_PATH}/.../datasets/data/<DATASET>/file_mappings_qnorm.csv"
  genome: "${HOME_PATH}/.../datasets/data/genomes/hg38/hg38.fa"
  bw: bw
  num_before: 0
  gen_max_seq_len: 1024
  token_len_for_fetch: 15
  transform_targets_bw:
    _target_: downstream_tasks.expression_prediction.expression_dataset_final.multiplytransform
    coefficient: 1.5
```

#### Dataset class

| `_target_` | When |
|---|---|
| `ExpressionDataset`, `ExpressionDatasetFixedDesc` | the basic ones; **at least one such block must be present in both train and valid** — see 4.4 |
| `ExpressionDatasetMode2`, `ExpressionDatasetMode2FixedDesc` | the dataset has few tracks (4.4) |
| `MethylationDataset` | methylation; `norm_bw` is forbidden for it |

`*FixedDesc` are the variants with fixed descriptions. Only `ExpressionDataset` and `ExpressionDatasetFixedDesc` take part in the `n_keys` computation; Mode2 and methylation are ignored (4.4).

#### Remaining fields

| Field | Meaning |
|---|---|
| `token_len_for_fetch` | estimate of the average token length when pulling a sequence out of the genome |
| `transform_targets_*` | `logtransform(pseudocount)` or `multiplytransform(coefficient)`; `coefficient` is used to manually balance datasets against each other |
| `norm_bw` | divide the signal by the total coverage from the metadata; `False` by default |
| `hash_prefix` | where to put the caches; `<intervals folder>/dataset_hash` by default |
| `repeat_factor` | how many times to repeat the block in train — dataset upsampling; `1` by default |

Values shared by all blocks go into `shared_dataset_params` — they are merged into every block recursively and **only for keys that are missing**, so a value written directly in a block always wins.

### 4.4. `n_keys` — the size of one training example

One example is `n_keys` gene × track pairs. Which side of the pair is fixed and which is iterated over depends on the class:

| Class | One example | Total examples |
|---|---|---|
| `ExpressionDataset`, `ExpressionDatasetFixedDesc` | one gene, `n_keys` tracks — a single sequence repeated `n_keys` times | genes × (tracks ÷ `n_keys`, rounded up) |
| `ExpressionDatasetMode2`, `ExpressionDatasetMode2FixedDesc` | one track, `n_keys` genes — `n_keys` different sequences | tracks × (genes ÷ `n_keys`, rounded up) |

Rounded up, because the last chunk may be incomplete: 45 tracks with `n_keys = 4` give 12 chunks, the last one holding a single track with the rest filled by masked padding.

The value is shared across the whole run: batches from all datasets must have the same shape, no matter which axis each of them is chunked along.

#### Where the number comes from

It is usually absent from the config — the script works it out itself. It takes the blocks whose class is `ExpressionDataset` or `ExpressionDatasetFixedDesc`, reads their `targets_path`, counts the unique `id` values and picks the **minimum**:

```
A (ExpressionDataset):          60 tracks
B (ExpressionDatasetFixedDesc): 45 tracks
C (ExpressionDataset):           3 tracks  →  n_keys = 3
D (ExpressionDatasetMode2):      2 tracks  →  does not take part
```

In the log: `[n_keys] inferred from ExpressionDataset only: min([60, 45, 3]) = 3`.

The selection goes by class name; inheritance is not taken into account:

```python
return _target_class_name(cfg) in ("ExpressionDataset", "ExpressionDatasetFixedDesc")
```

The Mode2 variants and `MethylationDataset` are not included. It is computed twice and independently — over `train_dataset*` and over `valid_dataset*` — so a suitable block is needed in both. A config made entirely of Mode2 will not start training:

```
ValueError: Cannot infer n_keys: среди train_dataset* нет ExpressionDataset.
```

> **The versions diverge.** The two-class list exists on `front`; the copy on `dna` still has the old `== "ExpressionDataset"`, where `*FixedDesc` blocks do not pass the filter and configs such as `final_4096_full.yaml` fail with this error. `run_expression_finetuning_final_hf.py` on `front` also still has the old variant. If you hit the error, check that line in your own copy.

#### What follows from this

**A small dataset drags the whole run down with it.** In the example above, block C with its three tracks sets `n_keys = 3` for everyone. No data is lost: A and B will hand over their 60 and 45 tracks in chunks of 3, there will simply be more examples. But within one example the model sees fewer relationships between tracks.

What to do with such a dataset: merge it with another, drop it from train, or switch it to Mode2 — which neither takes part in the computation nor pads examples out when there are fewer tracks than `n_keys`.

**Setting it manually** is possible via `n_keys` in `shared_dataset_params`, with two caveats: the value is accepted only if it is **smaller** than the inferred one (otherwise `keeping inferred for TRAIN` goes to the log), and it does not save you from the error above — inference runs first. The resulting number is then applied to all blocks, Mode2 included.

**`--n_keys` in `precompute_datasets.py`** is a different thing: there the value is needed to construct the dataset during warm-up. It does not affect the cache contents and is not part of the hash (section 5).

### 4.5. `optimize_metric` — what you can optimize for

Metric names are assembled from the `dataset_description` **column of file_mappings**, not from the block name in the config — hence the space in the middle of the string:

```yaml
optimize_metric: "score_predictions_Expression_dataset_v1_GRCh38_csv dataset"
```

Available: `pearson_corr_cells_*`, `pearson_corr_genes_*`, `mean_residual_<k>_*` and `score_predictions_*`.

**Limitation:** `score_predictions_*` is computed only for the two descriptions hardcoded in `ALLOWED` in `run_expression_finetuning_final.py`: `Expression_dataset_v1_GRCh38_csv dataset` and `Expression_dataset_v1_mm10_CPM dataset`. For anything else the metric never appears, and `save_best` silently fails to save the best checkpoint. With your own valid dataset, use `pearson_corr_*` or add your description to `ALLOWED`.

### 4.6. Auto-generating a multi-species config

When there are dozens of assemblies, dataset blocks are not written by hand:

```bash
cd "$EP/datasets/src"

# split by assembly and signal type
python split_file_mappings.py ../data/<DATASET_NAME>/file_mappings_qref.csv --min-rows 13

# assemble the yaml
python generate_config.py ../data/<DATASET_NAME>/file_mappings_<dataset_description>_min_13 --no-with-valid
```

`split_file_mappings.py` requires the **exact** columns `dataset_description, genome, metadata, tpm, cpm, bw`; rows with neither `tpm` nor `bw` are skipped. It creates a folder `file_mappings_<dataset_description>_min_<N>/` with files `<ds>_<genome>_<bucket>.csv`, where bucket is `tpm` / `bw` / `tpm_bw`. The docstring says "strictly greater", but the skip condition in the code is `len < min_rows`, so a group of exactly `min_rows` rows is kept.

`generate_config.py` writes `configs/config_<folder name without the file_mappings_ prefix>.yaml`, sets `tpm`/`CPM`/`bw` on its own and assigns Mode2 to CSVs with fewer rows than `--min-rows` (8 by default). It generates interval paths from the template `intervals/{genome}.{split}.{strand}.csv` — those must already exist. The result is then edited by hand: model, lr, valid, `optimize_metric`.

---

## 5. Precompute — warming up the caches

Without it the first steps go into tokenization and signal reading, and very slowly.

```bash
cd "$EP/src"

GENALM_HOME="$GENALM_HOME" python precompute_datasets.py \
  --experiment_config "$EP/configs/<config_name>.yaml" \
  --workers 120 \
  --include_valid \
  --n_keys 14
```

| Argument | Default | Meaning |
|---|---|---|
| `--experiment_config` | required | path to the yaml |
| `--workers` | ~half the CPUs | parallel processes |
| `--include_valid` | off | also warm up `valid_*` |
| `--n_keys` | 13 | forced `n_keys` for all datasets |
| `--log_file`, `-v` | — | log to file / DEBUG level |

Caches are written next to the intervals, in `$EP/intervals/`:

| File | What | The hash depends on |
|---|---|---|
| `dataset_hash.<hash>.h5` | tokens | intervals, genome, `num_before`, `token_len_for_fetch` |
| `dataset_hash.signal.<hash>.h5` | signals | the same plus `targets_path`, `gen_max_seq_len`, `norm_bw`, the set of `id`s |
| `dataset_hash.tpm.<hash>.h5` | TPM tables | same as signals |

So changing `gen_max_seq_len` or `targets_path` requires recomputing the signals but **not** the tokens; changing `num_before`, the intervals or the genome requires recomputing everything. The caches run into many gigabytes and are not cleaned up automatically — keep an eye on disk space. The cache location can be overridden with the `hash_prefix` field in a dataset block.

---

## 6. Launching

### 6.1. The script

`finetune_expression.sh` lives in `$EP`; inside, it moves to the `GENA_LM` root and launches accelerate:

```bash
#!/usr/bin/env bash
set -e
cd ../..                      # from expression_prediction to the GENA_LM root

export CUDA_HOME="$HOME/.local/cuda/"
export PATH="$HOME/.local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/cuda/lib64/:$LD_LIBRARY_PATH"
export CUDA_VISIBLE_DEVICES=0,1

TBS=80          # total batch
BS=2            # batch per process
NP=2            # number of processes = number of GPUs
GAS=$(( TBS / (BS * NP) ))

config_name="<config_name>"

GENALM_HOME=$(realpath ..) accelerate launch \
  --main_process_port 29515 \
  --num_processes "$NP" \
  --module downstream_tasks.expression_prediction.run_expression_finetuning_final \
  --experiment_config "downstream_tasks/expression_prediction/configs/${config_name}.yaml" \
  --batch_size "$BS" \
  --gradient_accumulation_steps "$GAS"
```

Only `config_name`, `CUDA_VISIBLE_DEVICES`, `TBS`/`BS`/`NP` and the port are edited here. Everything else lives in the yaml.

Two requirements: `NP` must match the number of devices in `CUDA_VISIBLE_DEVICES`, and `TBS` must divide evenly by `BS * NP`, otherwise integer division will quietly change the effective batch. On a single card: `CUDA_VISIBLE_DEVICES=0`, `NP=1`.

### 6.2. Running it

```bash
cd "$EP" && nohup bash finetune_expression.sh > "logs_<config_name>.log" 2>&1 &
```
---

## 7. Checklist for a new dataset

1. Lay out the data: `datasets/data/<NAME>/{file_mappings.csv, metadata/, tpm|cpm|bw/}` (2.1).
2. Check `file_mappings.csv`: required columns, relative paths, `dataset_description` filled in (2.2).
3. Check the metadata: cell/tissue type, assay, genome (2.3).
4. Make sure the genome and the intervals for the assembly exist (2.4).
5. Run qnorm: tables — 3.1, bigWig — 3.2.
6. Add the dataset block to the config with a **normalized** `targets_path` (4.3).
7. Check that `optimize_metric` is actually computed for your `dataset_description` (4.5).
8. Estimate `n_keys`: will the new dataset lower the minimum for the others (4.4).
9. `precompute_datasets.py --include_valid` (5).
