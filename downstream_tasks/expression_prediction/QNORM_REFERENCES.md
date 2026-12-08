# Quantile normalization references

The quantile normalization references are stored at [s3://genalm/expr/datasets/qnorm_references/](s3://genalm/expr/datasets/qnorm_references/).

| Reference folder | Signal type | Assembly | Datasets used to build the reference | Additional datasets normalized with this reference | Reference format and coverage | Reference date | BigWig target scaling coefficient |
|---|---|---|---|---|---|---|---:|
| `atac/hg19/1` | ATAC-seq | hg19 | `ATACseq_human_fetal_CATlas_biophysinf` | — | 24 per-chromosome curves | 2026-04-09 | 650 |
| `atac/hg38/1` | ATAC-seq | hg38 | `ATACseq_Egor_cell_lines_human`, `ATACseq_Egor_cell_lines_part_2_human` | `ATACseq_human_encode_cell_lines_biophysinf` | 25 per-chromosome curves per strand | 2026-09-24 | 1 |
| `atac/hg38/2` | ATAC-seq | hg38 | `ATACseq_Egor_Human`, `Lai_et_al_ATAC_minja` | — | 17 of the 25 original per-chromosome curves are preserved | 2025-11-08 | 1.5 |
| `atac/hg38/3` | ATAC-seq | hg38 | `ATACseq_human_encode_biophysinf`, `ATACseq_human_brain_CATlas_biophysinf`, `ATACseq_human_neocortex_CATlas_biophysinf` | — | 25 per-chromosome curves | 2026-03-21 | 1 |
| `atac/mm9/1` | ATAC-seq | mm9 | `ATACseq_mouse_tissue_CATlas_biophysinf` | — | 22 per-chromosome curves | 2026-04-09 | 1 |
| `atac/mm10/1` | ATAC-seq | mm10 | `ATACseq_mouse_encode_biophysinf`, `ATACseq_mouse_wmb_CATlas_biophysinf`, `ATACseq_mouse_neocortex_CATlas_biophysinf` | — | 22 per-chromosome curves | 2026-03-22 | 20 |
| `atac/mm39/1` | ATAC-seq | mm39 | `ATACseq_Egor_cell_lines_mouse`, `ATACseq_Egor_cell_lines_part_2_mouse` | — | 22 per-chromosome curves per strand | 2026-09-24 | 1 |
| `atac/mm39/2` | ATAC-seq | mm39 | `ATACseq_Egor` | — | 61 curves for chromosomes and additional contigs | 2025-10-30 | 1 |
| `atac/multispecies/1` | ATAC-seq | Multiple assemblies | `ATACseq_Egor_Multispecies` collection. The exact tracks used to build the reference are unknown. | — | One global curve applied in chunks to both strands | 2026-03-30 | 0.5 |
| `dnase/hg38/1` | DNase-seq | hg38 | `DNaseseq_human_chrombpnet_biophysinf`, `DNaseseq_human_encode_biophysinf`, `DNaseseq_human_encode_cell_lines_biophysinf` | — | 24 per-chromosome curves shared by 299 tracks | 2026-10-11 | 17 |
| `dnase/hg38/2` | DNase-seq | hg38 | `DNaseseq_human_encode_biophysinf` | — | 24 per-chromosome curves from the earlier single-dataset run | 2026-04-19 | 17 |
| `rna/hg38/1` | TPM | hg38 | `CellxGene_human` | — | One reference in CSV and NPY formats | 2026-01-09 | N/A |
| `rna/hg38/2` | TPM | hg38 | Borzoi human and full GRCh38 TPM, including `Expression_dataset_v1` | `recount3_gtex_median` (55 samples), `RNAseq_homebrew` (16 samples) | `qnorm_reference.npz` reconstructed from 855 unique samples | 2026-05-21 | N/A |
| `rna/mm10/1` | TPM | mm10 | `CellxGene_mouse` | — | One reference in CSV and NPY formats | 2026-01-09 | N/A |
| `rna/mm10/2` | TPM | mm10 | Borzoi mouse and full mm10 TPM | — | `qnorm_reference.npz` reconstructed from 251 samples | 2026-08-06 | N/A |
| `rna/GRCm39/1` | CPM | GRCm39 (mm39) | `snRNA_MAT_artem`, `snRNA_Plant_artem` | — | `qnorm_reference.npz` reconstructed from 19 samples | 2026-06-01 | N/A |
| `rna/multispecies/1` | TPM | Multiple assemblies | `multi_species_rna_geo_artem` | — | One reference shared across assemblies, in CSV and NPY formats | 2026-01-09 | N/A |

The scaling coefficient is `transform_targets_bw.coefficient` in the training config. It multiplies the normalized bigWig targets before loss calculation.

When a run date is unavailable, the reference date is taken from the saved reference file or the original normalized matrix used for reconstruction.

See the [Qnorm guide](README.md#3-qnorm) for the commands to apply or build a reference.
