"""Build a phased CattleGTEx HDF5 cache with indexed contig workers."""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import h5py
import pandas as pd
import pysam

from downstream_tasks.expression_prediction.cattle_gtex_dataset import CattleGTExDataset


DEFAULT_ROOT = Path("/workspace-SR003.nfs2/estsoi/gtex/data")
GEN_TOKENIZER = "AIRI-Institute/gena-lm-bert-base-t2t"
TEXT_TOKENIZER = "Qwen/Qwen3-Embedding-0.6B"


def pilot_intervals(forward, reverse, directory, count):
    """Write a fixed random sample of genes while retaining the strand split."""
    tables = [pd.read_csv(path, sep="\t", dtype={"chromosome": str}) for path in (forward, reverse)]
    genes = pd.concat(tables, keys=range(len(tables)), names=["strand"])
    sampled = genes.sample(n=min(count, len(genes)), random_state=42)
    paths = []
    for strand, original in enumerate((forward, reverse)):
        path = directory / original.name
        sampled.loc[sampled.index.get_level_values("strand") == strand].to_csv(path, sep="\t", index=False)
        paths.append(path)
    return paths


def main():
    """Build or reopen the requested cache on the server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--vcf-workers", type=int, default=4)
    parser.add_argument("--all-tissues", action="store_true", help="Use every matched tissue")
    parser.add_argument("--pilot-genes", type=int, help="Build a separate cache for a random subset of genes")
    args = parser.parse_args()
    if args.vcf_workers < 1 or (args.pilot_genes is not None and args.pilot_genes < 1):
        parser.error("Worker and pilot gene counts must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = args.root.expanduser().resolve()
    suffix = "all" if args.all_tissues else "muscle_liver"
    stem = f"cattle_{suffix}_enriched"
    targets = root / f"{stem}.targets.csv"
    cache_suffix = f".pilot-{args.pilot_genes}" if args.pilot_genes else ""
    h5_path = root / f"{stem}{cache_suffix}.h5"
    runtime = dict(task="ranking", samples_per_item=60, max_overlap_fraction=1 / 3)

    if h5_path.is_file():
        logging.info("Opening existing cache %s", h5_path)
        dataset = CattleGTExDataset.from_h5(h5_path, **runtime)
    else:
        vcf = root / "INFO_0.75_final.vcf.gz"
        indexes = (vcf.with_name(vcf.name + ext) for ext in (".tbi", ".csi"))
        if args.vcf_workers > 1 and not any(index.is_file() for index in indexes):
            logging.info("Building the Tabix index for %s", vcf)
            started = monotonic()
            pysam.tabix_index(str(vcf), preset="vcf")
            logging.info("Indexed VCF in %.1f minutes", (monotonic() - started) / 60)
        if not targets.is_file():
            metadata = CattleGTExDataset.write_sample_metadata_tsv(root / "CattleGTEx_phase1_RNA_sample.xlsx")
            CattleGTExDataset.write_cattle_targets(
                targets,
                vcf=vcf,
                tpm=root / "Gene_TPM_Matrix.txt.gz",
                sample_metadata=metadata,
                tissues=None if args.all_tissues else ["Muscle", "Liver"],
            )

        forward = root / "genes.forward.tsv"
        reverse = root / "genes.reverse.tsv"
        with TemporaryDirectory(prefix="cattle-intervals-") as temporary:
            if args.pilot_genes:
                forward, reverse = pilot_intervals(forward, reverse, Path(temporary), args.pilot_genes)
            started = monotonic()
            dataset = CattleGTExDataset(
                gen_tokenizer=GEN_TOKENIZER,
                text_tokenizer=TEXT_TOKENIZER,
                targets_path=targets,
                genome=root / "ARS-UCD1.2.fa",
                forward_intervals_path=forward,
                reverse_intervals_path=reverse,
                h5_path=h5_path,
                vcf_workers=args.vcf_workers,
                loglevel=logging.INFO,
                **runtime,
            )
            logging.info("Built HDF5 in %.1f minutes after index and manifest setup", (monotonic() - started) / 60)

    print(dataset.stats, flush=True)
    dataset.close()
    with h5py.File(h5_path, "r") as cache:
        groups = cache["groups"][:]
    logging.info("%s: %.4f GiB, %d gene–tissue groups, %d eligible sample–gene rows",
                 h5_path, h5_path.stat().st_size / 2**30, len(groups), groups[:, 2].sum())


if __name__ == "__main__":
    main()
