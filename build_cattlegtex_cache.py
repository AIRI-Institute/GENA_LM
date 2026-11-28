"""Build a phased CattleGTEx HDF5 cache with indexed contig workers."""

import argparse
import logging
import os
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
    parser.add_argument("--tokenizer-threads", type=int, help="Threads per tokenizer (default: 1 for parallel shards)")
    parser.add_argument("--shard-by", choices=("tissue", "chromosome", "tissue-chromosome"),
                        help="Publish independently reusable HDF5 shards")
    parser.add_argument("--shard-workers", type=int, default=1, help="Concurrent HDF5 writer processes")
    parser.add_argument("--scratch-dir", type=Path, help="Temporary storage for shared inputs to a sharded build")
    parser.add_argument("--merge-shards", nargs=2, type=Path, metavar=("SHARD_DIR", "OUTPUT_H5"),
                        help="Merge completed shards into one standalone HDF5 file")
    parser.add_argument("--all-tissues", action="store_true", help="Use every matched tissue")
    parser.add_argument("--pilot-genes", type=int, help="Build a separate cache for a random subset of genes")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in
           (args.vcf_workers, args.shard_workers, args.tokenizer_threads, args.pilot_genes)):
        parser.error("Worker, thread and pilot gene counts must be positive")
    if args.shard_by is None and (args.shard_workers > 1 or args.scratch_dir is not None):
        parser.error("--shard-workers and --scratch-dir require --shard-by")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.merge_shards:
        destination = CattleGTExDataset.merge_h5_shards(*args.merge_shards, loglevel=logging.INFO)
        with h5py.File(destination, "r") as cache:
            logging.info("Merged cache %s: %.3f GiB, %d tissues, %d gene–tissue groups",
                         destination, destination.stat().st_size / 2**30,
                         len(cache["tissue_ids"]), len(cache["groups"]))
        return
    threads = args.tokenizer_threads or (1 if args.shard_workers > 1 else args.vcf_workers)
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if threads > 1 else "false"
    if args.shard_workers > 1:
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[variable] = "1"
    root = args.root.expanduser().resolve()
    suffix = "all" if args.all_tissues else "muscle_liver"
    stem = f"cattle_{suffix}_enriched"
    targets = root / f"{stem}.targets.csv"
    cache_suffix = f".pilot-{args.pilot_genes}" if args.pilot_genes else ""
    h5_path = root / f"{stem}{cache_suffix}.h5"
    runtime = dict(task="ranking", samples_per_item=60, max_overlap_fraction=1 / 3)

    if args.shard_by is None and h5_path.is_file():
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
            logging.info("Using %d DNA tokenizer thread(s)", threads)
            started = monotonic()
            build = dict(
                gen_tokenizer=GEN_TOKENIZER,
                text_tokenizer=TEXT_TOKENIZER,
                targets_path=targets,
                genome=root / "ARS-UCD1.2.fa",
                forward_intervals_path=forward,
                reverse_intervals_path=reverse,
                vcf_workers=args.vcf_workers,
                loglevel=logging.INFO,
            )
            if args.shard_by:
                shard_dir = root / f"{stem}{cache_suffix}.{args.shard_by}_shards"
                shards = CattleGTExDataset.write_h5_shards(
                    shard_dir, shard_by=args.shard_by, shard_workers=args.shard_workers,
                    scratch_dir=args.scratch_dir, **build,
                )
                total = sum(path.stat().st_size for path in shards)
                logging.info("%d HDF5 shards ready in %s: %.4f GiB total, %.1f minutes elapsed",
                             len(shards), shard_dir, total / 2**30, (monotonic() - started) / 60)
                return
            dataset = CattleGTExDataset(h5_path=h5_path, **build, **runtime)
            logging.info("Built HDF5 in %.1f minutes after index and manifest setup", (monotonic() - started) / 60)

    print(dataset.stats, flush=True)
    dataset.close()
    with h5py.File(h5_path, "r") as cache:
        groups = cache["groups"][:]
    logging.info("%s: %.4f GiB, %d gene–tissue groups, %d eligible sample–gene rows",
                 h5_path, h5_path.stat().st_size / 2**30, len(groups), groups[:, 2].sum())


if __name__ == "__main__":
    main()
