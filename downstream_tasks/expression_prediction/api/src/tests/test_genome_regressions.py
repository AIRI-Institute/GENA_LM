"""Coordinate regressions on synthetic fragments and a temporary FASTA."""

import pytest

from gena_expression import AnnotatedSequence, Variant
from gena_expression.dna import Genome, GenomeContext


@pytest.fixture
def genome(tmp_path):
    pysam = pytest.importorskip("pysam")
    path = tmp_path / "test.fa"
    path.write_text(">chr1\nACCTGATCGTTAGATCGGACTTAC\n")
    pysam.faidx(str(path))
    reference = Genome(path)
    try:
        yield reference
    finally:
        reference.close()


def positions(sequence):
    return [getattr(sequence.coordinate_map.seq_to_source(i), "position", None) for i in range(len(sequence))]


@pytest.mark.parametrize("size", [7, 8])
@pytest.mark.parametrize("ref, alt", [("T", "A"), ("TA", "C"), ("T", "TAG")])
def test_reverse_context(genome, size, ref, alt):
    variant = Variant("chr1", 10, ref, alt)
    forward = GenomeContext(size).build(variant, genome=genome)
    reverse = GenomeContext(size, strand="-").build(variant, genome=genome)
    for allele, flipped in [(forward.ref, reverse.ref), (forward.alt, reverse.alt)]:
        assert allele.reverse_complement().sequence == flipped.sequence
        assert positions(allele)[::-1] == positions(flipped)
        assert flipped.feature("variant").start == len(allele) - allele.feature("variant").end
    start = size // 2
    assert positions(forward.alt)[:start] == positions(forward.ref)[:start]
    assert positions(forward.alt)[start + len(alt):] == positions(forward.ref)[start + len(ref):]
    tss = genome.sequence_around("chr1", 10, size, strand="-", center_feature_name="tss")
    assert positions(tss)[tss.feature("tss").start] == 10


def test_window_padding_and_reverse_map():
    seq = AnnotatedSequence("ACGT")
    assert positions(seq.window(0, 6)) == [None, None, None, 0, 1, 2]
    assert positions(seq.reverse_complement()) == [3, 2, 1, 0]


@pytest.mark.parametrize("start, end, expected", [
    (-2, 3, [None, None, 0, 1, 2]),
    (22, 26, [22, 23, None, None]),
    (-5, -2, [None] * 3),
    (26, 29, [None] * 3),
])
def test_padded_fasta_intervals(genome, start, end, expected):
    assert positions(genome.sequence("chr1", start, end)) == expected
    assert positions(genome.sequence("chr1", start, end, strand="-")) == expected[::-1]


def test_vcf_record(tmp_path):
    pysam = pytest.importorskip("pysam")
    path = tmp_path / "test.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=24>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t11\tv\tT\tA\t.\tPASS\t.\n"
    )
    with pysam.VariantFile(str(path)) as records:
        variant = Variant.from_vcf_record(next(records))
    assert (variant.chrom, variant.pos, variant.ref, variant.alt) == ("chr1", 10, "T", "A")
