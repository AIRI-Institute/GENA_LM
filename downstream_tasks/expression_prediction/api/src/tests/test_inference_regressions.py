"""Regression cases for centered inference, padding, and worker lifetime."""

import pickle
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from gena_expression import AnnotatedSequence, SequenceModel, SequencePair
from gena_expression.config import PredictionRetention, RetentionPolicy
from gena_expression.inference.workers import _CudaWorkerPool
from gena_expression.scoring.scorers import (
    ExpressionDeltaScorer,
    ExpressionScorer,
    LinearCombinationScorer,
    RegressionScorer,
    ScorerSet,
    TrackAllFeaturesScorer,
    TrackEffectPeakScorer,
    TrackFeatureBuilder,
    TrackFeatureScorer,
    TrackWindowScorer,
)
from test_multigpu import _SPEC, _cpu_replica, load_options


@pytest.fixture
def model(load_options):
    with SequenceModel.load(device="cpu", **load_options) as instance:
        yield instance


def pair(repeats=1):
    def allele(text):
        return AnnotatedSequence(text * repeats).add_feature("variant", 1, 2)

    return SequencePair(allele("ACGT"), allele("AGGT"))


@pytest.mark.parametrize("strand", ["+", "-"])
def test_model_order_and_offset_free_path(model, strand):
    text = "ACGTACT"
    tokens = model.tokenize_sequence(text, center=3, strand=strand)
    ids_only = model.tokenize_sequence(text, center=3, strand=strand, return_offsets=False)
    assert ids_only.tokens == []
    assert torch.equal(tokens.input_ids, ids_only.input_ids)
    assert torch.equal(tokens.attention_mask, ids_only.attention_mask)
    starts = [1, 2, 3, 4, 5, 6] if strand == "+" else [4, 3, 2, 1, 0]
    assert [row["start"] for row in tokens.tokens] == starts
    for i, row in enumerate(tokens.tokens, 1):
        base = text[row["start"]:row["end"]]
        expected = base if strand == "+" else model.centered_tokenizer.reverse_complement(base)
        assert row["token"] == expected
        assert row["token_id"] == tokens.input_ids[i]
        assert tokens.token_at_sequence_position(row["start"]) == i


@pytest.mark.parametrize("grouping", ["no_grouping", "condition", "sequence", "auto"])
def test_threaded_fast_path(model, grouping):
    sequences = ["ACGT", "ACGTAGT", "ACGT", "ACTA"]
    opts = dict(condition="A", center=2, grouping=grouping, show_progress=False)
    expected = model.predict_multiple_sequences(sequences, preprocessing_workers=0, **opts)
    observed = model.predict_multiple_sequences(
        sequences, preprocessing_workers=3, preprocessing_backend="thread", return_tokens=False, **opts,
    )
    for before, after in zip(expected, observed, strict=True):
        assert after.tokens is None
        assert torch.equal(before.logits, after.logits)


@pytest.mark.parametrize("execution", ["separate", "joint"])
def test_scorers_ignore_neighbor_padding(model, execution):
    opts = dict(condition="A", center=2, show_progress=False, pair_execution=execution)
    alone = model.predict_multiple_pairs([pair()], **opts)[0]
    padded = model.predict_multiple_pairs([pair(), pair(3)], **opts)[0]
    for a, b in [(alone.ref, padded.ref), (alone.alt, padded.alt)]:
        assert b.logits.shape[1] == b.tokens.input_ids.numel()
        assert torch.equal(a.logits, b.logits)
        assert a.track().values == b.track().values
        assert ExpressionScorer().score_prediction(a).score == ExpressionScorer().score_prediction(b).score
    regression = SimpleNamespace(predict=lambda X: X.sum(axis=1))
    for scorer in (
        ExpressionDeltaScorer(),
        TrackWindowScorer(width_bp=3),
        TrackEffectPeakScorer(search_width_bp=3, window_bp=1),
        TrackFeatureScorer("variant"),
        TrackAllFeaturesScorer(),
        RegressionScorer(regression, TrackFeatureBuilder(width_bp=4, bin_size=2)),
        LinearCombinationScorer({"track": (TrackWindowScorer(width_bp=3), 1.0)}),
    ):
        assert scorer.score(alone).score == pytest.approx(scorer.score(padded).score, nan_ok=True)


def test_discarded_logits_release_batch_storage(model):
    policy = RetentionPolicy(prediction=PredictionRetention(logits=False))
    result = model.predict_multiple_sequences(
        ["ACGT", "ACGT" * 3], condition="C", center=2, retention=policy, show_progress=False,
    )[0]
    scalar = result.outputs["expression"]
    assert result.logits is None
    assert scalar.untyped_storage().nbytes() == scalar.numel() * scalar.element_size()


def test_input_error_drains_inflight_batches():
    def jobs():
        yield 0, {"values": torch.tensor([2])}
        raise ValueError("invalid row")

    pool = _CudaWorkerPool(("first", "second"), _SPEC, initialize=_cpu_replica, timeout=30)
    try:
        with pytest.raises(ValueError, match="invalid row"):
            list(pool.run(jobs()))
        [(index, _, result)] = list(pool.run([(0, {"values": torch.tensor([7])})]))
        assert index == 0 and result.item() == 14
    finally:
        pool.close()


def test_duplicate_scores_and_aliases(model):
    prediction = model.predict_pair(pair(), condition="A", center="middle")
    scorer = ExpressionDeltaScorer()
    with pytest.raises(ValueError, match="Duplicate"):
        ScorerSet([scorer, scorer]).score(prediction)
    report = ScorerSet({"one": scorer, "two": scorer}).score(prediction)
    assert report.to_frame()["name"].to_list() == ["one", "two"]


def test_cache_cleanup_at_session_end(model, monkeypatch):
    calls = []
    monkeypatch.setattr(model, "clear_cuda_cache", lambda: calls.append("clean"))
    model.predict_sequence("ACGT", condition="A", center=2)
    model.predict_sequence("ACTT", condition="A", center=2)
    assert calls == []
    # Exercise the CUDA close branch without requiring a GPU on CI.
    monkeypatch.setattr(model, "device", "cuda:0")
    model.close()
    model.close()
    assert calls == ["clean"]


def test_lazy_metadata_survives_close_and_roundtrip(load_options):
    with SequenceModel.load(device="cpu", **load_options) as model:
        result = model.predict_sequence(pair().ref, condition="A", center=2, strand="-")
    expected = pickle.loads(pickle.dumps(result.tokens))
    rows = result.tokens.tokens
    assert isinstance(rows, list) and rows is result.tokens.tokens
    assert expected.tokens == rows == asdict(result.tokens)["tokens"] == replace(result.tokens).tokens
    assert rows[-2]["feature_names"] == ["variant"]
    assert result.track().tokens == rows


def test_formatter_snapshot(model):
    calls = []

    def formatter(metadata):
        calls.append(metadata)
        return "ACGT"[len(calls) - 1]

    model.description_formatter = formatter
    prediction = model.predict_sequence("ACGT", condition={"text": "x"}, center=2, grouping="condition")
    assert len(calls) == 1
    assert prediction.provenance["group_key"] == prediction.description_tokens["description"] == "A"


def test_invalid_centers_and_strands(model):
    for center, strand in [(-1, "+"), (9, "-"), (2, "minus")]:
        with pytest.raises(ValueError):
            model.tokenize_sequence("ACGT", center=center, strand=strand)
    annotated = pair()
    with pytest.raises(KeyError):
        model.predict_pair(SequencePair(annotated.ref.add_feature("tss", 1, 2), annotated.alt), condition="C")


def test_native_checkpoint_suffix(load_options):
    from safetensors.torch import save_file

    path = load_options["checkpoint"].with_suffix(".safetensors")
    save_file({"weight": torch.ones(1)}, str(path))
    with SequenceModel.load(device="cpu", **{**load_options, "checkpoint": path}) as model:
        assert model.model.weight.item() == 1


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_input_error_preserves_real_replicas(load_options):
    with SequenceModel.load(device="cuda:0,1", **load_options) as model:
        good = pair().ref.add_feature("tss", 1, 2)
        opts = dict(condition="A", show_progress=False, max_records_per_forward=1)
        first = model.predict_multiple_sequences([good], **opts)[0]
        with pytest.raises(KeyError):
            model.predict_multiple_sequences([good, AnnotatedSequence("ACGT")], **opts)
        second = model.predict_multiple_sequences([good], **opts)[0]
        assert torch.equal(first.logits, second.logits)
        assert second.provenance["preprocessing_backend"] == "thread"
        assert second.provenance["preprocessing_workers"] > 0


def test_track_index_descending_with_gap():
    from gena_expression.tracks import _TrackIntervalIndex

    rows = [{"start": i, "end": i + 1, "value": i if i != 3 else float("nan")} for i in reversed(range(8))]
    index = _TrackIntervalIndex(rows)
    assert index.integral(4, 8) == (22.0, 4)
    assert index.integral(0, 3) == (3.0, 3)
    area, coverage = index.integral(2, 5)
    assert area != area and coverage == 3


def test_save_only_closes_owned_figures(model, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    figure = plt.figure()
    try:
        prediction = model.predict_pair(pair(), condition="A", center=2)
        result = TrackWindowScorer(center=2, width_bp=2).score(prediction)
        before = set(plt.get_fignums())
        paths = result.save_plots(tmp_path)
        assert all(path.stat().st_size > 0 for path in paths)
        assert set(plt.get_fignums()) == before
    finally:
        plt.close(figure)


def test_partial_ism_resume():
    from gena_expression.ism import ISM

    pl = pytest.importorskip("polars")
    run = ISM(AnnotatedSequence("ACGT"), region=(0, 2), center=2, condition="C")
    run.variants = run.variants.with_columns(pl.lit(1.0).alias("old"))

    class Reader:
        def score_sequence_pairs(self, pairs, **kwargs):
            fields = {"old": SimpleNamespace(score=2.0), "new": SimpleNamespace(score=3.0)}
            return [SimpleNamespace(results=fields) for _ in pairs]

    scorers = ScorerSet({"old": ExpressionDeltaScorer(), "new": ExpressionDeltaScorer()})
    run.score(Reader(), scorers, show_progress=False, overwrite=False)
    assert run.variants["old"].to_list() == [1.0] * 6
    assert run.variants["new"].to_list() == [3.0] * 6
