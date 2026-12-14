
import numpy as np
import pytest

from backend.machine_learning.feature_extractor import (
    FeatureExtractor
)


@pytest.fixture
def reference_onsets():
    return np.arange(0.5, 15, 0.5)


def test_feature_count(reference_onsets):

    extractor = FeatureExtractor()

    features = extractor.extract(
        reference_onsets,
        reference_onsets
    )

    assert len(features) == 15


def test_perfect_alignment(reference_onsets):

    extractor = FeatureExtractor()

    features = extractor.extract(
        reference_onsets,
        reference_onsets
    )

    assert features["mean_offset_ms"] == pytest.approx(0)
    assert features["standard_deviation_ms"] == pytest.approx(0)
    assert features["match_rate"] == 1.0


@pytest.mark.parametrize("offset_ms", [-25, 25])
def test_constant_offset(reference_onsets, offset_ms):

    extractor = FeatureExtractor()

    target_onsets = (
        reference_onsets + offset_ms / 1000
    )

    features = extractor.extract(
        reference_onsets,
        target_onsets
    )

    assert features["mean_offset_ms"] == pytest.approx(
        offset_ms
    )

    assert features["standard_deviation_ms"] == pytest.approx(
        0, abs=0.001
    )


def test_timing_drift(reference_onsets):

    extractor = FeatureExtractor()

    elapsed_time = (
        reference_onsets - reference_onsets[0]
    )

    offsets_ms = elapsed_time * 5

    target_onsets = (
        reference_onsets + offsets_ms / 1000
    )

    features = extractor.extract(
        reference_onsets,
        target_onsets
    )

    assert features["drift_ms_per_second"] == pytest.approx(
        5, abs=0.001
    )

    assert features["drift_r2"] == pytest.approx(
        1.0
    )


def test_missing_events(reference_onsets):

    extractor = FeatureExtractor()

    target_onsets = reference_onsets[1:]

    features = extractor.extract(
        reference_onsets,
        target_onsets
    )

    assert features["match_rate"] < 1.0

    assert features["unmatched_reference_ratio"] == pytest.approx(
        1 / len(reference_onsets)
    )


def test_finite_features(reference_onsets):

    extractor = FeatureExtractor()

    features = extractor.extract(
        reference_onsets,
        reference_onsets
    )

    assert np.isfinite(
        list(features.values())
    ).all()


def test_no_matching_events():

    extractor = FeatureExtractor()

    with pytest.raises(ValueError):

        extractor.extract(
            [0.5, 1.0],
            []
        )
