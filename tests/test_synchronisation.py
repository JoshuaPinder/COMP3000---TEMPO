
import numpy as np
import pytest

from backend.synchronisation.timing_analyser import TimingAnalyser


@pytest.fixture
def reference_onsets():
    return np.arange(0.5, 15, 0.5)


@pytest.mark.parametrize(
    "offset_ms",
    [-100, -50, -25, -10, 0, 10, 25, 50, 100]
)
def test_fixed_timing_offsets(
    reference_onsets,
    offset_ms
):

    analyser = TimingAnalyser(tolerance_ms=150)

    target_onsets = (
        reference_onsets + offset_ms / 1000
    )

    result = analyser.analyse(
        reference_onsets,
        target_onsets
    )

    assert result["match_rate"] == 1.0

    assert result["mean_offset_ms"] == pytest.approx(
        offset_ms,
        abs=0.001
    )

    assert result["standard_deviation_ms"] == pytest.approx(
        0,
        abs=0.001
    )


def test_variable_timing(reference_onsets):

    analyser = TimingAnalyser(tolerance_ms=150)

    rng = np.random.default_rng(42)

    offsets = rng.normal(
        0,
        20,
        len(reference_onsets)
    )

    target_onsets = (
        reference_onsets + offsets / 1000
    )

    result = analyser.analyse(
        reference_onsets,
        target_onsets
    )

    np.testing.assert_allclose(
        result["timing_errors_ms"],
        offsets,
        atol=0.001
    )

    assert result["match_rate"] == 1.0


def test_missing_target_events(reference_onsets):

    analyser = TimingAnalyser(tolerance_ms=150)

    target_onsets = reference_onsets[1:]

    result = analyser.analyse(
        reference_onsets,
        target_onsets
    )

    assert result["unmatched_reference"] == 1

    assert result["matched_count"] == (
        len(reference_onsets) - 1
    )


def test_additional_target_events():

    analyser = TimingAnalyser(tolerance_ms=150)

    reference = [0.5, 1.0, 1.5]
    target = [0.5, 0.75, 1.0, 1.5]

    result = analyser.analyse(reference, target)

    assert result["matched_count"] == 3
    assert result["unmatched_target"] == 1


def test_no_duplicate_matching():

    analyser = TimingAnalyser(tolerance_ms=150)

    result = analyser.analyse(
        [0.5, 0.6],
        [0.55]
    )

    assert result["matched_count"] == 1


def test_empty_target(reference_onsets):

    analyser = TimingAnalyser()

    result = analyser.analyse(
        reference_onsets,
        []
    )

    assert result["matched_count"] == 0
    assert result["match_rate"] == 0
    assert result["mean_offset_ms"] is None


def test_empty_reference():

    analyser = TimingAnalyser()

    result = analyser.analyse([], [0.5, 1.0])

    assert result["matched_count"] == 0
    assert result["match_rate"] == 0


def test_outside_matching_tolerance():

    analyser = TimingAnalyser(tolerance_ms=150)

    result = analyser.analyse(
        [0.5, 1.0],
        [0.7, 1.2]
    )

    assert result["matched_count"] == 0


def test_invalid_timestamps():

    analyser = TimingAnalyser()

    with pytest.raises(ValueError):
        analyser.analyse(
            [np.nan],
            [0.5]
        )


@pytest.mark.parametrize("tolerance", [0, -10])
def test_invalid_tolerance(tolerance):

    with pytest.raises(ValueError):
        TimingAnalyser(tolerance_ms=tolerance)
