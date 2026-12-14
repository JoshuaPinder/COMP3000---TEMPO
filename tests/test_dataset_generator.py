
from collections import Counter

import numpy as np
import pytest

from backend.machine_learning.dataset_generator import (
    DatasetGenerator
)


def test_dataset_size():

    generator = DatasetGenerator(seed=42)

    dataset = generator.generate_dataset(
        samples_per_class=10
    )

    assert len(dataset) == 70


def test_balanced_class_distribution():

    generator = DatasetGenerator(seed=42)

    dataset = generator.generate_dataset(
        samples_per_class=10
    )

    counts = Counter(
        performance.label
        for performance in dataset
    )

    assert len(counts) == 7

    assert all(
        count == 10
        for count in counts.values()
    )


def test_unique_performance_ids():

    generator = DatasetGenerator(seed=42)

    dataset = generator.generate_dataset(
        samples_per_class=10
    )

    ids = [
        performance.performance_id
        for performance in dataset
    ]

    assert len(ids) == len(set(ids))


def test_reproducibility():

    first = DatasetGenerator(seed=42)
    second = DatasetGenerator(seed=42)

    dataset_one = first.generate_dataset(5)
    dataset_two = second.generate_dataset(5)

    for a, b in zip(dataset_one, dataset_two):

        assert a.performance_id == b.performance_id
        assert a.label == b.label

        np.testing.assert_array_equal(
            a.reference_onsets,
            b.reference_onsets
        )

        np.testing.assert_array_equal(
            a.target_onsets,
            b.target_onsets
        )


def test_missing_events():

    generator = DatasetGenerator(seed=42)

    performance = generator.generate_performance(
        label="missing_events",
        performance_id="test_missing"
    )

    assert len(performance.target_onsets) < len(
        performance.reference_onsets
    )

    missing_count = (
        len(performance.reference_onsets)
        - len(performance.target_onsets)
    )

    assert np.isnan(
        performance.ground_truth_offsets_ms
    ).sum() == missing_count


@pytest.mark.parametrize(
    "label, direction",
    [
        ("consistently_early", -1),
        ("consistently_late", 1)
    ]
)
def test_offset_direction(label, direction):

    generator = DatasetGenerator(seed=42)

    performance = generator.generate_performance(
        label=label,
        performance_id="test_offset"
    )

    mean_offset = np.nanmean(
        performance.ground_truth_offsets_ms
    )

    assert mean_offset * direction > 0


def test_invalid_label():

    generator = DatasetGenerator()

    with pytest.raises(ValueError):

        generator.generate_performance(
            label="invalid",
            performance_id="test_invalid"
        )


@pytest.mark.parametrize("tempo", [60, 200])
def test_invalid_tempo(tempo):

    generator = DatasetGenerator()

    with pytest.raises(ValueError):

        generator.generate_performance(
            label="aligned",
            performance_id="test_tempo",
            tempo=tempo
        )


def test_invalid_duration():

    generator = DatasetGenerator()

    with pytest.raises(ValueError):

        generator.generate_performance(
            label="aligned",
            performance_id="test_duration",
            duration=2
        )


def test_invalid_sample_count():

    generator = DatasetGenerator()

    with pytest.raises(ValueError):

        generator.generate_dataset(
            samples_per_class=0
        )


@pytest.mark.parametrize(
    "label",
    DatasetGenerator.CLASSES
)
def test_onsets_within_recording(label):

    generator = DatasetGenerator(seed=42)

    performance = generator.generate_performance(
        label=label,
        performance_id="test_bounds"
    )

    assert np.all(performance.target_onsets >= 0)

    assert np.all(
        performance.target_onsets
        < performance.duration
    )
