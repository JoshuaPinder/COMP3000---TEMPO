
from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticPerformance:
    """
    Represents a synthetic two-instrument performance
    with known ground-truth timing behaviour.
    """

    performance_id: str
    label: str
    tempo: float
    duration: float
    reference_onsets: np.ndarray
    target_onsets: np.ndarray
    ground_truth_offsets_ms: np.ndarray


class DatasetGenerator:
    """
    Generates reproducible synthetic performances
    for supervised machine learning.
    """

    CLASSES = (
        "aligned",
        "consistently_early",
        "consistently_late",
        "random_variation",
        "gradual_drift",
        "isolated_errors",
        "missing_events"
    )

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def generate_performance(
        self,
        label,
        performance_id,
        tempo=120,
        duration=15
    ):

        if label not in self.CLASSES:
            raise ValueError(
                f"Unknown performance label: {label}"
            )

        if not 80 <= tempo <= 160:
            raise ValueError(
                "Tempo must be between 80 and 160 BPM."
            )

        if duration < 5:
            raise ValueError(
                "Duration must be at least 5 seconds."
            )

        beat_interval = 60 / tempo

        reference_onsets = np.arange(
            beat_interval,
            duration - 0.2,
            beat_interval
        )

        event_count = len(reference_onsets)

        # Small natural timing variations.
        offsets = self.rng.normal(
            loc=0,
            scale=2,
            size=event_count
        )

        keep_mask = np.ones(
            event_count,
            dtype=bool
        )

        if label == "aligned":
            offsets = self.rng.normal(
                0, 3, event_count
            )

        elif label == "consistently_early":
            mean_offset = self.rng.uniform(-60, -15)
            offsets += mean_offset

        elif label == "consistently_late":
            mean_offset = self.rng.uniform(15, 60)
            offsets += mean_offset

        elif label == "random_variation":
            jitter = self.rng.uniform(15, 35)

            offsets = self.rng.normal(
                0, jitter, event_count
            )

        elif label == "gradual_drift":
            final_offset = self.rng.uniform(40, 120)
            direction = self.rng.choice([-1, 1])

            drift = np.linspace(
                0,
                final_offset * direction,
                event_count
            )

            offsets += drift

        elif label == "isolated_errors":
            error_count = max(
                1,
                int(event_count * 0.1)
            )

            error_indices = self.rng.choice(
                event_count,
                size=error_count,
                replace=False
            )

            offsets[error_indices] += (
                self.rng.uniform(
                    50, 100, error_count
                )
                * self.rng.choice(
                    [-1, 1],
                    size=error_count
                )
            )

        elif label == "missing_events":
            missing_rate = self.rng.uniform(0.1, 0.3)

            missing_count = max(
                1,
                int(event_count * missing_rate)
            )

            missing_indices = self.rng.choice(
                event_count,
                size=missing_count,
                replace=False
            )

            keep_mask[missing_indices] = False

        # Bound extreme offsets within the recording.
        offsets = np.clip(offsets, -140, 140)

        target_onsets = (
            reference_onsets + offsets / 1000
        )

        target_onsets = target_onsets[keep_mask]

        ground_truth_offsets = offsets.copy()

        # NaN indicates an absent target event.
        ground_truth_offsets[~keep_mask] = np.nan

        return SyntheticPerformance(
            performance_id=performance_id,
            label=label,
            tempo=tempo,
            duration=duration,
            reference_onsets=reference_onsets,
            target_onsets=target_onsets,
            ground_truth_offsets_ms=ground_truth_offsets
        )

    def generate_dataset(self, samples_per_class=100):

        if samples_per_class <= 0:
            raise ValueError(
                "Samples per class must be positive."
            )

        performances = []

        for label in self.CLASSES:

            for index in range(samples_per_class):

                tempo = self.rng.uniform(80, 160)
                duration = self.rng.uniform(10, 30)

                performance = self.generate_performance(
                    label=label,
                    performance_id=f"{label}_{index:04d}",
                    tempo=tempo,
                    duration=duration
                )

                performances.append(performance)

        self.rng.shuffle(performances)

        return performances
