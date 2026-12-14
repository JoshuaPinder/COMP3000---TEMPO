
from collections import Counter

import numpy as np

from backend.machine_learning.dataset_generator import (
    DatasetGenerator
)


def main():

    generator = DatasetGenerator(seed=42)

    performances = generator.generate_dataset(
        samples_per_class=1000
    )

    class_counts = Counter(
        performance.label
        for performance in performances
    )

    print("=" * 60)
    print("TEMPO - Synthetic ML Dataset")
    print("=" * 60)

    print(f"\nTotal performances: {len(performances)}")
    print(f"Number of classes: {len(class_counts)}")

    print("\n--- Class Distribution ---")

    for label, count in sorted(class_counts.items()):
        print(f"{label:<25} {count:>5}")

    tempos = [
        performance.tempo
        for performance in performances
    ]

    durations = [
        performance.duration
        for performance in performances
    ]

    print("\n--- Dataset Characteristics ---")

    print(
        f"Tempo range: "
        f"{min(tempos):.2f} - {max(tempos):.2f} BPM"
    )

    print(
        f"Duration range: "
        f"{min(durations):.2f} - "
        f"{max(durations):.2f} seconds"
    )

    print("\n--- Example Performances ---")

    for label in generator.CLASSES:

        example = next(
            performance
            for performance in performances
            if performance.label == label
        )

        offsets = example.ground_truth_offsets_ms

        print(f"\nClass: {example.label}")
        print(f"ID: {example.performance_id}")
        print(f"Tempo: {example.tempo:.2f} BPM")
        print(f"Reference events: {len(example.reference_onsets)}")
        print(f"Target events: {len(example.target_onsets)}")

        print(
            f"Mean offset: "
            f"{np.nanmean(offsets):.2f} ms"
        )

        print(
            f"Timing variation: "
            f"{np.nanstd(offsets):.2f} ms"
        )

    print("\nDataset generation complete.")


if __name__ == "__main__":
    main()
