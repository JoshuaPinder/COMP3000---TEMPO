
from pathlib import Path

import numpy as np
import pandas as pd

from backend.machine_learning.dataset_generator import (
    DatasetGenerator
)

from backend.machine_learning.feature_extractor import (
    FeatureExtractor
)


OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "tempo_ml_dataset.csv"

SAMPLES_PER_CLASS = 1000
RANDOM_SEED = 42


def main():

    generator = DatasetGenerator(
        seed=RANDOM_SEED
    )

    extractor = FeatureExtractor(
        tolerance_ms=150
    )

    print("=" * 60)
    print("TEMPO - Machine Learning Dataset Builder")
    print("=" * 60)

    print("\nGenerating synthetic performances...")

    performances = generator.generate_dataset(
        samples_per_class=SAMPLES_PER_CLASS
    )

    print(
        f"Generated {len(performances)} performances."
    )

    print("\nExtracting synchronisation features...")

    rows = []

    for index, performance in enumerate(
        performances, start=1
    ):

        features = extractor.extract(
            performance.reference_onsets,
            performance.target_onsets
        )

        row = {
            "performance_id": performance.performance_id,
            "label": performance.label,
            **features
        }

        rows.append(row)

        if index % 500 == 0:

            print(
                f"Processed {index}/{len(performances)}"
            )

    dataset = pd.DataFrame(rows)

    print("\nValidating dataset...")

    if dataset.isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    if dataset["performance_id"].duplicated().any():
        raise ValueError(
            "Duplicate performance IDs detected."
        )

    feature_columns = dataset.drop(
        columns=["performance_id", "label"]
    )

    if not np.isfinite(
        feature_columns.to_numpy()
    ).all():
        raise ValueError(
            "Dataset contains non-finite feature values."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n--- Dataset Summary ---")

    print(f"Total samples: {len(dataset)}")

    print(
        f"Number of features: "
        f"{len(feature_columns.columns)}"
    )

    print(
        f"Number of classes: "
        f"{dataset['label'].nunique()}"
    )

    print(
        f"Missing values: "
        f"{dataset.isnull().sum().sum()}"
    )

    print("\n--- Class Distribution ---")

    print(
        dataset["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\n--- Example Dataset Rows ---")
    print(dataset.head().to_string(index=False))

    print(f"\nDataset saved to: {OUTPUT_FILE}")
    print("\nDataset creation complete.")


if __name__ == "__main__":
    main()
