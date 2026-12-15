
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import ConfusionMatrixDisplay


RESULTS_DIR = Path("results")

DATA_PATH = (
    RESULTS_DIR / "robustness_details.csv"
)


def main():

    data = pd.read_csv(DATA_PATH)

    # Calculate the difference between detected
    # and expected onset counts.
    data["reference_count_error"] = (
        data["detected_reference_events"]
        - data["expected_reference_events"]
    )

    data["target_count_error"] = (
        data["detected_target_events"]
        - data["expected_target_events"]
    )

    data["reference_absolute_error"] = (
        data["reference_count_error"].abs()
    )

    data["target_absolute_error"] = (
        data["target_count_error"].abs()
    )

    data["correct_prediction"] = (
        data["actual_label"]
        == data["predicted_label"]
    )

    print("=" * 65)
    print("TEMPO - Robustness Diagnostics")
    print("=" * 65)

    summaries = []

    for condition, group in data.groupby(
        "condition",
        sort=False
    ):

        print(f"\n--- {condition.upper()} ---")

        print(
            f"Performances: {len(group)}"
        )

        print(
            f"Correct predictions: "
            f"{group['correct_prediction'].sum()}"
        )

        print("\nPredicted class distribution:")

        print(
            group["predicted_label"]
            .value_counts()
            .to_string()
        )

        print("\nMean onset count errors:")

        print(
            f"Reference: "
            f"{group['reference_count_error'].mean():.2f}"
        )

        print(
            f"Target: "
            f"{group['target_count_error'].mean():.2f}"
        )

        print("\nMean absolute onset count errors:")

        print(
            f"Reference: "
            f"{group['reference_absolute_error'].mean():.2f}"
        )

        print(
            f"Target: "
            f"{group['target_absolute_error'].mean():.2f}"
        )

        print("\nMean synchronisation features:")

        feature_columns = [
            "match_rate",
            "unmatched_reference_ratio",
            "unmatched_target_ratio",
            "mean_offset_ms",
            "standard_deviation_ms",
            "outlier_ratio",
            "drift_r2"
        ]

        print(
            group[feature_columns]
            .mean()
            .round(4)
            .to_string()
        )

        summaries.append({
            "condition": condition,
            "accuracy": group[
                "correct_prediction"
            ].mean(),
            "reference_count_mae": group[
                "reference_absolute_error"
            ].mean(),
            "target_count_mae": group[
                "target_absolute_error"
            ].mean(),
            "mean_match_rate": group[
                "match_rate"
            ].mean(),
            "mean_unmatched_target_ratio": group[
                "unmatched_target_ratio"
            ].mean(),
            "mean_timing_variation_ms": group[
                "standard_deviation_ms"
            ].mean()
        })

        # Generate a confusion matrix for each condition.
        labels = sorted(
            set(group["actual_label"])
            | set(group["predicted_label"])
        )

        fig, ax = plt.subplots(
            figsize=(11, 9)
        )

        ConfusionMatrixDisplay.from_predictions(
            group["actual_label"],
            group["predicted_label"],
            labels=labels,
            cmap="Greens",
            xticks_rotation=45,
            ax=ax
        )

        ax.set_title(
            f"TEMPO - {condition.replace('_', ' ').title()}"
        )

        plt.tight_layout()

        fig.savefig(
            RESULTS_DIR /
            f"diagnostic_{condition}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        RESULTS_DIR / "robustness_diagnostics.csv",
        index=False
    )

    print("\n--- Diagnostic Summary ---")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Compare absolute onset count errors.
    x = np.arange(len(summary))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        x - width / 2,
        summary["reference_count_mae"],
        width,
        label="Reference Track",
        color="steelblue"
    )

    ax.bar(
        x + width / 2,
        summary["target_count_mae"],
        width,
        label="Target Track",
        color="seagreen"
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        name.replace("_", " ").title()
        for name in summary["condition"]
    ])

    ax.set_ylabel("Mean Absolute Onset Count Error")

    ax.set_title(
        "TEMPO - Onset Detection Diagnostics"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    fig.savefig(
        RESULTS_DIR / "onset_count_diagnostics.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nDiagnostic evaluation complete.")

    plt.show()


if __name__ == "__main__":
    main()
