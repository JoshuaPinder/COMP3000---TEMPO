
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from backend.audio_processing.audio_loader import AudioLoader
from backend.audio_processing.rhythm_analyser import RhythmAnalyser
from backend.synchronisation.timing_analyser import TimingAnalyser


DATA_DIR = Path("data/synthetic/synchronisation")


def extract_onsets(file_path):

    loader = AudioLoader()
    analyser = RhythmAnalyser(hop_length=256)

    audio_data = loader.load_audio(file_path)

    result = analyser.analyse(
        audio_data["audio"],
        audio_data["sample_rate"]
    )

    return result["onset_times"]


def main():

    ground_truth = np.load(
        DATA_DIR / "ground_truth.npz"
    )

    expected_onsets = ground_truth["reference_onsets"]
    expected_offsets = ground_truth["variable_offsets_ms"]

    reference_onsets = extract_onsets(
        DATA_DIR / "reference.wav"
    )

    target_onsets = extract_onsets(
        DATA_DIR / "target_variable.wav"
    )

    analyser = TimingAnalyser(tolerance_ms=150)

    result = analyser.analyse(
        reference_onsets,
        target_onsets
    )

    measured_offsets = result["timing_errors_ms"]

    # Verify event correspondence before comparing offsets.
    if result["matched_count"] != len(expected_offsets):
        raise ValueError(
            "Detected event count differs from ground truth."
        )

    expected_targets = (
        expected_onsets + expected_offsets / 1000
    )

    if not np.allclose(
        result["matched_reference"],
        expected_onsets,
        atol=0.05,
        rtol=0
    ):
        raise ValueError("Reference event alignment failed.")

    if not np.allclose(
        result["matched_target"],
        expected_targets,
        atol=0.05,
        rtol=0
    ):
        raise ValueError("Target event alignment failed.")

    errors = measured_offsets - expected_offsets

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    max_error = np.max(np.abs(errors))

    correlation = np.corrcoef(
        expected_offsets,
        measured_offsets
    )[0, 1]

    print("=" * 60)
    print("TEMPO - Variable Synchronisation Evaluation")
    print("=" * 60)

    print(f"Expected events: {len(expected_offsets)}")
    print(f"Matched events: {result['matched_count']}")
    print(f"Match rate: {result['match_rate']:.2%}")

    print("\n--- Timing Characteristics ---")

    print(f"Expected mean offset: "
          f"{np.mean(expected_offsets):.2f} ms")

    print(f"Measured mean offset: "
          f"{np.mean(measured_offsets):.2f} ms")

    print(f"Expected jitter: "
          f"{np.std(expected_offsets):.2f} ms")

    print(f"Measured jitter: "
          f"{np.std(measured_offsets):.2f} ms")

    print("\n--- Estimation Accuracy ---")

    print(f"MAE: {mae:.2f} ms")
    print(f"RMSE: {rmse:.2f} ms")
    print(f"Maximum error: {max_error:.2f} ms")
    print(f"Correlation: {correlation:.4f}")

    # Generate experimental visualisations.
    events = np.arange(1, len(expected_offsets) + 1)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(14, 8),
        sharex=True
    )

    axes[0].plot(
        events,
        expected_offsets,
        marker="o",
        label="Ground Truth",
        color="royalblue"
    )

    axes[0].plot(
        events,
        measured_offsets,
        marker="x",
        linestyle="--",
        label="TEMPO Measurement",
        color="seagreen"
    )

    axes[0].axhline(0, color="grey", linestyle=":")
    axes[0].set_ylabel("Timing Offset (ms)")
    axes[0].set_title("Expected vs Measured Timing")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].bar(
        events,
        errors,
        color="seagreen"
    )

    axes[1].axhline(0, color="grey", linestyle=":")
    axes[1].set_title("Individual Event Estimation Errors")
    axes[1].set_xlabel("Musical Event")
    axes[1].set_ylabel("Estimation Error (ms)")
    axes[1].grid(alpha=0.2)

    fig.suptitle(
        "TEMPO - Variable Synchronisation Analysis",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    fig.savefig(
        output_dir / "variable_synchronisation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    main()
