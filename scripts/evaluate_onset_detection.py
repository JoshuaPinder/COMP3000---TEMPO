
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.audio_processing.rhythm_analyser import (
    RhythmAnalyser
)


SAMPLE_RATE = 44100
DURATION = 15
RANDOM_SEED = 789
REPETITIONS = 10
TOLERANCE_MS = 50

RESULTS_DIR = Path("results")


CONDITIONS = {
    "clean": {},

    "attack_only": {
        "variable_attack": True
    },

    "decay_only": {
        "variable_decay": True
    },

    "amplitude_only": {
        "variable_amplitude": True
    },

    "smooth_ending": {
        "smooth_ending": True
    },

    "all_variations": {
        "variable_attack": True,
        "variable_decay": True,
        "variable_amplitude": True
    },

    "smooth_attack": {
        "variable_attack": True,
        "smooth_ending": True
    },

    "smooth_decay": {
        "variable_decay": True,
        "smooth_ending": True
    },

    "smooth_amplitude": {
        "variable_amplitude": True,
        "smooth_ending": True
    },

    "smooth_all_variations": {
        "variable_attack": True,
        "variable_decay": True,
        "variable_amplitude": True,
        "smooth_ending": True
    }
}

def render_audio(
    onsets,
    frequency,
    rng,
    variable_attack=False,
    variable_decay=False,
    variable_amplitude=False,
    smooth_ending=False
):

    audio = np.zeros(
        DURATION * SAMPLE_RATE,
        dtype=np.float32
    )

    for onset in onsets:

        # Generate parameters independently so that
        # experimental conditions remain comparable.
        random_attack = rng.uniform(0.005, 0.035)
        random_decay = rng.uniform(0.03, 0.12)
        random_amplitude = rng.uniform(0.3, 1.0)

        attack = (
            random_attack
            if variable_attack else 0.001
        )

        decay = (
            random_decay
            if variable_decay else 0.03
        )

        amplitude = (
            random_amplitude
            if variable_amplitude else 1.0
        )

        note_duration = attack + decay * 4

        time = np.arange(
            int(note_duration * SAMPLE_RATE)
        ) / SAMPLE_RATE

        envelope = (
            np.minimum(time / attack, 1.0)
            * np.exp(
                -np.maximum(time - attack, 0) / decay
            )
        )

        note = (
            np.sin(2 * np.pi * frequency * time)
            + 0.3 * np.sin(
                2 * np.pi * frequency * 2 * time
            )
        )

        note *= envelope * amplitude

        # Apply a gradual fade to the final 20 ms.
        if smooth_ending:

            fade_samples = min(
                int(0.020 * SAMPLE_RATE),
                len(note)
            )

            note[-fade_samples:] *= np.linspace(
                1.0,
                0.0,
                fade_samples
            )

        start = int(round(onset * SAMPLE_RATE))

        end = min(
            start + len(note),
            len(audio)
        )

        if 0 <= start < end:

            audio[start:end] += note[:end - start]

    peak = np.max(np.abs(audio))

    if peak > 1:
        audio /= peak

    return audio


def evaluate_onsets(expected, detected):

    expected = np.sort(expected)
    detected = np.sort(detected)

    tolerance = TOLERANCE_MS / 1000

    used_indices = set()
    timing_errors = []

    for expected_time in expected:

        distances = np.abs(
            detected - expected_time
        )

        if len(distances) == 0:
            break

        for index in used_indices:
            distances[index] = np.inf

        closest = np.argmin(distances)

        if distances[closest] <= tolerance:

            used_indices.add(closest)

            error = (
                detected[closest] - expected_time
            ) * 1000

            timing_errors.append(error)

    true_positives = len(timing_errors)

    false_positives = (
        len(detected) - true_positives
    )

    false_negatives = (
        len(expected) - true_positives
    )

    precision = (
        true_positives / len(detected)
        if len(detected) else 0.0
    )

    recall = (
        true_positives / len(expected)
        if len(expected) else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    errors = np.asarray(timing_errors)

    return {
        "expected_onsets": len(expected),
        "detected_onsets": len(detected),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "timing_mae_ms": (
            np.mean(np.abs(errors))
            if len(errors) else np.nan
        ),
        "signed_error_ms": (
            np.mean(errors)
            if len(errors) else np.nan
        ),
        "timing_std_ms": (
            np.std(errors)
            if len(errors) else np.nan
        )
    }


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    analyser = RhythmAnalyser(
        hop_length=256
    )

    expected = np.arange(
        0.5, DURATION, 0.5
    )

    rows = []

    print("=" * 65)
    print("TEMPO - Onset Detection Isolation Experiment")
    print("=" * 65)

    for condition, configuration in CONDITIONS.items():

        print(f"\nEvaluating {condition}...")

        for repetition in range(REPETITIONS):

            for frequency in [500, 1000]:

                rng = np.random.default_rng(
                    RANDOM_SEED + repetition
                )

                audio = render_audio(
                    onsets=expected,
                    frequency=frequency,
                    rng=rng,
                    **configuration
                )

                rhythm = analyser.analyse(
                    audio,
                    SAMPLE_RATE
                )

                detected = rhythm["onset_times"]

                metrics = evaluate_onsets(
                    expected,
                    detected
                )

                rows.append({
                    "condition": condition,
                    "repetition": repetition,
                    "frequency": frequency,
                    **metrics
                })

    results = pd.DataFrame(rows)

    summary = results.groupby(
        "condition",
        sort=False
    )[
        [
            "detected_onsets",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "timing_mae_ms",
            "signed_error_ms",
            "timing_std_ms"
        ]
    ].mean()

    print("\n--- Onset Detection Results ---")

    print(
        summary.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    results.to_csv(
        RESULTS_DIR / "onset_isolation_extended_details.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "onset_isolation_extended_summary.csv"
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(13, 12)
    )

    labels = [
        name.replace("_", " ").title()
        for name in summary.index
    ]

    x = np.arange(len(labels))

    # Compare onset detection quality.
    axes[0].bar(
        x,
        summary["f1"],
        color="seagreen"
    )

    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("F1 Score")
    axes[0].set_title("Onset Detection Performance")

    # Compare false positives and false negatives.
    width = 0.35

    axes[1].bar(
        x - width / 2,
        summary["false_positives"],
        width,
        label="False Positives",
        color="indianred"
    )

    axes[1].bar(
        x + width / 2,
        summary["false_negatives"],
        width,
        label="False Negatives",
        color="steelblue"
    )

    axes[1].set_ylabel("Mean Event Count")
    axes[1].set_title("Onset Detection Errors")
    axes[1].legend()

    # Compare individual onset timing accuracy.
    axes[2].bar(
        x,
        summary["timing_mae_ms"],
        color="seagreen"
    )

    axes[2].set_ylabel("Timing MAE (ms)")
    axes[2].set_title("Matched Onset Timing Accuracy")

    for ax in axes:

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "TEMPO - Onset Detection Isolation Experiment",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        RESULTS_DIR / "onset_isolation_extended_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nOnset isolation experiment complete.")

    plt.show()


if __name__ == "__main__":
    main()
