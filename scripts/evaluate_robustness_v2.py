
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score

from backend.audio_processing.rhythm_analyser import (
    RhythmAnalyser
)

from backend.machine_learning.dataset_generator import (
    DatasetGenerator
)

from backend.machine_learning.feature_extractor import (
    FeatureExtractor
)

from backend.machine_learning.rule_based_classifier import (
    RuleBasedClassifier
)


SAMPLE_RATE = 44100
SAMPLES_PER_CLASS = 20
RANDOM_SEED = 456

MODEL_PATH = Path("models/tempo_classifier.joblib")
RESULTS_DIR = Path("results")


CONDITIONS = {
    "clean": {
        "snr_db": None,
        "variable_attack": False
    },
    "background_noise": {
        "snr_db": 15,
        "variable_attack": False
    },
    "variable_attack": {
        "snr_db": None,
        "variable_attack": True
    },
    "combined": {
        "snr_db": 10,
        "variable_attack": True
    }
}


def render_audio(
    onsets,
    duration,
    frequency,
    variable_attack,
    snr_db,
    rng
):

    audio = np.zeros(
        int(duration * SAMPLE_RATE),
        dtype=np.float32
    )

    for onset in onsets:

        if variable_attack:

            amplitude = rng.uniform(0.3, 1.0)
            attack = rng.uniform(0.005, 0.035)
            decay = rng.uniform(0.03, 0.12)

        else:

            amplitude = 1.0
            attack = 0.001
            decay = 0.03

        note_duration = attack + decay * 4

        time = (
            np.arange(
                int(note_duration * SAMPLE_RATE)
            ) / SAMPLE_RATE
        )

        # Construct the note's attack and decay envelope.
        envelope = (
            np.minimum(time / attack, 1.0)
            * np.exp(
                -np.maximum(time - attack, 0) / decay
            )
        )

        # Generate a harmonic signal.
        note = (
            np.sin(2 * np.pi * frequency * time)
            + 0.3 * np.sin(
                2 * np.pi * frequency * 2 * time
            )
        )

        note *= envelope * amplitude
        #Apply a smooth fade-out to the note to reduce abrupt endings.
        fade_duration = 0.020

        fade_samples = min(
            int(fade_duration * SAMPLE_RATE),
            len(note)
        )

        if fade_samples > 0:

            fade_envelope = np.linspace(
                1.0,
                0.0,
                fade_samples
            )

            note[-fade_samples:] *= fade_envelope

        start = int(round(onset * SAMPLE_RATE))
        end = min(start + len(note), len(audio))

        if 0 <= start < end:

            audio[start:end] += note[:end - start]

    # Add background noise at the requested SNR.
    if snr_db is not None:

        signal_power = np.mean(audio ** 2)

        noise_power = (
            signal_power / (10 ** (snr_db / 10))
        )

        noise = rng.normal(
            0,
            np.sqrt(noise_power),
            size=len(audio)
        )

        audio += noise.astype(np.float32)

    # Prevent clipping.
    peak = np.max(np.abs(audio))

    if peak > 1:

        audio /= peak

    return audio


def evaluate_condition(
    condition_name,
    configuration,
    performances,
    model_data
):

    analyser = RhythmAnalyser(hop_length=256)
    extractor = FeatureExtractor(tolerance_ms=150)

    baseline = RuleBasedClassifier()

    model = model_data["model"]
    feature_names = model_data["feature_names"]

    rows = []

    print(f"\n--- Condition: {condition_name} ---")

    for index, performance in enumerate(
        performances,
        start=1
    ):

        # Reproducible random audio characteristics.
        rng = np.random.default_rng(
            RANDOM_SEED + index
        )

        reference_audio = render_audio(
            onsets=performance.reference_onsets,
            duration=performance.duration,
            frequency=1000,
            rng=rng,
            **configuration
        )

        target_audio = render_audio(
            onsets=performance.target_onsets,
            duration=performance.duration,
            frequency=500,
            rng=rng,
            **configuration
        )

        reference_rhythm = analyser.analyse(
            reference_audio,
            SAMPLE_RATE
        )

        target_rhythm = analyser.analyse(
            target_audio,
            SAMPLE_RATE
        )

        row = {
            "condition": condition_name,
            "performance_id": performance.performance_id,
            "actual_label": performance.label,

            "expected_reference_events": len(
                performance.reference_onsets
            ),

            "expected_target_events": len(
                performance.target_onsets
            ),

            "detected_reference_events": (
                reference_rhythm["onset_count"]
            ),

            "detected_target_events": (
                target_rhythm["onset_count"]
            )
        }

        try:

            features = extractor.extract(
                reference_rhythm["onset_times"],
                target_rhythm["onset_times"]
            )

        except ValueError as error:

            row.update({
                "predicted_label": "unclassified",
                "baseline_prediction": "unclassified",
                "status": str(error)
            })

        else:

            X = pd.DataFrame(
                [features],
                columns=feature_names
            )

            prediction = model.predict(X)[0]

            baseline_prediction = (
                baseline.classify_performance(
                    features
                )
            )

            row.update({
                "predicted_label": prediction,
                "baseline_prediction": baseline_prediction,
                "status": "success",
                **features
            })

        rows.append(row)

        if index % 20 == 0:

            print(
                f"Processed "
                f"{index}/{len(performances)}"
            )

    return pd.DataFrame(rows)


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_data = joblib.load(MODEL_PATH)

    generator = DatasetGenerator(
        seed=RANDOM_SEED
    )

    performances = generator.generate_dataset(
        samples_per_class=SAMPLES_PER_CLASS
    )

    labels = sorted(generator.CLASSES)

    all_results = []
    summaries = []

    print("=" * 65)
    print("TEMPO - Audio Robustness Evaluation")
    print("=" * 65)

    print(f"Model: {model_data['model_name']}")
    print(f"Performances per condition: {len(performances)}")
    print(f"Number of conditions: {len(CONDITIONS)}")

    for name, configuration in CONDITIONS.items():

        results = evaluate_condition(
            name,
            configuration,
            performances,
            model_data
        )

        actual = results["actual_label"]
        predicted = results["predicted_label"]

        accuracy = accuracy_score(
            actual,
            predicted
        )

        macro_f1 = f1_score(
            actual,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0
        )

        baseline_f1 = f1_score(
            actual,
            results["baseline_prediction"],
            labels=labels,
            average="macro",
            zero_division=0
        )

        failures = (
            results["status"] != "success"
        ).sum()

        summaries.append({
            "condition": name,
            "samples": len(results),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "baseline_f1": baseline_f1,
            "ml_improvement": macro_f1 - baseline_f1,
            "processing_failures": failures
        })

        all_results.append(results)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Baseline F1: {baseline_f1:.4f}")
        print(f"Processing failures: {failures}")

    summary = pd.DataFrame(summaries)

    detailed_results = pd.concat(
        all_results,
        ignore_index=True
    )

    summary.to_csv(
        RESULTS_DIR / "robustness_summary_v2.csv",
        index=False
    )

    detailed_results.to_csv(
        RESULTS_DIR / "robustness_details_v2.csv",
        index=False
    )

    print("\n--- Robustness Comparison ---")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Compare ML and rule-based classification.
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(summary))
    width = 0.35

    ax.bar(
        x - width / 2,
        summary["macro_f1"],
        width,
        label="Machine Learning",
        color="seagreen"
    )

    ax.bar(
        x + width / 2,
        summary["baseline_f1"],
        width,
        label="Rule-Based",
        color="steelblue"
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        name.replace("_", " ").title()
        for name in summary["condition"]
    ])

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("TEMPO - Audio Robustness Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    fig.savefig(
        RESULTS_DIR / "robustness_comparison_v2.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nRobustness evaluation complete.")

    plt.show()


if __name__ == "__main__":
    main()
