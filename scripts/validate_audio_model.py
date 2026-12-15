
from pathlib import Path

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score
)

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


MODEL_PATH = Path("models/tempo_classifier.joblib")
RESULTS_DIR = Path("results")

SAMPLE_RATE = 44100
SAMPLES_PER_CLASS = 20
RANDOM_SEED = 123


def render_audio(onsets, duration, frequency):

    return librosa.clicks(
        times=onsets,
        sr=SAMPLE_RATE,
        click_freq=frequency,
        click_duration=0.03,
        length=int(duration * SAMPLE_RATE)
    )


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load our existing trained model.
    model_data = joblib.load(MODEL_PATH)

    model = model_data["model"]
    model_name = model_data["model_name"]
    feature_names = model_data["feature_names"]

    generator = DatasetGenerator(
        seed=RANDOM_SEED
    )

    rhythm_analyser = RhythmAnalyser(
        hop_length=256
    )

    extractor = FeatureExtractor(
        tolerance_ms=150
    )

    baseline = RuleBasedClassifier()

    performances = generator.generate_dataset(
        samples_per_class=SAMPLES_PER_CLASS
    )

    rows = []

    print("=" * 65)
    print("TEMPO - Audio-Based Model Validation")
    print("=" * 65)

    print(f"Loaded model: {model_name}")
    print(f"Validation performances: {len(performances)}")

    for index, performance in enumerate(
        performances, start=1
    ):

        # Generate different transient sounds
        # for the reference and target tracks.
        reference_audio = render_audio(
            performance.reference_onsets,
            performance.duration,
            frequency=1000
        )

        target_audio = render_audio(
            performance.target_onsets,
            performance.duration,
            frequency=500
        )

        reference_rhythm = rhythm_analyser.analyse(
            reference_audio,
            SAMPLE_RATE
        )

        target_rhythm = rhythm_analyser.analyse(
            target_audio,
            SAMPLE_RATE
        )

        row = {
            "performance_id": performance.performance_id,
            "actual_label": performance.label
        }

        try:

            features = extractor.extract(
                reference_rhythm["onset_times"],
                target_rhythm["onset_times"]
            )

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

        except ValueError as error:

            row.update({
                "predicted_label": "unclassified",
                "baseline_prediction": "unclassified",
                "status": str(error)
            })

        rows.append(row)

        if index % 10 == 0:

            print(
                f"Processed "
                f"{index}/{len(performances)}"
            )

    results = pd.DataFrame(rows)

    actual = results["actual_label"]
    predicted = results["predicted_label"]
    baseline_predictions = results[
        "baseline_prediction"
    ]

    labels = sorted(generator.CLASSES)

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
        baseline_predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    failed_count = (
        results["status"] != "success"
    ).sum()

    print("\n--- Audio Validation Results ---")

    print(f"Model: {model_name}")
    print(f"Total performances: {len(results)}")
    print(f"Processing failures: {failed_count}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Rule-based macro F1: {baseline_f1:.4f}")

    print(
        f"ML improvement: "
        f"{macro_f1 - baseline_f1:+.4f}"
    )

    print("\n--- Classification Report ---")

    report = classification_report(
        actual,
        predicted,
        labels=labels,
        zero_division=0
    )

    print(report)

    results.to_csv(
        RESULTS_DIR / "audio_model_validation.csv",
        index=False
    )

    report_path = (
        RESULTS_DIR / "audio_validation_report.txt"
    )

    report_path.write_text(
        f"Model: {model_name}\n"
        f"Total performances: {len(results)}\n"
        f"Processing failures: {failed_count}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Macro F1: {macro_f1:.4f}\n"
        f"Rule-based macro F1: {baseline_f1:.4f}\n\n"
        f"{report}",
        encoding="utf-8"
    )

    # Include processing failures in the matrix
    # rather than silently excluding them.
    matrix_labels = labels.copy()

    if failed_count > 0:
        matrix_labels.append("unclassified")

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    ConfusionMatrixDisplay.from_predictions(
        actual,
        predicted,
        labels=matrix_labels,
        cmap="Greens",
        xticks_rotation=45,
        ax=ax
    )

    ax.set_title(
        "TEMPO - Audio-Based Model Validation"
    )

    plt.tight_layout()

    fig.savefig(
        RESULTS_DIR / "audio_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nAudio validation complete.")

    plt.show()


if __name__ == "__main__":
    main()
