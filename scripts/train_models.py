
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score
)
from sklearn.model_selection import train_test_split

from backend.machine_learning.model_trainer import (
    ModelTrainer
)


DATASET_PATH = Path(
    "data/processed/tempo_ml_dataset.csv"
)

MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

RANDOM_STATE = 42


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("TEMPO - Machine Learning Model Training")
    print("=" * 65)

    # Load the generated feature dataset.
    dataset = pd.read_csv(DATASET_PATH)

    # Exclude labels and identifiers from model inputs.
    X = dataset.drop(
        columns=["performance_id", "label"]
    )

    y = dataset["label"]

    # Create a reproducible stratified split.
    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    print("\n--- Dataset Information ---")
    print(f"Total samples: {len(dataset)}")
    print(f"Features: {X.shape[1]}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Classes: {y.nunique()}")

    if len(X_train) < 5000:

        raise ValueError(
            "At least 5,000 training samples are required."
        )

    trainer = ModelTrainer(
        random_state=RANDOM_STATE
    )

    models = trainer.create_models()

    results = []

    print("\n--- Cross-Validation ---")

    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        metrics = trainer.cross_validate_model(
            model,
            X_train,
            y_train
        )

        results.append({
            "model": name,
            **metrics
        })

        print(
            f"Accuracy: "
            f"{metrics['cv_accuracy']:.4f}"
        )

        print(
            f"Macro F1: "
            f"{metrics['cv_f1']:.4f}"
        )

        print(
            f"F1 standard deviation: "
            f"{metrics['cv_f1_std']:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "cv_f1",
        ascending=False
    )

    results_df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\n--- Model Comparison ---")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Select the best learned model using training
    # cross-validation results, not the test set.
    ml_results = results_df[
        ~results_df["model"].isin([
            "Dummy Classifier",
            "Rule-Based Classifier"
        ])
    ]

    best_model_name = ml_results.iloc[0]["model"]
    best_model = models[best_model_name]

    print(
        f"\nSelected ML model: {best_model_name}"
    )

    # Fit the selected model on all 5,600 samples.
    best_model.fit(X_train, y_train)

    # Evaluate the untouched test dataset.
    predictions = best_model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print("\n--- Held-Out Test Results ---")
    print(f"Model: {best_model_name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print("\n--- Classification Report ---")
    print(report)

    # Evaluate the non-ML baseline on the same test set.
    baseline = models["Rule-Based Classifier"]

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(
        X_test
    )

    baseline_f1 = f1_score(
        y_test,
        baseline_predictions,
        average="macro"
    )

    print("\n--- Rule-Based Comparison ---")

    print(
        f"Rule-based macro F1: {baseline_f1:.4f}"
    )

    print(
        f"Selected ML macro F1: {macro_f1:.4f}"
    )

    print(
        f"Difference: "
        f"{macro_f1 - baseline_f1:+.4f}"
    )

    # Save the trained model and feature metadata.
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "feature_names": X.columns.tolist(),
            "training_samples": len(X_train),
            "test_accuracy": accuracy,
            "test_macro_f1": macro_f1,
            "random_state": RANDOM_STATE
        },
        MODEL_DIR / "tempo_classifier.joblib"
    )

    report_path = (
        RESULTS_DIR / "classification_report.txt"
    )

    report_path.write_text(
        f"Selected model: {best_model_name}\n"
        f"Training samples: {len(X_train)}\n"
        f"Testing samples: {len(X_test)}\n"
        f"Test accuracy: {accuracy:.4f}\n"
        f"Test macro F1: {macro_f1:.4f}\n"
        f"Rule-based macro F1: {baseline_f1:.4f}\n\n"
        f"{report}",
        encoding="utf-8"
    )

    # Generate a confusion matrix.
    fig, ax = plt.subplots(figsize=(11, 9))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=sorted(y.unique()),
        cmap="Greens",
        xticks_rotation=45,
        ax=ax
    )

    ax.set_title(
        f"TEMPO - {best_model_name} Confusion Matrix"
    )

    plt.tight_layout()

    fig.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\n--- Saved Outputs ---")
    print("models/tempo_classifier.joblib")
    print("results/model_comparison.csv")
    print("results/classification_report.txt")
    print("results/confusion_matrix.png")

    print("\nTraining and evaluation complete.")

    plt.show()


if __name__ == "__main__":
    main()
