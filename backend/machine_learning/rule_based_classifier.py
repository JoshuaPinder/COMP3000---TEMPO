
import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin


class RuleBasedClassifier(ClassifierMixin, BaseEstimator):
    """
    Conventional rule-based timing behaviour classifier.

    Provides a non-machine learning baseline for
    comparison against trained classification models.
    """

    def fit(self, X, y):

        self.classes_ = np.unique(y)

        return self

    def classify_performance(self, features):

        mean_offset = features["mean_offset_ms"]
        deviation = features["standard_deviation_ms"]
        match_rate = features["match_rate"]
        drift_r2 = features["drift_r2"]
        drift = features["drift_ms_per_second"]
        outlier_ratio = features["outlier_ratio"]

        maximum_deviation = features[
            "maximum_deviation_ms"
        ]

        # Identify missing corresponding events.
        if match_rate < 0.95:
            return "missing_events"

        # Identify a consistent linear timing trend.
        if drift_r2 > 0.75 and abs(drift) > 1.0:
            return "gradual_drift"

        # Identify occasional large timing deviations.
        if (
            maximum_deviation > 45
            and 0 < outlier_ratio <= 0.20
        ):
            return "isolated_errors"

        # Identify substantial timing variability.
        if deviation > 10:
            return "random_variation"

        # Identify consistent timing offsets.
        if mean_offset < -10:
            return "consistently_early"

        if mean_offset > 10:
            return "consistently_late"

        return "aligned"

    def predict(self, X):

        predictions = []

        for _, row in X.iterrows():

            prediction = self.classify_performance(
                row
            )

            predictions.append(prediction)

        return np.asarray(predictions)
