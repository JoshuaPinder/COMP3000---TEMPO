
import numpy as np

from backend.synchronisation.timing_analyser import TimingAnalyser


class FeatureExtractor:
    """
    Extracts numerical synchronisation features
    for supervised machine learning.
    """

    def __init__(self, tolerance_ms=150):

        self.timing_analyser = TimingAnalyser(
            tolerance_ms=tolerance_ms
        )

    def extract(self, reference_onsets, target_onsets):

        result = self.timing_analyser.analyse(
            reference_onsets,
            target_onsets
        )

        offsets = result["timing_errors_ms"]
        reference_times = result["matched_reference"]

        if len(offsets) == 0:
            raise ValueError(
                "Cannot extract timing features without matched events."
            )

        # Central tendency and timing variability
        mean_offset = np.mean(offsets)
        median_offset = np.median(offsets)

        mean_absolute_deviation = np.mean(
            np.abs(offsets)
        )

        standard_deviation = np.std(offsets)

        rmse = np.sqrt(
            np.mean(offsets ** 2)
        )

        maximum_deviation = np.max(
            np.abs(offsets)
        )

        # Distribution characteristics
        q25, q75 = np.percentile(
            offsets, [25, 75]
        )

        interquartile_range = q75 - q25

        percentile_95 = np.percentile(
            np.abs(offsets), 95
        )

        # Estimate timing drift using linear regression
        drift = 0.0
        drift_r2 = 0.0

        if (
            len(offsets) > 1
            and np.ptp(reference_times) > 0
        ):

            times = (
                reference_times - reference_times[0]
            )

            slope, intercept = np.polyfit(
                times,
                offsets,
                1
            )

            drift = slope

            predicted = slope * times + intercept

            residual_sum = np.sum(
                (offsets - predicted) ** 2
            )

            total_sum = np.sum(
                (offsets - mean_offset) ** 2
            )

            if total_sum > 1e-12:
                drift_r2 = 1 - (
                    residual_sum / total_sum
                )

        # Detect deviations from typical timing.
        # The threshold is an experimental parameter.
        outlier_ratio = np.mean(
            np.abs(offsets - median_offset) > 30
        )

        # Measure changes between matched events
        consecutive_variation = 0.0

        if len(offsets) > 1:

            consecutive_variation = np.mean(
                np.abs(np.diff(offsets))
            )

        reference_count = result["reference_count"]
        target_count = result["target_count"]

        unmatched_reference_ratio = (
            result["unmatched_reference"] / reference_count
            if reference_count else 0.0
        )

        unmatched_target_ratio = (
            result["unmatched_target"] / target_count
            if target_count else 0.0
        )

        return {
            "mean_offset_ms": float(mean_offset),
            "mean_absolute_deviation_ms": float(
                mean_absolute_deviation
            ),
            "standard_deviation_ms": float(
                standard_deviation
            ),
            "rmse_ms": float(rmse),
            "maximum_deviation_ms": float(
                maximum_deviation
            ),
            "median_offset_ms": float(median_offset),
            "interquartile_range_ms": float(
                interquartile_range
            ),
            "percentile_95_ms": float(percentile_95),
            "drift_ms_per_second": float(drift),
            "drift_r2": float(drift_r2),
            "outlier_ratio": float(outlier_ratio),
            "match_rate": float(result["match_rate"]),
            "unmatched_reference_ratio": float(
                unmatched_reference_ratio
            ),
            "unmatched_target_ratio": float(
                unmatched_target_ratio
            ),
            "consecutive_variation_ms": float(
                consecutive_variation
            )
        }
