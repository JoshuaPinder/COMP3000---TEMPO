
import numpy as np


class TimingAnalyser:
    """
    Measures relative timing differences between
    corresponding musical events in two audio tracks.
    """

    def __init__(self, tolerance_ms=150):

        if tolerance_ms <= 0:
            raise ValueError("Tolerance must be positive.")

        self.tolerance = tolerance_ms / 1000

    def analyse(self, reference_onsets, target_onsets):

        reference = np.sort(
            np.asarray(reference_onsets, dtype=float)
        )

        target = np.sort(
            np.asarray(target_onsets, dtype=float)
        )

        if not np.all(np.isfinite(reference)):
            raise ValueError("Invalid reference timestamps.")

        if not np.all(np.isfinite(target)):
            raise ValueError("Invalid target timestamps.")

        matched_reference = []
        matched_target = []

        used_targets = set()
        timing_errors = []

        for reference_time in reference:

            if len(target) == 0:
                break

            distances = np.abs(target - reference_time)

            # Prevent an onset from being matched twice.
            for index in used_targets:
                distances[index] = np.inf

            closest_index = np.argmin(distances)

            if distances[closest_index] <= self.tolerance:

                target_time = target[closest_index]

                matched_reference.append(reference_time)
                matched_target.append(target_time)

                used_targets.add(closest_index)

                # Positive = target plays behind reference.
                # Negative = target plays ahead of reference.
                error_ms = (
                    target_time - reference_time
                ) * 1000

                timing_errors.append(error_ms)

        errors = np.asarray(timing_errors)

        matched_count = len(errors)

        result = {
            "reference_count": len(reference),
            "target_count": len(target),
            "matched_count": matched_count,
            "unmatched_reference": (
                len(reference) - matched_count
            ),
            "unmatched_target": (
                len(target) - matched_count
            ),
            "match_rate": (
                matched_count / len(reference)
                if len(reference) else 0.0
            ),
            "matched_reference": np.asarray(
                matched_reference
            ),
            "matched_target": np.asarray(
                matched_target
            ),
            "timing_errors_ms": errors,
            "mean_offset_ms": None,
            "mean_absolute_error_ms": None,
            "standard_deviation_ms": None,
            "maximum_error_ms": None,
            "rmse_ms": None
        }

        if matched_count > 0:

            result.update({
                "mean_offset_ms": float(
                    np.mean(errors)
                ),
                "mean_absolute_error_ms": float(
                    np.mean(np.abs(errors))
                ),
                "standard_deviation_ms": float(
                    np.std(errors)
                ),
                "maximum_error_ms": float(
                    np.max(np.abs(errors))
                ),
                "rmse_ms": float(
                    np.sqrt(np.mean(errors ** 2))
                )
            })

        return result
