
import numpy as np

from backend.audio_processing.audio_loader import AudioLoader
from backend.audio_processing.rhythm_analyser import RhythmAnalyser


def main():

    loader = AudioLoader()
    analyser = RhythmAnalyser(hop_length=256)

    audio_data = loader.load_audio("data/raw/test.wav")

    rhythm_data = analyser.analyse(
        audio_data["audio"],
        audio_data["sample_rate"]
    )

    # Known characteristics of the synthetic recording
    expected_tempo = 120.0
    expected_onsets = np.arange(0.5, 15, 0.5)

    detected_tempo = rhythm_data["tempo"]
    detected_onsets = rhythm_data["onset_times"]

    # Tempo estimation error
    tempo_error = abs(detected_tempo - expected_tempo)

    tempo_error_percentage = (
        tempo_error / expected_tempo
    ) * 100

    print("=" * 50)
    print("TEMPO - Rhythm Detection Evaluation")
    print("=" * 50)

    print(f"Expected tempo: {expected_tempo:.2f} BPM")
    print(f"Detected tempo: {detected_tempo:.2f} BPM")
    print(f"Tempo error: {tempo_error:.2f} BPM")
    print(f"Tempo error percentage: "
          f"{tempo_error_percentage:.2f}%")

    print(f"\nExpected onsets: {len(expected_onsets)}")
    print(f"Detected onsets: {len(detected_onsets)}")

    # Match detected onsets to ground truth
    # using a maximum tolerance of 50 milliseconds.
    tolerance = 0.050
    matched_indices = set()
    timing_errors = []

    for expected in expected_onsets:

        distances = np.abs(detected_onsets - expected)

        for index in matched_indices:
            distances[index] = np.inf

        if len(distances) == 0:
            continue

        closest = np.argmin(distances)

        if distances[closest] <= tolerance:

            matched_indices.add(closest)

            error = (
                detected_onsets[closest] - expected
            ) * 1000

            timing_errors.append(error)

    true_positives = len(timing_errors)
    false_positives = len(detected_onsets) - true_positives
    false_negatives = len(expected_onsets) - true_positives

    precision = (
        true_positives / len(detected_onsets)
        if len(detected_onsets) else 0
    )

    recall = true_positives / len(expected_onsets)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\n--- Onset Detection Metrics ---")

    print(f"True positives: {true_positives}")
    print(f"False positives: {false_positives}")
    print(f"False negatives: {false_negatives}")

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 score: {f1:.4f}")

    if timing_errors:

        errors = np.array(timing_errors)

        print("\n--- Timing Accuracy ---")

        print(f"Mean signed error: "
              f"{np.mean(errors):.2f} ms")

        print(f"Mean absolute error: "
              f"{np.mean(np.abs(errors)):.2f} ms")

        print(f"Maximum absolute error: "
              f"{np.max(np.abs(errors)):.2f} ms")

        print(f"Standard deviation: "
              f"{np.std(errors):.2f} ms")


if __name__ == "__main__":
    main()
