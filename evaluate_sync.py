
from pathlib import Path

from backend.audio_processing.audio_loader import AudioLoader
from backend.audio_processing.rhythm_analyser import RhythmAnalyser
from backend.synchronisation.timing_analyser import TimingAnalyser


DATA_DIR = Path("data/synthetic/synchronisation")


def extract_onsets(file_path, loader, analyser):

    audio_data = loader.load_audio(file_path)

    rhythm_data = analyser.analyse(
        audio_data["audio"],
        audio_data["sample_rate"]
    )

    return rhythm_data["onset_times"]


def main():

    loader = AudioLoader()

    rhythm_analyser = RhythmAnalyser(
        hop_length=256
    )

    timing_analyser = TimingAnalyser(
        tolerance_ms=150
    )

    reference_onsets = extract_onsets(
        DATA_DIR / "reference.wav",
        loader,
        rhythm_analyser
    )

    offsets = [
        -100, -50, -25, -10,
        0,
        10, 25, 50, 100
    ]

    print("=" * 76)
    print("TEMPO - Synchronisation Evaluation")
    print("=" * 76)

    print(
        f"{'Expected':>10}"
        f"{'Measured':>12}"
        f"{'Error':>12}"
        f"{'Jitter':>12}"
        f"{'Match Rate':>14}"
    )

    print("-" * 76)

    for expected_offset in offsets:

        file_path = (
            DATA_DIR /
            f"target_{expected_offset:+d}ms.wav"
        )

        target_onsets = extract_onsets(
            file_path,
            loader,
            rhythm_analyser
        )

        result = timing_analyser.analyse(
            reference_onsets,
            target_onsets
        )

        measured = result["mean_offset_ms"]

        if measured is None:
            print(
                f"{expected_offset:+10.2f}"
                "    No matching events"
            )
            continue

        error = abs(
            measured - expected_offset
        )

        jitter = result["standard_deviation_ms"]

        match_rate = result["match_rate"] * 100

        print(
            f"{expected_offset:+10.2f}"
            f"{measured:+12.2f}"
            f"{error:12.2f}"
            f"{jitter:12.2f}"
            f"{match_rate:13.2f}%"
        )

    print("=" * 76)


if __name__ == "__main__":
    main()
