
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


SAMPLE_RATE = 44100
DURATION = 15
TEMPO = 120

OUTPUT_DIR = Path("data/synthetic/synchronisation")


def generate_track(onsets, output_path):

    audio = librosa.clicks(
        times=onsets,
        sr=SAMPLE_RATE,
        length=DURATION * SAMPLE_RATE
    )

    sf.write(output_path, audio, SAMPLE_RATE)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    beat_interval = 60 / TEMPO

    reference_onsets = np.arange(
        0.5,
        DURATION,
        beat_interval
    )

    generate_track(
        reference_onsets,
        OUTPUT_DIR / "reference.wav"
    )

    offsets_ms = [
        -100,
        -50,
        -25,
        -10,
        0,
        10,
        25,
        50,
        100
    ]

    for offset_ms in offsets_ms:

        target_onsets = (
            reference_onsets + offset_ms / 1000
        )

        output_path = (
            OUTPUT_DIR / f"target_{offset_ms:+d}ms.wav"
        )

        generate_track(
            target_onsets,
            output_path
        )

        print(
            f"Generated {output_path.name} "
            f"with offset {offset_ms:+d} ms"
        )

    # Generate reproducible timing variability.
    rng = np.random.default_rng(seed=42)

    random_offsets = rng.normal(
        loc=0,
        scale=20,
        size=len(reference_onsets)
    )

    variable_onsets = (
        reference_onsets + random_offsets / 1000
    )

    generate_track(
        variable_onsets,
        OUTPUT_DIR / "target_variable.wav"
    )

    np.savez(
        OUTPUT_DIR / "ground_truth.npz",
        reference_onsets=reference_onsets,
        variable_offsets_ms=random_offsets
    )

    print("\nSynthetic dataset generation complete.")


if __name__ == "__main__":
    main()
