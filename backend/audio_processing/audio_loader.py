
from pathlib import Path

import librosa
import numpy as np


class AudioLoader:
    """
    Handles the loading and validation of audio recordings
    for the TEMPO analysis pipeline.
    """

    SUPPORTED_FORMATS = {".wav", ".mp3", ".flac", ".ogg"}

    def __init__(self, target_sample_rate=None):
        self.target_sample_rate = target_sample_rate

    def load_audio(self, file_path):
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {path}"
            )

        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported audio format: {path.suffix}"
            )

        audio, sample_rate = librosa.load(
            path,
            sr=self.target_sample_rate,
            mono=True
        )

        if audio.size == 0:
            raise ValueError("Audio recording is empty.")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid samples.")

        duration = librosa.get_duration(
            y=audio,
            sr=sample_rate
        )

        return {
            "file_name": path.name,
            "audio": audio,
            "sample_rate": sample_rate,
            "duration": duration,
            "total_samples": len(audio)
        }
