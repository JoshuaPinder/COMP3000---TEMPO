
import librosa
import numpy as np
import pytest
import soundfile as sf

from backend.audio_processing.audio_loader import AudioLoader
from backend.audio_processing.rhythm_analyser import RhythmAnalyser


@pytest.fixture
def test_recording(tmp_path):
    """Generate a controlled synthetic audio recording."""

    sample_rate = 44100
    duration = 15

    expected_onsets = np.arange(0.5, duration, 0.5)

    audio = librosa.clicks(
        times=expected_onsets,
        sr=sample_rate,
        length=duration * sample_rate
    )

    file_path = tmp_path / "test_metronome.wav"

    sf.write(file_path, audio, sample_rate)

    return {
        "file_path": file_path,
        "sample_rate": sample_rate,
        "duration": duration,
        "tempo": 120,
        "expected_onsets": expected_onsets
    }


def test_audio_loading(test_recording):
    loader = AudioLoader()

    result = loader.load_audio(
        test_recording["file_path"]
    )

    assert result["audio"].size > 0
    assert result["file_name"] == "test_metronome.wav"


def test_sample_rate(test_recording):
    loader = AudioLoader()

    result = loader.load_audio(
        test_recording["file_path"]
    )

    assert result["sample_rate"] == 44100


def test_audio_duration(test_recording):
    loader = AudioLoader()

    result = loader.load_audio(
        test_recording["file_path"]
    )

    assert result["duration"] == pytest.approx(15)


def test_missing_audio_file():
    loader = AudioLoader()

    with pytest.raises(FileNotFoundError):
        loader.load_audio("nonexistent.wav")


def test_unsupported_audio_format(tmp_path):
    loader = AudioLoader()

    file_path = tmp_path / "invalid.txt"
    file_path.write_text("Not an audio file")

    with pytest.raises(ValueError):
        loader.load_audio(file_path)


def test_tempo_estimation(test_recording):
    loader = AudioLoader()
    analyser = RhythmAnalyser(hop_length=256)

    audio_data = loader.load_audio(
        test_recording["file_path"]
    )

    result = analyser.analyse(
        audio_data["audio"],
        audio_data["sample_rate"]
    )

    assert result["tempo"] == pytest.approx(
        120, abs=3
    )


def test_onset_count(test_recording):
    loader = AudioLoader()
    analyser = RhythmAnalyser(hop_length=256)

    audio_data = loader.load_audio(
        test_recording["file_path"]
    )

    result = analyser.analyse(
        audio_data["audio"],
        audio_data["sample_rate"]
    )

    assert result["onset_count"] == 29


def test_onset_timing_accuracy(test_recording):
    loader = AudioLoader()
    analyser = RhythmAnalyser(hop_length=256)

    audio_data = loader.load_audio(
        test_recording["file_path"]
    )

    result = analyser.analyse(
        audio_data["audio"],
        audio_data["sample_rate"]
    )

    detected = result["onset_times"]
    expected = test_recording["expected_onsets"]

    assert len(detected) == len(expected)

    errors_ms = np.abs(detected - expected) * 1000

    assert np.mean(errors_ms) < 10
    assert np.max(errors_ms) < 20


def test_silent_audio():
    analyser = RhythmAnalyser(hop_length=256)

    audio = np.zeros(44100 * 5)

    result = analyser.analyse(audio, 44100)

    assert result["onset_count"] == 0
    assert result["beat_count"] == 0
