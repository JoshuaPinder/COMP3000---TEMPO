
import librosa
import numpy as np


class RhythmAnalyser:
    """
    Extracts rhythmic features from an audio recording.
    """

    def __init__(self, hop_length=256):
        self.hop_length = hop_length

    def analyse(self, audio, sample_rate):

        onset_envelope = librosa.onset.onset_strength(
            y=audio,
            sr=sample_rate,
            hop_length=self.hop_length
        )

        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_envelope,
            sr=sample_rate,
            hop_length=self.hop_length
        )

        onset_times = librosa.frames_to_time(
            onset_frames,
            sr=sample_rate,
            hop_length=self.hop_length
        )

        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_envelope,
            sr=sample_rate,
            hop_length=self.hop_length
        )

        beat_times = librosa.frames_to_time(
            beat_frames,
            sr=sample_rate,
            hop_length=self.hop_length
        )

        tempo = float(np.asarray(tempo).reshape(-1)[0])

        inter_onset_intervals = np.diff(onset_times)
        inter_beat_intervals = np.diff(beat_times)

        return {
            "tempo": tempo,
            "onset_times": onset_times,
            "beat_times": beat_times,
            "onset_envelope": onset_envelope,
            "onset_count": len(onset_times),
            "beat_count": len(beat_times),
            "inter_onset_intervals": inter_onset_intervals,
            "inter_beat_intervals": inter_beat_intervals
        }
