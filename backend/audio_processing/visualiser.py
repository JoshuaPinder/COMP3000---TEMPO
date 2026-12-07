
import librosa.display
import matplotlib.pyplot as plt


class AudioVisualiser:
    """
    Generates visual representations of rhythmic audio data.
    """

    def plot_rhythm(self, audio_data, rhythm_data):

        audio = audio_data["audio"]
        sample_rate = audio_data["sample_rate"]

        fig, axes = plt.subplots(
            3,
            1,
            figsize=(15, 10),
            sharex=True
        )

        # Audio waveform
        librosa.display.waveshow(
            audio,
            sr=sample_rate,
            ax=axes[0],
            color="seagreen"
        )

        axes[0].set_title("Audio Waveform")
        axes[0].set_ylabel("Amplitude")

        # Detected onsets
        librosa.display.waveshow(
            audio,
            sr=sample_rate,
            ax=axes[1],
            alpha=0.35
        )

        axes[1].vlines(
            rhythm_data["onset_times"],
            -1,
            1,
            color="orange",
            label="Detected Onsets"
        )

        axes[1].set_title("Musical Onset Detection")
        axes[1].legend()

        # Estimated beats
        librosa.display.waveshow(
            audio,
            sr=sample_rate,
            ax=axes[2],
            alpha=0.35
        )

        axes[2].vlines(
            rhythm_data["beat_times"],
            -1,
            1,
            color="royalblue",
            linestyle="--",
            label="Estimated Beats"
        )

        axes[2].set_title("Beat Tracking")
        axes[2].set_xlabel("Time (seconds)")
        axes[2].legend()

        fig.suptitle(
            "TEMPO - Rhythmic Audio Analysis",
            fontsize=18,
            fontweight="bold"
        )

        plt.tight_layout()
        plt.show()
