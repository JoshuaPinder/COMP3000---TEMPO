print("TEMPO is starting...")


from backend.audio_processing.audio_loader import AudioLoader
from backend.audio_processing.rhythm_analyser import RhythmAnalyser
from backend.audio_processing.visualiser import AudioVisualiser


def main():

    print("=" * 50)
    print("TEMPO - Musical Synchronisation Analysis")
    print("=" * 50)

    file_path = "data/raw/test.wav"

    loader = AudioLoader()
    analyser = RhythmAnalyser(hop_length=256)
    visualiser = AudioVisualiser()

    print("\nLoading audio recording...")

    audio_data = loader.load_audio(file_path)

    print(f"File: {audio_data['file_name']}")
    print(f"Sample rate: {audio_data['sample_rate']} Hz")
    print(f"Duration: {audio_data['duration']:.2f} seconds")
    print(f"Total samples: {audio_data['total_samples']}")

    print("\nAnalysing rhythmic characteristics...")

    rhythm_data = analyser.analyse(
        audio_data["audio"],
        audio_data["sample_rate"]
    )

    print("\n--- Analysis Results ---")
    print(f"Estimated tempo: {rhythm_data['tempo']:.2f} BPM")
    print(f"Detected onsets: {rhythm_data['onset_count']}")
    print(f"Detected beats: {rhythm_data['beat_count']}")

    print("\nGenerating visualisations...")

    visualiser.plot_rhythm(audio_data, rhythm_data)


if __name__ == "__main__":
    main()
