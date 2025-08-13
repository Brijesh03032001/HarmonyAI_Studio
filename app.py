import streamlit as st
import numpy as np
import tensorflow as tf
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from utils.audio_processor import AudioProcessor
from utils.midi_generator import MidiGenerator
from models.melody_model import MelodyModel
from models.harmony_model import HarmonyModel
from models.rhythm_model import RhythmModel
import tempfile
import os

# Configure page
st.set_page_config(page_title="Neural Music Generator", page_icon="🎵", layout="wide")


def main():
    st.title("🎵 Neural Music Generator")
    st.markdown("Generate music using neural networks")

    # Sidebar for model selection and parameters
    with st.sidebar:
        st.header("Generation Parameters")

        # Model selection
        model_type = st.selectbox(
            "Select Model",
            [
                "Melody Generator",
                "Harmony Generator",
                "Rhythm Generator",
                "Full Composition",
            ],
        )

        # Generation parameters
        sequence_length = st.slider("Sequence Length", 16, 128, 64)
        temperature = st.slider("Temperature (Creativity)", 0.1, 2.0, 1.0)
        tempo = st.slider("Tempo (BPM)", 60, 180, 120)

        # Key and scale selection
        key = st.selectbox(
            "Key", ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        )
        scale = st.selectbox(
            "Scale", ["Major", "Minor", "Dorian", "Mixolydian", "Pentatonic"]
        )

        # Audio synthesis parameters
        instrument = st.selectbox(
            "Instrument", ["Piano", "Guitar", "Violin", "Flute", "Synthesizer"]
        )

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("Music Generation")

        if st.button("🎼 Generate Music", type="primary"):
            with st.spinner("Generating music..."):
                try:
                    # Initialize components
                    audio_processor = AudioProcessor()
                    midi_generator = MidiGenerator()

                    # Generate based on selected model
                    if model_type == "Melody Generator":
                        melody_model = MelodyModel()
                        sequence = melody_model.generate(
                            length=sequence_length,
                            temperature=temperature,
                            key=key,
                            scale=scale,
                        )
                        midi_data = midi_generator.sequence_to_midi(sequence, tempo)

                    elif model_type == "Harmony Generator":
                        harmony_model = HarmonyModel()
                        chord_progression = harmony_model.generate(
                            length=sequence_length // 4, key=key, scale=scale
                        )
                        midi_data = midi_generator.chords_to_midi(
                            chord_progression, tempo
                        )

                    elif model_type == "Rhythm Generator":
                        rhythm_model = RhythmModel()
                        rhythm_pattern = rhythm_model.generate(
                            length=sequence_length, complexity=temperature
                        )
                        midi_data = midi_generator.rhythm_to_midi(rhythm_pattern, tempo)

                    else:  # Full Composition
                        melody_model = MelodyModel()
                        harmony_model = HarmonyModel()
                        rhythm_model = RhythmModel()

                        melody = melody_model.generate(
                            sequence_length, temperature, key, scale
                        )
                        harmony = harmony_model.generate(
                            sequence_length // 4, key, scale
                        )
                        rhythm = rhythm_model.generate(sequence_length, temperature)

                        midi_data = midi_generator.compose_full_track(
                            melody, harmony, rhythm, tempo
                        )

                    # Convert MIDI to audio
                    audio_data = audio_processor.midi_to_audio(midi_data, instrument)

                    # Store in session state
                    st.session_state.generated_midi = midi_data
                    st.session_state.generated_audio = audio_data
                    st.session_state.generation_params = {
                        "model_type": model_type,
                        "sequence_length": sequence_length,
                        "temperature": temperature,
                        "tempo": tempo,
                        "key": key,
                        "scale": scale,
                        "instrument": instrument,
                    }

                    st.success("Music generated successfully!")

                except Exception as e:
                    st.error(f"Error generating music: {str(e)}")

        # Display generated music
        if "generated_audio" in st.session_state:
            st.header("Generated Music")

            # Audio player
            audio_data = st.session_state.generated_audio
            st.audio(audio_data, format="audio/wav", sample_rate=44100)

            # Visualization
            st.subheader("Waveform Visualization")
            fig, ax = plt.subplots(figsize=(12, 4))
            time_axis = np.linspace(0, len(audio_data) / 44100, len(audio_data))
            ax.plot(time_axis, audio_data)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude")
            ax.set_title("Generated Audio Waveform")
            st.pyplot(fig)

            # Spectrogram
            st.subheader("Spectrogram")
            D = librosa.amplitude_to_db(np.abs(librosa.stft(audio_data)), ref=np.max)
            fig, ax = plt.subplots(figsize=(12, 6))
            librosa.display.specshow(D, y_axis="hz", x_axis="time", ax=ax)
            ax.set_title("Spectrogram")
            st.pyplot(fig)

    with col2:
        st.header("Generation Info")

        if "generation_params" in st.session_state:
            params = st.session_state.generation_params
            st.write("**Generated with:**")
            for key, value in params.items():
                st.write(f"- **{key.replace('_', ' ').title()}:** {value}")

        # Download options
        if (
            "generated_midi" in st.session_state
            and "generated_audio" in st.session_state
        ):
            st.header("Download")

            # Download MIDI
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as tmp_midi:
                st.session_state.generated_midi.save(tmp_midi.name)
                with open(tmp_midi.name, "rb") as f:
                    st.download_button(
                        label="📄 Download MIDI",
                        data=f.read(),
                        file_name="generated_music.mid",
                        mime="audio/midi",
                    )
                os.unlink(tmp_midi.name)

            # Download Audio
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
                sf.write(tmp_audio.name, st.session_state.generated_audio, 44100)
                with open(tmp_audio.name, "rb") as f:
                    st.download_button(
                        label="🎵 Download Audio",
                        data=f.read(),
                        file_name="generated_music.wav",
                        mime="audio/wav",
                    )
                os.unlink(tmp_audio.name)

        # Model information
        st.header("Model Info")
        st.markdown("""
        **Neural Network Models:**
        - **Melody**: LSTM-based sequence generation
        - **Harmony**: Transformer for chord progressions  
        - **Rhythm**: CNN for pattern recognition
        - **Synthesis**: WaveNet-inspired audio generation
        
        **Training Data:**
        - Classical compositions
        - Jazz standards
        - Popular music
        - Folk melodies
        """)


if __name__ == "__main__":
    main()
