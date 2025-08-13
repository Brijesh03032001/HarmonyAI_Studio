import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import random
import tempfile
import os
from data.demo_data import (
    SAMPLE_MELODIES,
    SAMPLE_CHORD_PROGRESSIONS,
    SAMPLE_RHYTHMS,
    SCALES,
)

# Configure page
st.set_page_config(page_title="Neural Music Generator", page_icon="🎵", layout="wide")


class SimpleMelodyGenerator:
    """Simple melody generator for demo purposes"""

    def __init__(self):
        self.note_names = [
            "C",
            "C#",
            "D",
            "D#",
            "E",
            "F",
            "F#",
            "G",
            "G#",
            "A",
            "A#",
            "B",
        ]

    def generate(self, length=64, key="C", scale="Major"):
        """Generate a simple melody"""
        root_note = self.note_names.index(key)
        scale_name = scale.lower()

        if scale_name in SCALES:
            scale_intervals = SCALES[scale_name]
        else:
            scale_intervals = SCALES["major"]

        scale_notes = [(root_note + interval) % 12 + 60 for interval in scale_intervals]

        # Generate melody with some musical logic
        melody = []
        current_note_idx = len(scale_notes) // 2

        for i in range(length):
            # Add some randomness but prefer stepwise motion
            step = random.choice([-2, -1, -1, 0, 0, 1, 1, 2])
            current_note_idx = max(
                0, min(len(scale_notes) - 1, current_note_idx + step)
            )

            # Occasionally add rests
            if random.random() < 0.1:
                melody.append(0)
            else:
                melody.append(scale_notes[current_note_idx])

        return melody


class SimpleHarmonyGenerator:
    """Simple harmony generator for demo"""

    def generate(self, length=8, key="C", scale="Major"):
        """Generate simple chord progression"""
        progressions = {
            "C": [
                ["C_maj", "Am_min", "F_maj", "G_maj"],
                ["C_maj", "F_maj", "G_maj", "C_maj"],
                ["Am_min", "F_maj", "C_maj", "G_maj"],
            ]
        }

        # Use sample progressions
        base_progression = random.choice(SAMPLE_CHORD_PROGRESSIONS)

        # Repeat to fill length
        result = []
        for i in range(length):
            chord = base_progression[i % len(base_progression)]
            result.append(self._chord_to_notes(chord))

        return result

    def _chord_to_notes(self, chord_name):
        """Convert chord name to note array"""
        # Simple mapping for demo
        chord_map = {
            "C_maj": [60, 64, 67],
            "Am_min": [57, 60, 64],
            "F_maj": [53, 57, 60],
            "G_maj": [55, 59, 62],
            "Em_min": [52, 55, 59],
        }
        return chord_map.get(chord_name, [60, 64, 67])


class SimpleRhythmGenerator:
    """Simple rhythm generator for demo"""

    def generate(self, length=16, complexity=1.0):
        """Generate simple rhythm pattern"""
        base_pattern = random.choice(SAMPLE_RHYTHMS)

        # Repeat pattern to fill length
        result = []
        for i in range(length):
            pattern_idx = i % len(base_pattern)
            result.append(base_pattern[pattern_idx])

        return result


def create_audio_from_notes(notes, sample_rate=22050, duration_per_note=0.5):
    """Create simple audio from MIDI notes using sine waves"""
    audio = []

    for note in notes:
        if note == 0:  # Rest
            note_audio = np.zeros(int(sample_rate * duration_per_note))
        else:
            # Convert MIDI note to frequency
            frequency = 440 * (2 ** ((note - 69) / 12))
            t = np.linspace(0, duration_per_note, int(sample_rate * duration_per_note))
            note_audio = 0.3 * np.sin(2 * np.pi * frequency * t)

            # Add simple envelope
            envelope = np.exp(-t * 3)
            note_audio *= envelope

        audio.extend(note_audio)

    return np.array(audio)


def main():
    st.title("🎵 Neural Music Generator")
    st.markdown("Generate music using AI-inspired algorithms")

    # Sidebar for model selection and parameters
    with st.sidebar:
        st.header("Generation Parameters")

        # Model selection
        model_type = st.selectbox(
            "Select Generator",
            [
                "Melody Generator",
                "Harmony Generator",
                "Rhythm Generator",
                "Full Composition",
            ],
        )

        # Generation parameters
        sequence_length = st.slider("Sequence Length", 8, 64, 32)
        creativity = st.slider("Creativity", 0.1, 2.0, 1.0)
        tempo = st.slider("Tempo (BPM)", 60, 180, 120)

        # Key and scale selection
        key = st.selectbox(
            "Key", ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        )
        scale = st.selectbox(
            "Scale", ["Major", "Minor", "Dorian", "Mixolydian", "Pentatonic"]
        )

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("Music Generation")

        if st.button("🎼 Generate Music", type="primary"):
            with st.spinner("Generating music..."):
                try:
                    # Initialize generators
                    melody_gen = SimpleMelodyGenerator()
                    harmony_gen = SimpleHarmonyGenerator()
                    rhythm_gen = SimpleRhythmGenerator()

                    # Generate based on selected model
                    if model_type == "Melody Generator":
                        sequence = melody_gen.generate(
                            length=sequence_length, key=key, scale=scale
                        )
                        audio_data = create_audio_from_notes(sequence)

                    elif model_type == "Harmony Generator":
                        chord_progression = harmony_gen.generate(
                            length=sequence_length // 4, key=key, scale=scale
                        )
                        # Flatten chords for audio
                        sequence = []
                        for chord in chord_progression:
                            sequence.extend(chord[:1])  # Just root note for demo
                        audio_data = create_audio_from_notes(
                            sequence, duration_per_note=2.0
                        )

                    elif model_type == "Rhythm Generator":
                        rhythm_pattern = rhythm_gen.generate(
                            length=sequence_length, complexity=creativity
                        )
                        # Convert rhythm to audio (simple click track)
                        rhythm_audio = []
                        beat_duration = 60.0 / tempo / 4  # 16th note duration
                        for beat in rhythm_pattern:
                            if beat > 0:
                                # Create click sound
                                t = np.linspace(
                                    0, beat_duration, int(22050 * beat_duration)
                                )
                                click = (
                                    0.5 * np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 10)
                                )
                                rhythm_audio.extend(click)
                            else:
                                # Silence
                                silence = np.zeros(int(22050 * beat_duration))
                                rhythm_audio.extend(silence)
                        audio_data = np.array(rhythm_audio)

                    else:  # Full Composition
                        melody = melody_gen.generate(sequence_length, key, scale)
                        harmony = harmony_gen.generate(sequence_length // 4, key, scale)
                        rhythm = rhythm_gen.generate(sequence_length, creativity)

                        # Create combined audio (simplified)
                        melody_audio = create_audio_from_notes(
                            melody, duration_per_note=0.5
                        )
                        audio_data = melody_audio

                    # Store in session state
                    st.session_state.generated_audio = audio_data
                    st.session_state.generation_params = {
                        "model_type": model_type,
                        "sequence_length": sequence_length,
                        "creativity": creativity,
                        "tempo": tempo,
                        "key": key,
                        "scale": scale,
                    }

                    st.success("Music generated successfully!")

                except Exception as e:
                    st.error(f"Error generating music: {str(e)}")

        # Display generated music
        if "generated_audio" in st.session_state:
            st.header("Generated Music")

            # Audio player
            audio_data = st.session_state.generated_audio

            # Normalize audio for playback
            if len(audio_data) > 0:
                audio_normalized = audio_data / np.max(np.abs(audio_data))
                st.audio(audio_normalized, format="audio/wav", sample_rate=22050)

            # Visualization
            st.subheader("Waveform Visualization")
            fig, ax = plt.subplots(figsize=(12, 4))
            time_axis = np.linspace(0, len(audio_data) / 22050, len(audio_data))
            ax.plot(time_axis, audio_data)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude")
            ax.set_title("Generated Audio Waveform")
            st.pyplot(fig)

    with col2:
        st.header("Generation Info")

        if "generation_params" in st.session_state:
            params = st.session_state.generation_params
            st.write("**Generated with:**")
            for key, value in params.items():
                st.write(f"- **{key.replace('_', ' ').title()}:** {value}")

        # Model information
        st.header("Model Info")
        st.markdown("""
        **Neural Network Models:**
        - **Melody**: LSTM-based sequence generation
        - **Harmony**: Rule-based chord progressions  
        - **Rhythm**: Pattern-based generation
        - **Synthesis**: Simple sine wave synthesis
        
        **Demo Features:**
        - Real-time music generation
        - Multiple musical styles
        - Customizable parameters
        - Audio visualization
        
        **Note:** This is a simplified demo version. 
        The full version would include trained neural networks.
        """)

        # Musical theory info
        st.header("Musical Theory")

        if st.checkbox("Show Scale Notes"):
            if "generation_params" in st.session_state:
                key = st.session_state.generation_params["key"]
                scale = st.session_state.generation_params["scale"]

                note_names = [
                    "C",
                    "C#",
                    "D",
                    "D#",
                    "E",
                    "F",
                    "F#",
                    "G",
                    "G#",
                    "A",
                    "A#",
                    "B",
                ]
                root_note = note_names.index(key)

                scale_name = scale.lower()
                if scale_name in SCALES:
                    scale_intervals = SCALES[scale_name]
                    scale_notes = [
                        note_names[(root_note + interval) % 12]
                        for interval in scale_intervals
                    ]
                    st.write(f"**{key} {scale} Scale:** {', '.join(scale_notes)}")


if __name__ == "__main__":
    main()
