import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

# Suppress TensorFlow warnings and threading issues
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
warnings.filterwarnings("ignore")

# Safe imports with fallback
try:
    from utils.model_trainer import trainer
    from utils.midi_exporter import midi_exporter
    from utils.advanced_synthesizer import advanced_synthesizer
    from models.advanced_melody_model import AdvancedMelodyModel
    from models.melody_model import MelodyModel
    from models.harmony_model import HarmonyModel
    from models.rhythm_model import RhythmModel

    ADVANCED_FEATURES_AVAILABLE = True
except ImportError as e:
    st.error(f"Advanced features not available: {e}")
    ADVANCED_FEATURES_AVAILABLE = False

from data.demo_data import SCALES

# Configure page
st.set_page_config(
    page_title="🎵 Advanced Neural Music Generator",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .feature-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""",
    unsafe_allow_html=True,
)


class AdvancedMusicApp:
    """Enhanced music generation application with advanced features"""

    def __init__(self):
        self.available_models = {
            "Advanced Transformer": AdvancedMelodyModel,
            "LSTM Melody": MelodyModel,
            "Harmony Generator": HarmonyModel,
            "Rhythm Generator": RhythmModel,
        }

        # Initialize session state
        if "current_models" not in st.session_state:
            st.session_state.current_models = {}
        if "generation_history" not in st.session_state:
            st.session_state.generation_history = []
        if "custom_instruments" not in st.session_state:
            st.session_state.custom_instruments = {}

    def run(self):
        """Main application runner"""
        # Header
        st.markdown(
            '<h1 class="main-header">🎵 Advanced Neural Music Generator</h1>',
            unsafe_allow_html=True,
        )

        # Navigation
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "🎼 Generate Music",
                "🧠 Train Models",
                "🎛️ Synthesis Studio",
                "📁 MIDI Export",
                "📊 Analytics",
            ]
        )

        with tab1:
            self.show_generation_interface()

        with tab2:
            trainer.show_training_interface()

        with tab3:
            advanced_synthesizer.show_synthesis_interface()

        with tab4:
            self.show_midi_export_interface()

        with tab5:
            self.show_analytics_interface()

    def show_generation_interface(self):
        """Enhanced music generation interface"""
        st.header("🎼 Advanced Music Generation")

        # Model loading section
        with st.expander("🤖 Model Configuration", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                melody_model_type = st.selectbox(
                    "Melody Model",
                    ["Advanced Transformer", "LSTM Melody", "Rule-based"],
                    help="Choose the neural network model for melody generation",
                )

                harmony_model_type = st.selectbox(
                    "Harmony Model",
                    ["Harmony Generator", "Rule-based"],
                    help="Choose the model for chord progression generation",
                )

            with col2:
                rhythm_model_type = st.selectbox(
                    "Rhythm Model",
                    ["Rhythm Generator", "Pattern-based"],
                    help="Choose the model for rhythm pattern generation",
                )

                use_pretrained = st.checkbox(
                    "Use Pre-trained Models",
                    help="Load previously trained models if available",
                )

        # Generation parameters
        st.subheader("🎚️ Generation Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Musical Parameters**")
            sequence_length = st.slider("Sequence Length", 16, 256, 64)
            tempo = st.slider("Tempo (BPM)", 60, 200, 120)
            key = st.selectbox(
                "Key", ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
            )
            scale = st.selectbox("Scale", list(SCALES.keys()).title())

        with col2:
            st.markdown("**AI Parameters**")
            creativity = st.slider(
                "Creativity", 0.1, 3.0, 1.0, help="Higher values = more unpredictable"
            )
            coherence = st.slider(
                "Musical Coherence", 0.1, 1.0, 0.7, help="How well parts fit together"
            )
            complexity = st.slider(
                "Complexity", 0.1, 2.0, 1.0, help="Rhythmic and harmonic complexity"
            )

        with col3:
            st.markdown("**Composition Structure**")
            num_sections = st.slider("Number of Sections", 1, 8, 4)
            variation_strength = st.slider("Variation Between Sections", 0.0, 1.0, 0.3)
            use_intro_outro = st.checkbox("Add Intro/Outro", value=True)

        # Advanced options
        with st.expander("🔧 Advanced Options"):
            col1, col2 = st.columns(2)

            with col1:
                melody_instrument = st.selectbox(
                    "Melody Instrument",
                    list(advanced_synthesizer.instrument_presets.keys()),
                )
                harmony_instrument = st.selectbox(
                    "Harmony Instrument",
                    list(advanced_synthesizer.instrument_presets.keys()),
                    index=1,
                )

            with col2:
                drum_kit = st.selectbox(
                    "Drum Kit", list(midi_exporter.drum_kits.keys())
                )
                apply_humanization = st.checkbox(
                    "Humanize Timing", value=True, help="Add slight timing variations"
                )

        # Generate button
        if st.button(
            "🚀 Generate Advanced Composition", type="primary", use_container_width=True
        ):
            self.generate_advanced_composition(
                melody_model_type,
                harmony_model_type,
                rhythm_model_type,
                sequence_length,
                tempo,
                key,
                scale,
                creativity,
                coherence,
                complexity,
                num_sections,
                variation_strength,
                use_intro_outro,
                melody_instrument,
                harmony_instrument,
                drum_kit,
                apply_humanization,
                use_pretrained,
            )

        # Display generated music
        self.display_generated_music()

    def generate_advanced_composition(
        self,
        melody_model_type,
        harmony_model_type,
        rhythm_model_type,
        sequence_length,
        tempo,
        key,
        scale,
        creativity,
        coherence,
        complexity,
        num_sections,
        variation_strength,
        use_intro_outro,
        melody_instrument,
        harmony_instrument,
        drum_kit,
        apply_humanization,
        use_pretrained,
    ):
        """Generate an advanced musical composition"""

        with st.spinner("🎵 Generating advanced composition..."):
            try:
                # Initialize models
                models = self.initialize_models(
                    melody_model_type,
                    harmony_model_type,
                    rhythm_model_type,
                    use_pretrained,
                )

                # Generate composition structure
                composition = {
                    "sections": [],
                    "metadata": {
                        "tempo": tempo,
                        "key": key,
                        "scale": scale,
                        "total_length": sequence_length * num_sections,
                        "instruments": {
                            "melody": melody_instrument,
                            "harmony": harmony_instrument,
                            "drums": drum_kit,
                        },
                    },
                }

                # Generate each section
                for section_idx in range(num_sections):
                    section_name = f"Section_{section_idx + 1}"

                    # Adjust parameters for variation
                    section_creativity = creativity + (
                        variation_strength * (np.random.random() - 0.5)
                    )
                    section_length = sequence_length + int(
                        variation_strength * 16 * (np.random.random() - 0.5)
                    )

                    # Generate melody
                    if melody_model_type in models:
                        melody = self.generate_melody_with_model(
                            models[melody_model_type],
                            section_length,
                            section_creativity,
                            key,
                            scale,
                        )
                    else:
                        melody = self.generate_rule_based_melody(
                            section_length, key, scale, section_creativity
                        )

                    # Generate harmony
                    if harmony_model_type in models:
                        harmony = self.generate_harmony_with_model(
                            models[harmony_model_type], section_length // 4, key, scale
                        )
                    else:
                        harmony = self.generate_rule_based_harmony(
                            section_length // 4, key, scale
                        )

                    # Generate rhythm
                    if rhythm_model_type in models:
                        rhythm = self.generate_rhythm_with_model(
                            models[rhythm_model_type], section_length, complexity
                        )
                    else:
                        rhythm = self.generate_pattern_based_rhythm(
                            section_length, complexity
                        )

                    # Apply humanization
                    if apply_humanization:
                        melody = self.humanize_sequence(melody, "melody")
                        harmony = self.humanize_sequence(harmony, "harmony")
                        rhythm = self.humanize_sequence(rhythm, "rhythm")

                    composition["sections"].append(
                        {
                            "name": section_name,
                            "melody": melody,
                            "harmony": harmony,
                            "rhythm": rhythm,
                            "length": len(melody),
                        }
                    )

                # Add intro/outro if requested
                if use_intro_outro:
                    composition = self.add_intro_outro(composition, models)

                # Synthesize audio
                full_audio = self.synthesize_full_composition(composition)

                # Create MIDI
                midi_data = self.create_composition_midi(composition)

                # Store results
                st.session_state.generated_composition = composition
                st.session_state.generated_audio = full_audio
                st.session_state.generated_midi = midi_data

                # Add to history
                st.session_state.generation_history.append(
                    {
                        "timestamp": str(np.datetime64("now")),
                        "parameters": {
                            "melody_model": melody_model_type,
                            "harmony_model": harmony_model_type,
                            "rhythm_model": rhythm_model_type,
                            "tempo": tempo,
                            "key": key,
                            "scale": scale,
                            "sections": num_sections,
                        },
                        "composition": composition,
                    }
                )

                st.success("✅ Advanced composition generated successfully!")

            except Exception as e:
                st.error(f"❌ Generation failed: {str(e)}")
                import traceback

                st.error(traceback.format_exc())

    def initialize_models(self, melody_type, harmony_type, rhythm_type, use_pretrained):
        """Initialize the selected models"""
        models = {}

        # Load melody model
        if melody_type in self.available_models:
            models[melody_type] = self.available_models[melody_type]()
            if use_pretrained:
                # Try to load pre-trained weights
                model_path = f"trained_models/{melody_type.lower().replace(' ', '_')}"
                if os.path.exists(model_path + "_config.pkl"):
                    models[melody_type].load_model(model_path)

        # Load harmony model
        if harmony_type in self.available_models:
            models[harmony_type] = self.available_models[harmony_type]()
            if use_pretrained:
                model_path = f"trained_models/{harmony_type.lower().replace(' ', '_')}"
                if os.path.exists(model_path + "_config.pkl"):
                    models[harmony_type].load_model(model_path)

        # Load rhythm model
        if rhythm_type in self.available_models:
            models[rhythm_type] = self.available_models[rhythm_type]()
            if use_pretrained:
                model_path = f"trained_models/{rhythm_type.lower().replace(' ', '_')}"
                if os.path.exists(model_path + "_config.pkl"):
                    models[rhythm_type].load_model(model_path)

        return models

    def generate_melody_with_model(self, model, length, creativity, key, scale):
        """Generate melody using AI model"""
        if hasattr(model, "generate_advanced"):
            return model.generate_advanced(
                length=length, temperature=creativity, key=key, scale=scale
            )
        elif hasattr(model, "generate"):
            return model.generate(
                length=length, temperature=creativity, key=key, scale=scale
            )
        else:
            return self.generate_rule_based_melody(length, key, scale, creativity)

    def generate_harmony_with_model(self, model, length, key, scale):
        """Generate harmony using AI model"""
        if hasattr(model, "generate"):
            return model.generate(length=length, key=key, scale=scale)
        else:
            return self.generate_rule_based_harmony(length, key, scale)

    def generate_rhythm_with_model(self, model, length, complexity):
        """Generate rhythm using AI model"""
        if hasattr(model, "generate"):
            return model.generate(length=length, complexity=complexity)
        else:
            return self.generate_pattern_based_rhythm(length, complexity)

    def generate_rule_based_melody(self, length, key, scale, creativity):
        """Fallback rule-based melody generation"""
        # Implementation would go here - simplified for now
        return [60 + i % 8 for i in range(length)]

    def generate_rule_based_harmony(self, length, key, scale):
        """Fallback rule-based harmony generation"""
        # Implementation would go here - simplified for now
        return [[60, 64, 67] for _ in range(length)]

    def generate_pattern_based_rhythm(self, length, complexity):
        """Fallback pattern-based rhythm generation"""
        # Implementation would go here - simplified for now
        base_pattern = [1, 0, 3, 0, 2, 0, 3, 0] * (length // 8 + 1)
        return base_pattern[:length]

    def humanize_sequence(self, sequence, sequence_type):
        """Add human-like variations to a sequence"""
        # Add subtle timing and velocity variations
        humanized = []
        for item in sequence:
            if isinstance(item, dict):
                humanized_item = item.copy()
                # Add timing variation (±5%)
                if "duration" in humanized_item:
                    variation = np.random.uniform(0.95, 1.05)
                    humanized_item["duration"] *= variation
                # Add velocity variation (±10%)
                if "velocity" in humanized_item:
                    variation = np.random.uniform(0.9, 1.1)
                    humanized_item["velocity"] = int(
                        humanized_item["velocity"] * variation
                    )
                humanized.append(humanized_item)
            else:
                humanized.append(item)
        return humanized

    def add_intro_outro(self, composition, models):
        """Add intro and outro sections"""
        # Simplified implementation
        intro_section = {
            "name": "Intro",
            "melody": composition["sections"][0]["melody"][:16],
            "harmony": composition["sections"][0]["harmony"][:4],
            "rhythm": composition["sections"][0]["rhythm"][:16],
            "length": 16,
        }

        outro_section = {
            "name": "Outro",
            "melody": composition["sections"][-1]["melody"][-16:],
            "harmony": composition["sections"][-1]["harmony"][-4:],
            "rhythm": composition["sections"][-1]["rhythm"][-16:],
            "length": 16,
        }

        composition["sections"].insert(0, intro_section)
        composition["sections"].append(outro_section)

        return composition

    def synthesize_full_composition(self, composition):
        """Synthesize the full composition to audio"""
        audio_segments = []

        for section in composition["sections"]:
            # Synthesize melody
            melody_audio = advanced_synthesizer.synthesize_sequence(
                section["melody"],
                composition["metadata"]["instruments"]["melody"],
                composition["metadata"]["tempo"],
            )

            # Synthesize harmony (simplified - would mix multiple tracks)
            harmony_audio = advanced_synthesizer.synthesize_sequence(
                [chord[0] for chord in section["harmony"]]
                if section["harmony"]
                else [],
                composition["metadata"]["instruments"]["harmony"],
                composition["metadata"]["tempo"],
            )

            # Mix tracks (simplified)
            max_length = max(len(melody_audio), len(harmony_audio))
            mixed_audio = np.zeros(max_length)

            if len(melody_audio) > 0:
                mixed_audio[: len(melody_audio)] += 0.6 * melody_audio
            if len(harmony_audio) > 0:
                mixed_audio[: len(harmony_audio)] += 0.4 * harmony_audio[:max_length]

            audio_segments.append(mixed_audio)

        return np.concatenate(audio_segments) if audio_segments else np.array([])

    def create_composition_midi(self, composition):
        """Create MIDI file from composition"""
        # Combine all sections
        full_melody = []
        full_harmony = []
        full_rhythm = []

        for section in composition["sections"]:
            full_melody.extend(section["melody"])
            full_harmony.extend(section["harmony"])
            full_rhythm.extend(section["rhythm"])

        return midi_exporter.create_advanced_midi(
            melody=full_melody,
            harmony=full_harmony,
            rhythm=full_rhythm,
            melody_instrument=composition["metadata"]["instruments"]["melody"],
            harmony_instrument=composition["metadata"]["instruments"]["harmony"],
            drum_kit=composition["metadata"]["instruments"]["drums"],
            tempo=composition["metadata"]["tempo"],
            title="Generated Composition",
        )

    def display_generated_music(self):
        """Display the generated music with enhanced features"""
        if "generated_audio" in st.session_state:
            st.header("🎵 Generated Composition")

            # Audio player
            audio_data = st.session_state.generated_audio
            if len(audio_data) > 0:
                # Normalize audio
                audio_normalized = audio_data / np.max(np.abs(audio_data))
                st.audio(audio_normalized, format="audio/wav", sample_rate=44100)

            # Composition structure
            if "generated_composition" in st.session_state:
                composition = st.session_state.generated_composition

                st.subheader("📋 Composition Structure")
                for i, section in enumerate(composition["sections"]):
                    with st.expander(
                        f"🎼 {section['name']} ({section['length']} notes)"
                    ):
                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.write("**Melody Preview:**")
                            melody_preview = section["melody"][:10]
                            st.write(melody_preview)

                        with col2:
                            st.write("**Harmony Preview:**")
                            harmony_preview = (
                                section["harmony"][:3] if section["harmony"] else []
                            )
                            st.write(harmony_preview)

                        with col3:
                            st.write("**Rhythm Preview:**")
                            rhythm_preview = section["rhythm"][:16]
                            st.write(rhythm_preview)

            # Visualization
            self.show_advanced_visualization(audio_data)

    def show_advanced_visualization(self, audio_data):
        """Show advanced audio visualization"""
        if len(audio_data) == 0:
            return

        st.subheader("📊 Audio Analysis")

        col1, col2 = st.columns(2)

        with col1:
            # Waveform
            fig, ax = plt.subplots(figsize=(10, 4))
            time_axis = np.linspace(0, len(audio_data) / 44100, len(audio_data))
            ax.plot(time_axis, audio_data)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude")
            ax.set_title("Waveform")
            st.pyplot(fig)

        with col2:
            # Frequency spectrum
            fig, ax = plt.subplots(figsize=(10, 4))
            freqs = np.fft.fftfreq(len(audio_data), 1 / 44100)
            magnitude = np.abs(np.fft.fft(audio_data))

            # Plot only positive frequencies up to 4000 Hz
            positive_freqs = freqs[: len(freqs) // 2]
            positive_magnitude = magnitude[: len(magnitude) // 2]
            mask = positive_freqs <= 4000

            ax.plot(positive_freqs[mask], positive_magnitude[mask])
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Magnitude")
            ax.set_title("Frequency Spectrum")
            st.pyplot(fig)

    def show_midi_export_interface(self):
        """MIDI export interface"""
        st.header("📁 MIDI Export & Management")

        if "generated_midi" in st.session_state:
            midi_data = st.session_state.generated_midi

            # MIDI information
            midi_exporter.show_midi_info(midi_data)

            # Export options
            st.subheader("💾 Export Options")

            col1, col2 = st.columns(2)

            with col1:
                filename = st.text_input("Filename", "my_composition.mid")
                if st.button("📥 Download MIDI"):
                    midi_exporter.create_download_link(midi_data, filename)

            with col2:
                if st.button("📊 Analyze Complexity"):
                    analysis = midi_exporter.analyze_midi_complexity(midi_data)
                    if analysis:
                        st.json(analysis)

        else:
            st.info("Generate music first to export MIDI files")

    def show_analytics_interface(self):
        """Analytics and insights interface"""
        st.header("📊 Music Analytics & Insights")

        if st.session_state.generation_history:
            st.subheader("🔍 Generation History")

            # Create summary statistics
            history_df = []
            for entry in st.session_state.generation_history:
                history_df.append(
                    {
                        "Timestamp": entry["timestamp"],
                        "Melody Model": entry["parameters"]["melody_model"],
                        "Tempo": entry["parameters"]["tempo"],
                        "Key": entry["parameters"]["key"],
                        "Scale": entry["parameters"]["scale"],
                        "Sections": entry["parameters"]["sections"],
                    }
                )

            import pandas as pd

            df = pd.DataFrame(history_df)
            st.dataframe(df, use_container_width=True)

            # Analytics charts
            col1, col2 = st.columns(2)

            with col1:
                if len(df) > 0:
                    tempo_dist = df["Tempo"].value_counts()
                    fig, ax = plt.subplots()
                    tempo_dist.plot(kind="bar", ax=ax)
                    ax.set_title("Tempo Distribution")
                    ax.set_xlabel("Tempo (BPM)")
                    ax.set_ylabel("Count")
                    st.pyplot(fig)

            with col2:
                if len(df) > 0:
                    key_dist = df["Key"].value_counts()
                    fig, ax = plt.subplots()
                    key_dist.plot(kind="pie", ax=ax, autopct="%1.1f%%")
                    ax.set_title("Key Distribution")
                    st.pyplot(fig)

        else:
            st.info("No generation history available yet. Generate some music first!")


# Run the application
if __name__ == "__main__":
    app = AdvancedMusicApp()
    app.run()
