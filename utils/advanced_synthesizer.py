import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import streamlit as st


class AdvancedSynthesizer:
    """Advanced audio synthesis engine with multiple synthesis methods"""

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        self.synthesis_methods = {
            "Additive Synthesis": self.additive_synthesis,
            "FM Synthesis": self.fm_synthesis,
            "Subtractive Synthesis": self.subtractive_synthesis,
            "Granular Synthesis": self.granular_synthesis,
            "Physical Modeling": self.physical_modeling,
        }

        self.instrument_presets = {
            "Piano": {
                "method": "Physical Modeling",
                "harmonics": [1.0, 0.5, 0.25, 0.125, 0.0625],
                "attack": 0.01,
                "decay": 0.3,
                "sustain": 0.7,
                "release": 1.0,
                "filter_cutoff": 2000,
                "filter_resonance": 0.5,
            },
            "Electric Guitar": {
                "method": "Subtractive Synthesis",
                "harmonics": [1.0, 0.8, 0.6, 0.4, 0.2, 0.1],
                "attack": 0.01,
                "decay": 0.1,
                "sustain": 0.8,
                "release": 0.5,
                "filter_cutoff": 1500,
                "filter_resonance": 0.7,
                "distortion": 0.3,
            },
            "Synthesizer Lead": {
                "method": "FM Synthesis",
                "carrier_freq": 1.0,
                "modulator_freq": 2.0,
                "modulation_index": 5.0,
                "attack": 0.05,
                "decay": 0.2,
                "sustain": 0.6,
                "release": 0.3,
                "filter_cutoff": 3000,
                "filter_resonance": 0.8,
            },
            "Synthesizer Pad": {
                "method": "Additive Synthesis",
                "harmonics": [1.0, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05],
                "attack": 0.5,
                "decay": 0.3,
                "sustain": 0.9,
                "release": 2.0,
                "filter_cutoff": 1000,
                "filter_resonance": 0.3,
            },
            "Flute": {
                "method": "Additive Synthesis",
                "harmonics": [1.0, 0.2, 0.1, 0.05],
                "attack": 0.1,
                "decay": 0.1,
                "sustain": 0.8,
                "release": 0.2,
                "filter_cutoff": 4000,
                "filter_resonance": 0.2,
            },
            "Brass": {
                "method": "Additive Synthesis",
                "harmonics": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
                "attack": 0.1,
                "decay": 0.2,
                "sustain": 0.8,
                "release": 0.3,
                "filter_cutoff": 2500,
                "filter_resonance": 0.6,
            },
        }

    def synthesize_note(self, frequency, duration, velocity=80, instrument="Piano"):
        """Synthesize a single note using the specified instrument"""
        preset = self.instrument_presets.get(
            instrument, self.instrument_presets["Piano"]
        )
        method = preset.get("method", "Additive Synthesis")

        # Generate the audio
        audio = self.synthesis_methods[method](frequency, duration, preset)

        # Apply ADSR envelope
        audio = self.apply_adsr_envelope(audio, duration, preset)

        # Apply velocity
        velocity_factor = velocity / 127.0
        audio *= velocity_factor

        # Apply filter
        audio = self.apply_filter(audio, preset)

        # Apply effects
        audio = self.apply_effects(audio, preset)

        return audio

    def additive_synthesis(self, frequency, duration, preset):
        """Generate audio using additive synthesis"""
        harmonics = preset.get("harmonics", [1.0, 0.5, 0.25])

        t = np.linspace(0, duration, int(self.sample_rate * duration))
        audio = np.zeros_like(t)

        for i, amplitude in enumerate(harmonics):
            harmonic_freq = frequency * (i + 1)
            if harmonic_freq < self.sample_rate / 2:  # Avoid aliasing
                audio += amplitude * np.sin(2 * np.pi * harmonic_freq * t)

        return audio

    def fm_synthesis(self, frequency, duration, preset):
        """Generate audio using FM synthesis"""
        carrier_freq = frequency * preset.get("carrier_freq", 1.0)
        modulator_freq = frequency * preset.get("modulator_freq", 2.0)
        modulation_index = preset.get("modulation_index", 5.0)

        t = np.linspace(0, duration, int(self.sample_rate * duration))

        # Generate modulator
        modulator = np.sin(2 * np.pi * modulator_freq * t)

        # Generate carrier with FM
        audio = np.sin(2 * np.pi * carrier_freq * t + modulation_index * modulator)

        return audio

    def subtractive_synthesis(self, frequency, duration, preset):
        """Generate audio using subtractive synthesis"""
        t = np.linspace(0, duration, int(self.sample_rate * duration))

        # Generate rich sawtooth wave
        audio = signal.sawtooth(2 * np.pi * frequency * t)

        # Add some noise for texture
        noise_level = preset.get("noise_level", 0.05)
        audio += noise_level * np.random.normal(0, 1, len(audio))

        return audio

    def granular_synthesis(self, frequency, duration, preset):
        """Generate audio using granular synthesis"""
        grain_size = preset.get("grain_size", 0.05)  # 50ms grains
        overlap = preset.get("overlap", 0.5)

        t = np.linspace(0, duration, int(self.sample_rate * duration))
        audio = np.zeros_like(t)

        grain_samples = int(grain_size * self.sample_rate)
        hop_samples = int(grain_samples * (1 - overlap))

        # Generate grains
        for start in range(0, len(audio) - grain_samples, hop_samples):
            # Create grain
            grain_t = np.linspace(0, grain_size, grain_samples)
            grain = np.sin(2 * np.pi * frequency * grain_t)

            # Apply grain envelope
            envelope = np.hanning(grain_samples)
            grain *= envelope

            # Add random pitch variation
            pitch_variation = np.random.uniform(0.95, 1.05)
            grain_freq = frequency * pitch_variation
            grain = np.sin(2 * np.pi * grain_freq * grain_t) * envelope

            # Add to audio
            end = min(start + grain_samples, len(audio))
            audio[start:end] += grain[: end - start]

        return audio

    def physical_modeling(self, frequency, duration, preset):
        """Simple physical modeling synthesis (Karplus-Strong)"""
        # Karplus-Strong algorithm for plucked string simulation
        delay_samples = int(self.sample_rate / frequency)

        # Initialize delay line with noise
        delay_line = np.random.uniform(-1, 1, delay_samples)

        audio = []
        damping = preset.get("damping", 0.995)

        for _ in range(int(self.sample_rate * duration)):
            # Output current sample
            output = delay_line[0]
            audio.append(output)

            # Apply low-pass filter and feedback
            new_sample = damping * (delay_line[0] + delay_line[1]) / 2

            # Shift delay line
            delay_line[:-1] = delay_line[1:]
            delay_line[-1] = new_sample

        return np.array(audio)

    def apply_adsr_envelope(self, audio, duration, preset):
        """Apply ADSR envelope to audio"""
        attack = preset.get("attack", 0.1)
        decay = preset.get("decay", 0.2)
        sustain = preset.get("sustain", 0.7)
        release = preset.get("release", 0.5)

        total_samples = len(audio)
        attack_samples = int(attack * self.sample_rate)
        decay_samples = int(decay * self.sample_rate)
        release_samples = int(release * self.sample_rate)
        sustain_samples = max(
            0, total_samples - attack_samples - decay_samples - release_samples
        )

        envelope = np.ones(total_samples)

        # Attack phase
        if attack_samples > 0:
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)

        # Decay phase
        if decay_samples > 0:
            start_idx = attack_samples
            end_idx = start_idx + decay_samples
            envelope[start_idx:end_idx] = np.linspace(1, sustain, decay_samples)

        # Sustain phase
        if sustain_samples > 0:
            start_idx = attack_samples + decay_samples
            end_idx = start_idx + sustain_samples
            envelope[start_idx:end_idx] = sustain

        # Release phase
        if release_samples > 0:
            start_idx = total_samples - release_samples
            envelope[start_idx:] = np.linspace(sustain, 0, release_samples)

        return audio * envelope

    def apply_filter(self, audio, preset):
        """Apply low-pass filter to audio"""
        cutoff = preset.get("filter_cutoff", 2000)
        resonance = preset.get("filter_resonance", 0.5)

        # Design low-pass filter
        nyquist = self.sample_rate / 2
        normalized_cutoff = cutoff / nyquist

        # Limit cutoff frequency
        normalized_cutoff = min(0.99, max(0.01, normalized_cutoff))

        # Simple IIR filter
        b, a = signal.butter(4, normalized_cutoff, btype="low")

        # Apply resonance by adding a peak at cutoff frequency
        if resonance > 0:
            peak_freq = cutoff
            peak_gain = resonance * 6  # dB
            b_peak, a_peak = signal.iirpeak(peak_freq / nyquist, Q=10)

            # Apply peak filter first
            audio = signal.filtfilt(b_peak, a_peak, audio)

        # Apply low-pass filter
        filtered_audio = signal.filtfilt(b, a, audio)

        return filtered_audio

    def apply_effects(self, audio, preset):
        """Apply various audio effects"""
        # Distortion
        distortion = preset.get("distortion", 0.0)
        if distortion > 0:
            audio = np.tanh(audio * (1 + distortion * 5)) / (1 + distortion)

        # Chorus
        chorus = preset.get("chorus", 0.0)
        if chorus > 0:
            delay_samples = int(0.02 * self.sample_rate)  # 20ms delay
            if len(audio) > delay_samples:
                delayed = np.concatenate(
                    [np.zeros(delay_samples), audio[:-delay_samples]]
                )
                audio = audio + chorus * delayed

        # Reverb (simple)
        reverb = preset.get("reverb", 0.0)
        if reverb > 0:
            audio = self.apply_simple_reverb(audio, reverb)

        return audio

    def apply_simple_reverb(self, audio, strength):
        """Apply simple reverb effect"""
        # Simple reverb using multiple delays
        delays = [0.03, 0.05, 0.07, 0.09]  # seconds
        reverb_audio = audio.copy()

        for delay in delays:
            delay_samples = int(delay * self.sample_rate)
            if len(audio) > delay_samples:
                delayed = np.concatenate(
                    [np.zeros(delay_samples), audio[:-delay_samples]]
                )
                reverb_audio += strength * 0.3 * delayed

        return reverb_audio

    def synthesize_sequence(self, note_sequence, instrument="Piano", tempo=120):
        """Synthesize a complete sequence of notes"""
        beat_duration = 60.0 / tempo
        audio_segments = []

        for note_data in note_sequence:
            if isinstance(note_data, dict):
                pitch = note_data.get("pitch", 60)
                velocity = note_data.get("velocity", 80)
                duration = note_data.get("duration", 0.5) * beat_duration
            elif isinstance(note_data, (list, tuple)):
                pitch = note_data[0] if len(note_data) > 0 else 60
                velocity = note_data[1] if len(note_data) > 1 else 80
                duration = (note_data[2] if len(note_data) > 2 else 0.5) * beat_duration
            else:
                pitch = int(note_data) if note_data != 0 else 0
                velocity = 80
                duration = 0.5 * beat_duration

            if pitch == 0:  # Rest
                audio_segment = np.zeros(int(duration * self.sample_rate))
            else:
                # Convert MIDI note to frequency
                frequency = 440 * (2 ** ((pitch - 69) / 12))
                audio_segment = self.synthesize_note(
                    frequency, duration, velocity, instrument
                )

            audio_segments.append(audio_segment)

        # Concatenate all segments
        return np.concatenate(audio_segments) if audio_segments else np.array([])

    def create_custom_instrument(self, name, synthesis_method, parameters):
        """Create a custom instrument preset"""
        self.instrument_presets[name] = {"method": synthesis_method, **parameters}

    def show_synthesis_interface(self):
        """Streamlit interface for synthesis customization"""
        st.header("🎛️ Advanced Audio Synthesis")

        # Instrument selection and customization
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Instrument Selection")
            instrument = st.selectbox(
                "Choose Instrument", list(self.instrument_presets.keys())
            )

            preset = self.instrument_presets[instrument]

            st.subheader("Synthesis Method")
            method = st.selectbox(
                "Synthesis Type",
                list(self.synthesis_methods.keys()),
                index=list(self.synthesis_methods.keys()).index(
                    preset.get("method", "Additive Synthesis")
                ),
            )

        with col2:
            st.subheader("ADSR Envelope")
            attack = st.slider("Attack", 0.0, 2.0, preset.get("attack", 0.1))
            decay = st.slider("Decay", 0.0, 2.0, preset.get("decay", 0.2))
            sustain = st.slider("Sustain", 0.0, 1.0, preset.get("sustain", 0.7))
            release = st.slider("Release", 0.0, 3.0, preset.get("release", 0.5))

        # Filter settings
        st.subheader("Filter & Effects")
        col3, col4 = st.columns(2)

        with col3:
            filter_cutoff = st.slider(
                "Filter Cutoff (Hz)", 100, 8000, preset.get("filter_cutoff", 2000)
            )
            filter_resonance = st.slider(
                "Filter Resonance", 0.0, 1.0, preset.get("filter_resonance", 0.5)
            )

        with col4:
            distortion = st.slider(
                "Distortion", 0.0, 1.0, preset.get("distortion", 0.0)
            )
            reverb = st.slider("Reverb", 0.0, 1.0, preset.get("reverb", 0.0))

        # Test synthesis
        if st.button("🎵 Test Sound"):
            test_freq = 440  # A4
            test_duration = 1.0

            # Create custom preset
            custom_preset = {
                "method": method,
                "attack": attack,
                "decay": decay,
                "sustain": sustain,
                "release": release,
                "filter_cutoff": filter_cutoff,
                "filter_resonance": filter_resonance,
                "distortion": distortion,
                "reverb": reverb,
                **preset,  # Include other preset parameters
            }

            audio = self.synthesize_note(test_freq, test_duration, 80, instrument)

            # Update preset if different
            if custom_preset != preset:
                audio = self.synthesis_methods[method](
                    test_freq, test_duration, custom_preset
                )
                audio = self.apply_adsr_envelope(audio, test_duration, custom_preset)
                audio = self.apply_filter(audio, custom_preset)
                audio = self.apply_effects(audio, custom_preset)

            # Normalize and play
            if len(audio) > 0:
                audio = audio / np.max(np.abs(audio))
                st.audio(audio, format="audio/wav", sample_rate=self.sample_rate)

                # Show waveform
                fig, ax = plt.subplots(figsize=(10, 4))
                time = np.linspace(0, test_duration, len(audio))
                ax.plot(time, audio)
                ax.set_xlabel("Time (seconds)")
                ax.set_ylabel("Amplitude")
                ax.set_title(f"{instrument} - {method}")
                st.pyplot(fig)

        # Save custom instrument
        if st.button("💾 Save Custom Instrument"):
            custom_name = st.text_input("Instrument Name", f"Custom {instrument}")
            if custom_name:
                custom_preset = {
                    "method": method,
                    "attack": attack,
                    "decay": decay,
                    "sustain": sustain,
                    "release": release,
                    "filter_cutoff": filter_cutoff,
                    "filter_resonance": filter_resonance,
                    "distortion": distortion,
                    "reverb": reverb,
                    **preset,
                }
                self.create_custom_instrument(custom_name, method, custom_preset)
                st.success(f"Saved instrument: {custom_name}")


# Global synthesizer instance
advanced_synthesizer = AdvancedSynthesizer()
