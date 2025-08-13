import numpy as np
import librosa
import soundfile as sf
from scipy import signal
import pretty_midi
import tempfile
import os


class AudioProcessor:
    """Handles audio processing and MIDI to audio conversion"""

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        self.instruments = {
            "Piano": 0,
            "Guitar": 24,
            "Violin": 40,
            "Flute": 73,
            "Synthesizer": 80,
        }

    def midi_to_audio(self, midi_data, instrument="Piano", duration=None):
        """Convert MIDI data to audio waveform"""
        try:
            # Use pretty_midi for synthesis
            audio = midi_data.fluidsynth(fs=self.sample_rate)

            # Normalize audio
            if len(audio) > 0:
                audio = audio / np.max(np.abs(audio))
            else:
                # Generate silence if no audio
                audio = np.zeros(int(self.sample_rate * 5))  # 5 seconds of silence

            return audio

        except Exception as e:
            print(f"Error in MIDI synthesis: {e}")
            # Return a simple sine wave as fallback
            return self._generate_fallback_audio(duration or 5.0)

    def _generate_fallback_audio(self, duration):
        """Generate a simple sine wave as fallback"""
        t = np.linspace(0, duration, int(self.sample_rate * duration))
        frequency = 440  # A4 note
        audio = 0.3 * np.sin(2 * np.pi * frequency * t)
        return audio

    def apply_effects(self, audio, effects=None):
        """Apply audio effects like reverb, chorus, etc."""
        if effects is None:
            return audio

        processed_audio = audio.copy()

        if "reverb" in effects:
            processed_audio = self._add_reverb(processed_audio, effects["reverb"])

        if "chorus" in effects:
            processed_audio = self._add_chorus(processed_audio, effects["chorus"])

        if "distortion" in effects:
            processed_audio = self._add_distortion(
                processed_audio, effects["distortion"]
            )

        return processed_audio

    def _add_reverb(self, audio, strength=0.3):
        """Add simple reverb effect"""
        delay_samples = int(0.1 * self.sample_rate)  # 100ms delay
        reverb_audio = np.zeros(len(audio) + delay_samples)
        reverb_audio[: len(audio)] += audio
        reverb_audio[delay_samples:] += audio * strength
        return reverb_audio[: len(audio)]

    def _add_chorus(self, audio, strength=0.2):
        """Add chorus effect"""
        delay_samples = int(0.02 * self.sample_rate)  # 20ms delay
        chorus_audio = audio.copy()
        if len(audio) > delay_samples:
            chorus_audio[delay_samples:] += audio[:-delay_samples] * strength
        return chorus_audio

    def _add_distortion(self, audio, strength=0.1):
        """Add subtle distortion"""
        return np.tanh(audio * (1 + strength))

    def analyze_audio(self, audio):
        """Analyze audio features"""
        # Compute spectral features
        stft = librosa.stft(audio)
        spectral_centroids = librosa.feature.spectral_centroid(S=np.abs(stft))[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(S=np.abs(stft))[0]

        # Compute rhythm features
        tempo, beats = librosa.beat.beat_track(y=audio, sr=self.sample_rate)

        # Compute harmonic features
        harmonic, percussive = librosa.effects.hpss(audio)

        return {
            "tempo": tempo,
            "spectral_centroid_mean": np.mean(spectral_centroids),
            "spectral_rolloff_mean": np.mean(spectral_rolloff),
            "harmonic_ratio": np.mean(harmonic**2)
            / (np.mean(harmonic**2) + np.mean(percussive**2)),
        }

    def save_audio(self, audio, filename, format="wav"):
        """Save audio to file"""
        sf.write(filename, audio, self.sample_rate)
        return filename
