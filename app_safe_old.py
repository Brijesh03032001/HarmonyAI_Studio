import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from data.demo_data import SCALES, SAMPLE_MELODIES, SAMPLE_CHORD_PROGRESSIONS, SAMPLE_RHYTHMS

# Configure page
st.set_page_config(
    page_title="🎵 Safe Neural Music Generator", 
    page_icon="🎵", 
    layout="wide"
)

class SafeMelodyGenerator:
    """Safe melody generator without TensorFlow dependencies"""
    
    def __init__(self):
        self.note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    
    def generate(self, length=64, key="C", scale="major"):
        """Generate melody using algorithmic approach"""
        root_note = self.note_names.index(key)
        scale_intervals = SCALES.get(scale.lower(), SCALES["major"])
        scale_notes = [(root_note + interval) % 12 + 60 for interval in scale_intervals]
        
        melody = []
        current_note_idx = len(scale_notes) // 2
        
        for i in range(length):
            # Add some musical logic
            if random.random() < 0.1:  # Rest
                melody.append(0)
            else:
                # Movement based on musical patterns
                if random.random() < 0.4:  # Step movement
                    direction = random.choice([-1, 1])
                    current_note_idx = max(0, min(len(scale_notes)-1, current_note_idx + direction))
                elif random.random() < 0.3:  # Jump
                    current_note_idx = random.randint(0, len(scale_notes)-1)
                # Otherwise repeat current note
                
                melody.append(scale_notes[current_note_idx])
        
        return melody

class SafeHarmonyGenerator:
    """Safe harmony generator"""
    
    def generate(self, length=16):
        """Generate chord progression"""
        progression = random.choice(SAMPLE_CHORD_PROGRESSIONS)
        result = []
        
        for i in range(length):
            chord = progression[i % len(progression)]
            result.append(self._chord_to_notes(chord))
        
        return result
    
    def _chord_to_notes(self, chord_name):
        """Convert chord name to notes"""
        chord_map = {
            "C_maj": [60, 64, 67],
            "Am_min": [57, 60, 64], 
            "F_maj": [53, 57, 60],
            "G_maj": [55, 59, 62],
            "Em_min": [52, 55, 59],
        }
        return chord_map.get(chord_name, [60, 64, 67])

class SafeRhythmGenerator:
    """Safe rhythm generator"""
    
    def generate(self, length=16, complexity=1.0):
        """Generate rhythm pattern"""
        base_pattern = random.choice(SAMPLE_RHYTHMS)
        result = []
        
        for i in range(length):
            pattern_idx = i % len(base_pattern)
            # Add complexity variation
            if random.random() < complexity * 0.2:
                result.append(random.choice([0, 1, 2, 3]))
            else:
                result.append(base_pattern[pattern_idx])
        
        return result

def create_audio_from_notes(notes, sample_rate=22050, duration_per_note=0.5):
    """Create audio from MIDI notes"""
    audio = []
    
    for note in notes:
        if note == 0:  # Rest
            note_audio = np.zeros(int(sample_rate * duration_per_note))
        else:
            # Convert MIDI to frequency
            frequency = 440.0 * (2.0 ** ((note - 69) / 12.0))
            t = np.linspace(0, duration_per_note, int(sample_rate * duration_per_note))
            
            # Create a more interesting waveform
            wave = (np.sin(2 * np.pi * frequency * t) * 0.3 +
                   np.sin(2 * np.pi * frequency * 2 * t) * 0.1 +
                   np.sin(2 * np.pi * frequency * 0.5 * t) * 0.05)
            
            # Apply envelope
            envelope = np.exp(-t * 2)
            note_audio = wave * envelope
        
        audio.append(note_audio)
    
    return np.concatenate(audio)

def main():
    st.title("🎵 Safe Neural Music Generator")
    st.markdown("**A TensorFlow-free music generation demo**")
    
    # Initialize generators
    melody_gen = SafeMelodyGenerator()
    harmony_gen = SafeHarmonyGenerator()
    rhythm_gen = SafeRhythmGenerator()
    
    # Sidebar controls
    with st.sidebar:
        st.header("Generation Parameters")
        
        # Musical parameters
        key = st.selectbox("Key", ["C", "D", "E", "F", "G", "A", "B"])
        scale = st.selectbox("Scale", ["major", "minor", "pentatonic", "blues"])
        tempo = st.slider("Tempo (BPM)", 60, 200, 120)
        
        # Generation settings
        melody_length = st.slider("Melody Length", 16, 128, 64)
        harmony_length = st.slider("Chord Progression Length", 4, 32, 8)
        rhythm_length = st.slider("Rhythm Pattern Length", 8, 32, 16)
        
        complexity = st.slider("Complexity", 0.0, 2.0, 1.0)
    
    # Main interface
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("🎼 Melody Generation")
        
        if st.button("Generate Melody", key="melody_btn"):
            with st.spinner("Generating melody..."):
                melody = melody_gen.generate(melody_length, key, scale)
                st.session_state.melody = melody
        
        if 'melody' in st.session_state:
            melody = st.session_state.melody
            
            # Display melody
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(melody)
            ax.set_title(f"{key} {scale.title()} Melody")
            ax.set_xlabel("Time Steps")
            ax.set_ylabel("MIDI Note")
            ax.grid(True)
            st.pyplot(fig)
            
            # Create audio
            audio = create_audio_from_notes(melody, duration_per_note=60/tempo/4)
            st.audio(audio, sample_rate=22050)
    
    with col2:
        st.header("🎹 Harmony Generation")
        
        if st.button("Generate Harmony", key="harmony_btn"):
            with st.spinner("Generating harmony..."):
                harmony = harmony_gen.generate(harmony_length)
                st.session_state.harmony = harmony
        
        if 'harmony' in st.session_state:
            harmony = st.session_state.harmony
            
            # Display harmony
            st.write("**Chord Progression:**")
            for i, chord in enumerate(harmony):
                st.write(f"Chord {i+1}: {chord}")
    
    # Rhythm section
    st.header("🥁 Rhythm Generation")
    
    col3, col4 = st.columns(2)
    
    with col3:
        if st.button("Generate Rhythm", key="rhythm_btn"):
            with st.spinner("Generating rhythm..."):
                rhythm = rhythm_gen.generate(rhythm_length, complexity)
                st.session_state.rhythm = rhythm
    
    with col4:
        if 'rhythm' in st.session_state:
            rhythm = st.session_state.rhythm
            
            # Display rhythm pattern
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.bar(range(len(rhythm)), rhythm)
            ax.set_title("Rhythm Pattern")
            ax.set_xlabel("Beat")
            ax.set_ylabel("Intensity")
            st.pyplot(fig)
    
    # Combined generation
    st.header("🎵 Full Song Generation")
    
    if st.button("Generate Complete Song", key="song_btn"):
        with st.spinner("Generating complete song..."):
            # Generate all components
            melody = melody_gen.generate(melody_length, key, scale)
            harmony = harmony_gen.generate(harmony_length)
            rhythm = rhythm_gen.generate(rhythm_length, complexity)
            
            # Store in session
            st.session_state.full_song = {
                'melody': melody,
                'harmony': harmony,
                'rhythm': rhythm
            }
            
            st.success("Complete song generated!")
    
    if 'full_song' in st.session_state:
        song = st.session_state.full_song
        
        # Display song components
        col5, col6, col7 = st.columns(3)
        
        with col5:
            st.subheader("Melody")
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(song['melody'])
            ax.set_title("Generated Melody")
            st.pyplot(fig)
        
        with col6:
            st.subheader("Harmony")
            st.write("Chord progression:")
            for i, chord in enumerate(song['harmony'][:8]):
                st.write(f"{i+1}: {chord}")
        
        with col7:
            st.subheader("Rhythm")
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.bar(range(len(song['rhythm'])), song['rhythm'])
            ax.set_title("Rhythm Pattern")
            st.pyplot(fig)
        
        # Create combined audio
        melody_audio = create_audio_from_notes(song['melody'], duration_per_note=60/tempo/4)
        st.audio(melody_audio, sample_rate=22050)
    
    # Information
    with st.expander("ℹ️ About This App"):
        st.markdown("""
        This is a **safe version** of the Neural Music Generator that:
        
        - ✅ Runs without TensorFlow (no threading issues)
        - ✅ Uses algorithmic music generation
        - ✅ Provides real-time audio synthesis
        - ✅ Supports multiple scales and keys
        - ✅ Works reliably on all platforms
        
        **Features:**
        - Melody generation with musical logic
        - Chord progression creation
        - Rhythm pattern synthesis
        - Real-time audio preview
        - No dependency conflicts
        """)

if __name__ == "__main__":
    main()
