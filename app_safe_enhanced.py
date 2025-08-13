import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import random
import time
from data.demo_data import (
    SCALES,
    SAMPLE_MELODIES,
    SAMPLE_CHORD_PROGRESSIONS,
    SAMPLE_RHYTHMS,
)

# 🎨 Configure beautiful page with custom theme
st.set_page_config(
    page_title="🎵 Neural Music Generator",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 🎨 Custom CSS for beautiful styling and animations
st.markdown(
    """
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Roboto:wght@300;400;500&display=swap');
    
    /* 🌟 Main theme styling */
    .main {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 25%, #16213e 50%, #0f0f23 100%);
        color: #ffffff;
        font-family: 'Roboto', sans-serif;
    }
    
    /* 🎵 Header styling */
    .title-container {
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4, #ffeaa7);
        background-size: 300% 300%;
        animation: gradientShift 4s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-family: 'Orbitron', monospace;
        font-size: 3.5rem;
        font-weight: 900;
        margin: 20px 0;
        text-shadow: 0 0 30px rgba(255, 255, 255, 0.5);
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* 🎶 Music note animation */
    .music-notes {
        position: fixed;
        width: 100%;
        height: 100%;
        overflow: hidden;
        pointer-events: none;
        z-index: -1;
    }
    
    .note {
        position: absolute;
        font-size: 20px;
        color: rgba(255, 255, 255, 0.1);
        animation: float 8s ease-in-out infinite;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(100vh) rotate(0deg); opacity: 0; }
        10% { opacity: 1; }
        50% { opacity: 0.8; }
        90% { opacity: 1; }
        100% { transform: translateY(-100px) rotate(360deg); opacity: 0; }
    }
    
    /* 🎨 Card styling */
    .music-card {
        background: linear-gradient(145deg, rgba(45, 52, 54, 0.9), rgba(99, 110, 114, 0.9));
        border-radius: 20px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 
            20px 20px 60px rgba(30, 33, 36, 0.8),
            -20px -20px 60px rgba(58, 63, 68, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    
    .music-card:hover {
        transform: translateY(-5px) scale(1.02);
        box-shadow: 
            25px 25px 80px rgba(26, 29, 32, 0.9),
            -25px -25px 80px rgba(64, 69, 72, 0.9);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* 🎛️ Control panels */
    .control-panel {
        background: linear-gradient(145deg, rgba(44, 62, 80, 0.9), rgba(52, 73, 94, 0.9));
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        border: 2px solid rgba(52, 152, 219, 0.3);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    /* 🔘 Button styling */
    .stButton > button {
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 12px 30px;
        font-size: 16px;
        font-weight: bold;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        font-family: 'Orbitron', monospace;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.05);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
        background: linear-gradient(45deg, #764ba2 0%, #667eea 100%);
    }
    
    /* 📊 Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 10px;
    }
    
    /* ✨ Glowing effect */
    .glow {
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { 
            text-shadow: 0 0 5px #fff, 0 0 10px #fff, 0 0 15px #667eea;
            box-shadow: 0 0 10px rgba(102, 126, 234, 0.3);
        }
        to { 
            text-shadow: 0 0 10px #fff, 0 0 20px #fff, 0 0 30px #667eea;
            box-shadow: 0 0 20px rgba(102, 126, 234, 0.6);
        }
    }
    
    /* 🎵 Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, rgba(44, 62, 80, 0.95) 0%, rgba(52, 152, 219, 0.95) 100%);
        backdrop-filter: blur(10px);
    }
    
    /* 📊 Metric styling */
    .metric-container {
        background: linear-gradient(135deg, rgba(26, 188, 156, 0.2), rgba(52, 152, 219, 0.2));
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border: 1px solid rgba(26, 188, 156, 0.3);
    }
    
    /* 🎨 Audio player styling */
    .stAudio {
        border-radius: 20px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    /* 📱 Mobile responsiveness */
    @media (max-width: 768px) {
        .title-container {
            font-size: 2.5rem;
        }
        .music-card {
            padding: 15px;
            margin: 10px 0;
        }
    }
    
    /* 🌟 Special effects */
    .pulse {
        animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: .7; }
    }
    
    .bounce {
        animation: bounce 1s infinite;
    }
    
    @keyframes bounce {
        0%, 20%, 53%, 80%, 100% { transform: translate3d(0,0,0); }
        40%, 43% { transform: translate3d(0,-30px,0); }
        70% { transform: translate3d(0,-15px,0); }
        90% { transform: translate3d(0,-4px,0); }
    }
</style>
""",
    unsafe_allow_html=True,
)

# 🎵 Floating music notes animation
st.markdown(
    """
<div class="music-notes">
    <div class="note" style="left: 5%; animation-delay: 0s;">♪</div>
    <div class="note" style="left: 15%; animation-delay: 1s;">♫</div>
    <div class="note" style="left: 25%; animation-delay: 2s;">♪</div>
    <div class="note" style="left: 35%; animation-delay: 3s;">♬</div>
    <div class="note" style="left: 45%; animation-delay: 4s;">♪</div>
    <div class="note" style="left: 55%; animation-delay: 5s;">♫</div>
    <div class="note" style="left: 65%; animation-delay: 6s;">♪</div>
    <div class="note" style="left: 75%; animation-delay: 7s;">♬</div>
    <div class="note" style="left: 85%; animation-delay: 8s;">♪</div>
    <div class="note" style="left: 95%; animation-delay: 9s;">♫</div>
</div>
""",
    unsafe_allow_html=True,
)


class SafeMelodyGenerator:
    """Safe melody generator without TensorFlow dependencies"""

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

    def generate(self, length=64, key="C", scale="major"):
        """Generate a simple melody"""
        root_note = self.note_names.index(key)
        scale_intervals = SCALES.get(scale.lower(), SCALES["major"])
        scale_notes = [(root_note + interval) % 12 + 60 for interval in scale_intervals]

        melody = []
        current_note_idx = len(scale_notes) // 2

        for i in range(length):
            if random.random() < 0.1:  # Rest
                melody.append(0)
            else:
                # Musical movement logic
                if random.random() < 0.4:  # Step movement
                    direction = random.choice([-1, 1])
                    current_note_idx = max(
                        0, min(len(scale_notes) - 1, current_note_idx + direction)
                    )
                elif random.random() < 0.3:  # Jump
                    current_note_idx = random.randint(0, len(scale_notes) - 1)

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
            if random.random() < complexity * 0.2:
                result.append(random.choice([0, 1, 2, 3]))
            else:
                result.append(base_pattern[pattern_idx])

        return result


def create_audio_from_notes(notes, sample_rate=22050, duration_per_note=0.5):
    """Create audio from MIDI notes with enhanced synthesis"""
    audio = []

    for note in notes:
        if note == 0:  # Rest
            note_audio = np.zeros(int(sample_rate * duration_per_note))
        else:
            frequency = 440.0 * (2.0 ** ((note - 69) / 12.0))
            t = np.linspace(0, duration_per_note, int(sample_rate * duration_per_note))

            # Enhanced waveform with harmonics
            wave = (
                np.sin(2 * np.pi * frequency * t) * 0.4
                + np.sin(2 * np.pi * frequency * 2 * t) * 0.2
                + np.sin(2 * np.pi * frequency * 0.5 * t) * 0.1
                + np.sin(2 * np.pi * frequency * 3 * t) * 0.05
            )

            # Advanced envelope with attack, decay, sustain, release
            attack = int(sample_rate * 0.05)
            decay = int(sample_rate * 0.1)
            release = int(sample_rate * 0.2)

            envelope = np.ones_like(t)
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[attack : attack + decay] = np.linspace(1, 0.7, decay)
            envelope[-release:] = np.linspace(0.7, 0, release)

            note_audio = wave * envelope

        audio.append(note_audio)

    return np.concatenate(audio)


def create_beautiful_waveform_plot(audio_data, title="Generated Music"):
    """Create beautiful waveform visualization"""
    fig = go.Figure()

    time_axis = np.linspace(0, len(audio_data) / 22050, len(audio_data))

    # Main waveform
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=audio_data,
            mode="lines",
            name="Waveform",
            line=dict(color="rgba(102, 126, 234, 0.8)", width=1),
            fill="tonexty",
            fillcolor="rgba(102, 126, 234, 0.1)",
        )
    )

    # Envelope
    envelope = np.abs(audio_data)
    window_size = len(audio_data) // 100
    if window_size > 0:
        envelope_smooth = np.convolve(
            envelope, np.ones(window_size) / window_size, mode="same"
        )

        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=envelope_smooth,
                mode="lines",
                name="Envelope",
                line=dict(color="rgba(255, 107, 107, 0.6)", width=2),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=-envelope_smooth,
                mode="lines",
                name="Envelope",
                line=dict(color="rgba(255, 107, 107, 0.6)", width=2),
                showlegend=False,
            )
        )

    fig.update_layout(
        title=dict(
            text=title, font=dict(size=20, color="white", family="Orbitron"), x=0.5
        ),
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
        margin=dict(l=0, r=0, t=50, b=0),
    )

    return fig


def create_note_visualization(melody, title="Melody Pattern"):
    """Create beautiful note visualization"""
    fig = go.Figure()

    # Color map for notes
    colors = px.colors.qualitative.Set3
    note_colors = [
        colors[note % len(colors)] if note > 0 else "rgba(100, 100, 100, 0.3)"
        for note in melody
    ]

    fig.add_trace(
        go.Scatter(
            x=list(range(len(melody))),
            y=melody,
            mode="markers+lines",
            marker=dict(
                size=12,
                color=note_colors,
                line=dict(width=2, color="white"),
                symbol="circle",
            ),
            line=dict(color="rgba(255, 255, 255, 0.6)", width=2),
            name="Notes",
        )
    )

    fig.update_layout(
        title=dict(
            text=title, font=dict(size=20, color="white", family="Orbitron"), x=0.5
        ),
        xaxis_title="Time Step",
        yaxis_title="MIDI Note",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
        margin=dict(l=0, r=0, t=50, b=0),
        showlegend=False,
    )

    return fig


def main():
    # 🎵 Animated title
    st.markdown(
        '<div class="title-container glow">🎵 NEURAL MUSIC GENERATOR 🎵</div>',
        unsafe_allow_html=True,
    )

    # ✨ Subtitle with animation
    st.markdown(
        """
    <div style="text-align: center; margin: 20px 0;">
        <p style="font-size: 1.2rem; color: #4ecdc4; font-family: 'Roboto', sans-serif; animation: pulse 2s infinite;">
            🚀 <strong>AI-Powered Music Creation</strong> • 🎨 <strong>Beautiful Interface</strong> • ⚡ <strong>Real-time Generation</strong>
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Initialize generators
    melody_gen = SafeMelodyGenerator()
    harmony_gen = SafeHarmonyGenerator()
    rhythm_gen = SafeRhythmGenerator()

    # 🎛️ Sidebar controls with beautiful styling
    with st.sidebar:
        st.markdown('<div class="control-panel">', unsafe_allow_html=True)
        st.markdown("## 🎛️ Music Controls")

        # Musical parameters
        col1, col2 = st.columns(2)
        with col1:
            key = st.selectbox(
                "🎼 Key", ["C", "D", "E", "F", "G", "A", "B"], key="key_select"
            )
        with col2:
            scale = st.selectbox(
                "🎵 Scale",
                ["major", "minor", "pentatonic", "blues"],
                key="scale_select",
            )

        tempo = st.slider("⚡ Tempo (BPM)", 60, 200, 120, key="tempo_slider")

        st.markdown("### 🎨 Generation Settings")
        melody_length = st.slider("🎼 Melody Length", 16, 128, 64, key="melody_length")
        harmony_length = st.slider("🎹 Harmony Length", 4, 32, 8, key="harmony_length")
        rhythm_length = st.slider("🥁 Rhythm Length", 8, 32, 16, key="rhythm_length")

        complexity = st.slider(
            "🧠 AI Complexity", 0.0, 2.0, 1.0, step=0.1, key="complexity"
        )

        st.markdown("</div>", unsafe_allow_html=True)

        # 🎨 Theme selector
        st.markdown("### 🎨 Visual Theme")
        theme = st.selectbox(
            "Choose Theme", ["🌌 Cosmic", "🌊 Ocean", "🔥 Fire", "🌸 Blossom"]
        )

    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(
        ["🎼 Melody Studio", "🎹 Harmony Lab", "🥁 Rhythm Engine", "🎵 Full Composer"]
    )

    # 🎼 Melody Tab
    with tab1:
        st.markdown('<div class="music-card">', unsafe_allow_html=True)

        col1, col2, col3 = st.columns([2, 1, 2])

        with col2:
            if st.button(
                "🎵 Generate Melody", key="melody_btn", help="Create a beautiful melody"
            ):
                with st.spinner("🎼 Composing your melody..."):
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)

                    melody = melody_gen.generate(melody_length, key, scale)
                    st.session_state.melody = melody
                    st.balloons()

        if "melody" in st.session_state:
            melody = st.session_state.melody

            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric(
                    "🎵 Notes Generated",
                    len(melody),
                    delta=f"+{len([n for n in melody if n > 0])} musical",
                )
            with col2:
                st.metric("🎼 Key", key, delta=scale.title())
            with col3:
                avg_note = np.mean([n for n in melody if n > 0])
                st.metric("📊 Avg Note", f"{avg_note:.1f}", delta="MIDI")
            with col4:
                rest_ratio = len([n for n in melody if n == 0]) / len(melody) * 100
                st.metric("😴 Rest Ratio", f"{rest_ratio:.1f}%", delta="silence")

            # Visualization
            fig = create_note_visualization(melody, f"🎵 {key} {scale.title()} Melody")
            st.plotly_chart(fig, use_container_width=True)

            # Audio
            audio = create_audio_from_notes(melody, duration_per_note=60 / tempo / 4)
            waveform_fig = create_beautiful_waveform_plot(audio, "🎵 Melody Waveform")
            st.plotly_chart(waveform_fig, use_container_width=True)

            st.audio(audio, sample_rate=22050)

        st.markdown("</div>", unsafe_allow_html=True)

    # 🎹 Harmony Tab
    with tab2:
        st.markdown('<div class="music-card">', unsafe_allow_html=True)

        col1, col2, col3 = st.columns([2, 1, 2])

        with col2:
            if st.button(
                "🎹 Generate Harmony",
                key="harmony_btn",
                help="Create chord progressions",
            ):
                with st.spinner("🎹 Crafting harmonies..."):
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)

                    harmony = harmony_gen.generate(harmony_length)
                    st.session_state.harmony = harmony
                    st.snow()

        if "harmony" in st.session_state:
            harmony = st.session_state.harmony

            # Display chord progression beautifully
            st.markdown("### 🎹 Chord Progression")

            # Create chord visualization
            chord_names = ["C maj", "Am min", "F maj", "G maj", "Em min"]
            cols = st.columns(min(len(harmony), 8))

            for i, (chord, col) in enumerate(zip(harmony[:8], cols)):
                with col:
                    chord_name = chord_names[i % len(chord_names)]
                    st.markdown(
                        f"""
                    <div style="
                        background: linear-gradient(45deg, #667eea, #764ba2);
                        padding: 15px;
                        border-radius: 10px;
                        text-align: center;
                        margin: 5px 0;
                        color: white;
                        font-weight: bold;
                        box-shadow: 0 4px 8px rgba(0,0,0,0.3);
                    ">
                        {chord_name}<br>
                        <small style="opacity: 0.8;">{chord}</small>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

        st.markdown("</div>", unsafe_allow_html=True)

    # 🥁 Rhythm Tab
    with tab3:
        st.markdown('<div class="music-card">', unsafe_allow_html=True)

        col1, col2, col3 = st.columns([2, 1, 2])

        with col2:
            if st.button(
                "🥁 Generate Rhythm", key="rhythm_btn", help="Create drum patterns"
            ):
                with st.spinner("🥁 Building rhythm..."):
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)

                    rhythm = rhythm_gen.generate(rhythm_length, complexity)
                    st.session_state.rhythm = rhythm
                    st.balloons()

        if "rhythm" in st.session_state:
            rhythm = st.session_state.rhythm

            # Rhythm visualization
            fig = go.Figure()

            colors = [
                "rgba(255, 107, 107, 0.8)",
                "rgba(78, 205, 196, 0.8)",
                "rgba(69, 183, 209, 0.8)",
                "rgba(150, 206, 180, 0.8)",
            ]

            fig.add_trace(
                go.Bar(
                    x=list(range(len(rhythm))),
                    y=rhythm,
                    marker=dict(
                        color=[colors[r % len(colors)] for r in rhythm],
                        line=dict(color="white", width=1),
                    ),
                    name="Rhythm Intensity",
                )
            )

            fig.update_layout(
                title=dict(
                    text="🥁 Rhythm Pattern",
                    font=dict(size=20, color="white", family="Orbitron"),
                    x=0.5,
                ),
                xaxis_title="Beat",
                yaxis_title="Intensity",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                height=400,
                showlegend=False,
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # 🎵 Full Composer Tab
    with tab4:
        st.markdown('<div class="music-card">', unsafe_allow_html=True)

        st.markdown("### 🎵 Complete Song Generation")

        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            if st.button(
                "🎵 Generate Complete Song",
                key="song_btn",
                help="Create a full musical composition",
            ):
                with st.spinner("🎼 Composing your masterpiece..."):
                    progress_bar = st.progress(0)

                    # Generate all components with progress
                    progress_bar.progress(25)
                    melody = melody_gen.generate(melody_length, key, scale)

                    progress_bar.progress(50)
                    harmony = harmony_gen.generate(harmony_length)

                    progress_bar.progress(75)
                    rhythm = rhythm_gen.generate(rhythm_length, complexity)

                    progress_bar.progress(100)

                    st.session_state.full_song = {
                        "melody": melody,
                        "harmony": harmony,
                        "rhythm": rhythm,
                    }

                    st.success("🎉 Your masterpiece is ready!")
                    st.balloons()

        if "full_song" in st.session_state:
            song = st.session_state.full_song

            # Song statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("🎵 Total Notes", len(song["melody"]), delta="melodic")
            with col2:
                st.metric("🎹 Chord Changes", len(song["harmony"]), delta="harmonic")
            with col3:
                st.metric("🥁 Rhythm Beats", len(song["rhythm"]), delta="rhythmic")
            with col4:
                total_duration = len(song["melody"]) * (60 / tempo / 4)
                st.metric("⏱️ Duration", f"{total_duration:.1f}s", delta="musical time")

            # Combined visualization
            st.markdown("### 🎼 Complete Composition")

            # Create subplots for all elements
            fig = make_subplots(
                rows=3,
                cols=1,
                subplot_titles=("🎵 Melody", "🎹 Harmony (Chord Roots)", "🥁 Rhythm"),
                vertical_spacing=0.1,
            )

            # Melody
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(song["melody"]))),
                    y=song["melody"],
                    mode="lines+markers",
                    name="Melody",
                    line=dict(color="#ff6b6b", width=3),
                    marker=dict(size=6),
                ),
                row=1,
                col=1,
            )

            # Harmony (simplified to root notes)
            harmony_roots = [chord[0] if chord else 60 for chord in song["harmony"]]
            harmony_x = np.linspace(0, len(song["melody"]), len(harmony_roots))
            fig.add_trace(
                go.Scatter(
                    x=harmony_x,
                    y=harmony_roots,
                    mode="lines+markers",
                    name="Harmony",
                    line=dict(color="#4ecdc4", width=4),
                    marker=dict(size=8, symbol="square"),
                ),
                row=2,
                col=1,
            )

            # Rhythm
            rhythm_x = np.linspace(0, len(song["melody"]), len(song["rhythm"]))
            fig.add_trace(
                go.Bar(
                    x=rhythm_x,
                    y=song["rhythm"],
                    name="Rhythm",
                    marker=dict(color="#45b7d1"),
                    width=len(song["melody"]) / len(song["rhythm"]) * 0.8,
                ),
                row=3,
                col=1,
            )

            fig.update_layout(
                height=800,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white", family="Roboto"),
                showlegend=False,
                title=dict(
                    text=f"🎼 Complete Song in {key} {scale.title()}",
                    font=dict(size=24, color="white", family="Orbitron"),
                    x=0.5,
                ),
            )

            st.plotly_chart(fig, use_container_width=True)

            # Audio generation
            melody_audio = create_audio_from_notes(
                song["melody"], duration_per_note=60 / tempo / 4
            )

            # Create stereo mix (simple version)
            st.markdown("### 🎧 Listen to Your Creation")
            waveform_fig = create_beautiful_waveform_plot(
                melody_audio, "🎵 Complete Song Waveform"
            )
            st.plotly_chart(waveform_fig, use_container_width=True)

            st.audio(melody_audio, sample_rate=22050)

            # Download options
            st.markdown("### 💾 Export Options")
            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button("📄 Export MIDI", help="Download as MIDI file"):
                    st.info("🎼 MIDI export feature coming soon!")

            with col2:
                if st.button("🔊 Export WAV", help="Download as audio file"):
                    st.info("🎵 Audio export feature coming soon!")

            with col3:
                if st.button("📊 Export Data", help="Download composition data"):
                    st.download_button(
                        label="📊 Download JSON",
                        data=str(song),
                        file_name=f"composition_{key}_{scale}_{int(time.time())}.json",
                        mime="application/json",
                    )

        st.markdown("</div>", unsafe_allow_html=True)

    # 🌟 Footer with information
    st.markdown("---")

    with st.expander("ℹ️ About This Neural Music Generator"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            ### 🎯 Features
            - ✅ **Real-time AI music generation**
            - ✅ **Beautiful animated interface**
            - ✅ **Multiple musical scales and keys**
            - ✅ **Interactive visualizations**
            - ✅ **No TensorFlow dependencies**
            - ✅ **Responsive design**
            """)

        with col2:
            st.markdown("""
            ### 🛠️ Technology
            - 🐍 **Pure Python algorithms**
            - 🎨 **Plotly visualizations**
            - ⚡ **Streamlit framework**
            - 🎵 **Advanced audio synthesis**
            - 🧠 **Music theory integration**
            - 🎨 **Custom CSS animations**
            """)

    # 🎵 Background music visualization (always running)
    if "background_notes" not in st.session_state:
        st.session_state.background_notes = [random.randint(60, 84) for _ in range(20)]

    # Auto-refresh for animations (optional)
    if st.checkbox("🌟 Enable Auto-Refresh Animations", value=False):
        time.sleep(0.1)
        st.rerun()


if __name__ == "__main__":
    main()
