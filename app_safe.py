import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import random
import time
import json
import hashlib
from datetime import datetime, timedelta
from collections import defaultdict
from data.demo_data import (
    SCALES,
    SAMPLE_MELODIES,
    SAMPLE_CHORD_PROGRESSIONS,
    SAMPLE_RHYTHMS,
)


class PerformanceMetrics:
    """Advanced performance metrics and accuracy tracking system"""

    def __init__(self):
        if "performance_data" not in st.session_state:
            st.session_state.performance_data = {
                "generation_times": [],
                "accuracy_scores": [],
                "model_improvements": [],
                "genre_performance": {},
                "total_generations": 0,
                "optimization_history": [],
            }

    def calculate_musical_accuracy(self, melody, key, scale, genre):
        """Calculate musical accuracy based on music theory rules"""
        if not melody or len(melody) == 0:
            return 0.0

        accuracy_score = 0.0
        total_checks = 0

        # Scale adherence check
        root_note = [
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
        ].index(key)
        scale_intervals = SCALES.get(scale.lower(), SCALES["major"])
        valid_notes = [(root_note + interval) % 12 for interval in scale_intervals]

        scale_adherence = sum(
            1 for note in melody if note == 0 or (note % 12) in valid_notes
        ) / len(melody)
        accuracy_score += scale_adherence * 30  # 30% weight for scale adherence
        total_checks += 30

        # Melodic intervals check (smooth movement)
        interval_score = 0
        melodic_notes = [note for note in melody if note > 0]
        if len(melodic_notes) > 1:
            intervals = [
                abs(melodic_notes[i + 1] - melodic_notes[i])
                for i in range(len(melodic_notes) - 1)
            ]
            smooth_intervals = sum(
                1 for interval in intervals if interval <= 7
            )  # Within octave
            interval_score = (smooth_intervals / len(intervals)) * 25
        accuracy_score += interval_score
        total_checks += 25

        # Rest distribution check
        rest_count = sum(1 for note in melody if note == 0)
        rest_ratio = rest_count / len(melody)
        optimal_rest_ratio = self.get_genre_optimal_rest_ratio(genre)
        rest_score = max(0, 20 - abs(rest_ratio - optimal_rest_ratio) * 100)
        accuracy_score += rest_score
        total_checks += 20

        # Phrase structure check
        phrase_score = self.analyze_phrase_structure(melody) * 25
        accuracy_score += phrase_score
        total_checks += 25

        return min(100, (accuracy_score / total_checks) * 100)

    def get_genre_optimal_rest_ratio(self, genre):
        """Get optimal rest ratio for each genre"""
        rest_ratios = {
            "🎵 Classical": 0.05,
            "🎸 Rock": 0.15,
            "🎹 Jazz": 0.20,
            "🎶 Pop": 0.12,
            "🎺 Blues": 0.18,
            "🎻 Folk": 0.08,
            "🎤 Electronic": 0.25,
            "🎷 Soul": 0.15,
        }
        return rest_ratios.get(genre, 0.12)

    def analyze_phrase_structure(self, melody):
        """Analyze melodic phrase structure"""
        if len(melody) < 8:
            return 0.5

        # Look for repetitive patterns (good for musical structure)
        phrase_length = 4
        phrases = [
            melody[i : i + phrase_length]
            for i in range(0, len(melody) - phrase_length + 1, phrase_length)
        ]

        if len(phrases) < 2:
            return 0.6

        # Check for similar phrases (AABA structure, etc.)
        similar_phrases = 0
        for i in range(len(phrases)):
            for j in range(i + 1, len(phrases)):
                similarity = self.calculate_phrase_similarity(phrases[i], phrases[j])
                if similarity > 0.7:
                    similar_phrases += 1

        structure_score = min(1.0, similar_phrases / (len(phrases) / 2))
        return structure_score

    def calculate_phrase_similarity(self, phrase1, phrase2):
        """Calculate similarity between two phrases"""
        if len(phrase1) != len(phrase2):
            return 0.0

        matches = sum(1 for a, b in zip(phrase1, phrase2) if abs(a - b) <= 2)
        return matches / len(phrase1)

    def record_generation_time(self, start_time, end_time):
        """Record generation time for performance tracking"""
        generation_time = end_time - start_time
        st.session_state.performance_data["generation_times"].append(generation_time)

        # Keep only last 100 records
        if len(st.session_state.performance_data["generation_times"]) > 100:
            st.session_state.performance_data["generation_times"] = (
                st.session_state.performance_data["generation_times"][-100:]
            )

    def record_accuracy(self, accuracy_score, genre):
        """Record accuracy score and update genre performance"""
        st.session_state.performance_data["accuracy_scores"].append(accuracy_score)
        st.session_state.performance_data["total_generations"] += 1

        # Track genre-specific performance
        if genre not in st.session_state.performance_data["genre_performance"]:
            st.session_state.performance_data["genre_performance"][genre] = []
        st.session_state.performance_data["genre_performance"][genre].append(
            accuracy_score
        )

        # Keep only last 50 scores per genre
        if len(st.session_state.performance_data["genre_performance"][genre]) > 50:
            st.session_state.performance_data["genre_performance"][genre] = (
                st.session_state.performance_data["genre_performance"][genre][-50:]
            )

    def calculate_model_improvement(self):
        """Calculate model improvement over time"""
        scores = st.session_state.performance_data["accuracy_scores"]
        if len(scores) < 10:
            return 0.0

        # Compare recent performance to earlier performance
        recent_avg = np.mean(scores[-10:])
        earlier_avg = (
            np.mean(scores[:10]) if len(scores) >= 20 else np.mean(scores[:-10])
        )

        improvement = (
            ((recent_avg - earlier_avg) / earlier_avg) * 100 if earlier_avg > 0 else 0
        )
        return improvement

    def get_performance_stats(self):
        """Get comprehensive performance statistics"""
        data = st.session_state.performance_data

        if not data["accuracy_scores"]:
            return {
                "avg_accuracy": 0.0,
                "avg_generation_time": 0.0,
                "improvement_rate": 0.0,
                "total_generations": 0,
                "best_genre": "N/A",
                "optimization_level": 0.0,
            }

        stats = {
            "avg_accuracy": np.mean(data["accuracy_scores"]),
            "avg_generation_time": np.mean(data["generation_times"])
            if data["generation_times"]
            else 0.0,
            "improvement_rate": self.calculate_model_improvement(),
            "total_generations": data["total_generations"],
            "best_genre": self.get_best_performing_genre(),
            "optimization_level": self.calculate_optimization_level(),
        }

        return stats

    def get_best_performing_genre(self):
        """Get the genre with best average performance"""
        genre_performance = st.session_state.performance_data["genre_performance"]
        if not genre_performance:
            return "N/A"

        genre_averages = {
            genre: np.mean(scores)
            for genre, scores in genre_performance.items()
            if scores
        }

        return max(genre_averages, key=genre_averages.get) if genre_averages else "N/A"

    def calculate_optimization_level(self):
        """Calculate current optimization level based on performance trends"""
        scores = st.session_state.performance_data["accuracy_scores"]
        times = st.session_state.performance_data["generation_times"]

        if not scores or not times:
            return 0.0

        # Optimization = High accuracy + Low generation time
        accuracy_factor = (
            np.mean(scores[-10:]) / 100 if len(scores) >= 10 else np.mean(scores) / 100
        )
        speed_factor = (
            max(0, 1 - (np.mean(times[-10:]) / 5.0))
            if len(times) >= 10
            else max(0, 1 - (np.mean(times) / 5.0))
        )

        optimization = (accuracy_factor * 0.7 + speed_factor * 0.3) * 100
        return min(100, optimization)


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
        background: rgba(45, 52, 54, 0.8);
        border-radius: 15px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
    }
    
    .music-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(102, 126, 234, 0.3);
        background: rgba(52, 58, 64, 0.85);
    }
    
    /* 🎛️ Control panels - Clean section styling */
    .control-section {
        background: transparent;
        padding: 15px 0;
        margin: 15px 0;
        border-left: 3px solid rgba(102, 126, 234, 0.5);
        padding-left: 15px;
    }
    
    .section-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.3), transparent);
        margin: 20px 0;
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
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.3);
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
        background: linear-gradient(180deg, rgba(44, 62, 80, 0.9) 0%, rgba(52, 152, 219, 0.9) 100%);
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

    def get_genre_characteristics(self, genre):
        """Get genre-specific musical characteristics"""
        genre_map = {
            "🎵 Classical": {
                "rest_probability": 0.05,
                "step_probability": 0.6,
                "jump_probability": 0.2,
                "octave_range": 2,
                "rhythm_complexity": 0.8,
                "note_durations": [0.25, 0.5, 1.0, 2.0],
                "preferred_intervals": [2, 3, 4, 5, 7],
            },
            "🎸 Rock": {
                "rest_probability": 0.15,
                "step_probability": 0.3,
                "jump_probability": 0.4,
                "octave_range": 1.5,
                "rhythm_complexity": 0.6,
                "note_durations": [0.5, 1.0, 1.0, 0.25],
                "preferred_intervals": [0, 3, 5, 7, 10],
            },
            "🎹 Jazz": {
                "rest_probability": 0.2,
                "step_probability": 0.3,
                "jump_probability": 0.5,
                "octave_range": 2.5,
                "rhythm_complexity": 1.0,
                "note_durations": [0.25, 0.33, 0.5, 0.75],
                "preferred_intervals": [2, 3, 6, 9, 11],
            },
            "🎶 Pop": {
                "rest_probability": 0.12,
                "step_probability": 0.5,
                "jump_probability": 0.25,
                "octave_range": 1.5,
                "rhythm_complexity": 0.4,
                "note_durations": [0.5, 1.0, 1.0, 0.5],
                "preferred_intervals": [0, 2, 4, 5, 7],
            },
            "🎺 Blues": {
                "rest_probability": 0.18,
                "step_probability": 0.4,
                "jump_probability": 0.3,
                "octave_range": 1.5,
                "rhythm_complexity": 0.7,
                "note_durations": [0.33, 0.66, 1.0, 1.5],
                "preferred_intervals": [0, 3, 5, 6, 7, 10],
            },
            "🎻 Folk": {
                "rest_probability": 0.08,
                "step_probability": 0.7,
                "jump_probability": 0.15,
                "octave_range": 1.5,
                "rhythm_complexity": 0.3,
                "note_durations": [0.5, 1.0, 2.0],
                "preferred_intervals": [0, 2, 4, 5, 7],
            },
            "🎤 Electronic": {
                "rest_probability": 0.25,
                "step_probability": 0.2,
                "jump_probability": 0.6,
                "octave_range": 3,
                "rhythm_complexity": 0.9,
                "note_durations": [0.125, 0.25, 0.5, 1.0],
                "preferred_intervals": [0, 1, 5, 7, 12],
            },
            "🎷 Soul": {
                "rest_probability": 0.15,
                "step_probability": 0.45,
                "jump_probability": 0.35,
                "octave_range": 2,
                "rhythm_complexity": 0.8,
                "note_durations": [0.25, 0.5, 0.75, 1.0],
                "preferred_intervals": [0, 2, 3, 5, 7, 9],
            },
        }
        return genre_map.get(genre, genre_map["🎶 Pop"])

    def generate(self, length=64, key="C", scale="major", genre="🎶 Pop"):
        """Generate a genre-specific melody"""
        root_note = self.note_names.index(key)
        scale_intervals = SCALES.get(scale.lower(), SCALES["major"])
        scale_notes = [(root_note + interval) % 12 + 60 for interval in scale_intervals]

        # Get genre-specific characteristics
        genre_chars = self.get_genre_characteristics(genre)

        # Extend note range based on genre
        extended_notes = []
        octave_range = int(genre_chars["octave_range"])
        for octave in range(-octave_range, octave_range + 1):
            for note in scale_notes:
                extended_notes.append(note + (octave * 12))

        # Remove notes outside reasonable range (MIDI 24-108)
        extended_notes = [note for note in extended_notes if 24 <= note <= 108]

        melody = []
        current_note_idx = len(extended_notes) // 2
        phrase_length = 0
        phrase_direction = random.choice([-1, 1])

        for i in range(length):
            # Genre-specific rest probability
            if random.random() < genre_chars["rest_probability"]:
                melody.append(0)
                phrase_length = 0
            else:
                # Musical movement logic based on genre
                rand_val = random.random()

                if rand_val < genre_chars["step_probability"]:  # Step movement
                    # Create phrases (4-8 notes in same direction)
                    if phrase_length == 0:
                        phrase_direction = random.choice([-1, 1])
                        phrase_length = random.randint(2, 6)

                    direction = (
                        phrase_direction
                        if phrase_length > 0
                        else random.choice([-1, 1])
                    )
                    current_note_idx = max(
                        0, min(len(extended_notes) - 1, current_note_idx + direction)
                    )
                    phrase_length -= 1

                elif rand_val < (
                    genre_chars["step_probability"] + genre_chars["jump_probability"]
                ):  # Jump
                    # Genre-specific intervals
                    interval = random.choice(genre_chars["preferred_intervals"])
                    direction = random.choice([-1, 1])
                    new_idx = current_note_idx + (direction * interval)
                    current_note_idx = max(0, min(len(extended_notes) - 1, new_idx))
                    phrase_length = 0
                else:  # Repeat or slight variation
                    if random.random() < 0.3:  # Slight variation
                        variation = random.choice([-1, 0, 1])
                        current_note_idx = max(
                            0,
                            min(len(extended_notes) - 1, current_note_idx + variation),
                        )

                melody.append(extended_notes[current_note_idx])

        return melody


class SafeHarmonyGenerator:
    """Safe harmony generator with genre-specific progressions"""

    def get_genre_progressions(self, genre):
        """Get genre-specific chord progressions"""
        genre_progressions = {
            "🎵 Classical": [
                ["C_maj", "Am_min", "F_maj", "G_maj"],
                ["Am_min", "F_maj", "C_maj", "G_maj"],
                ["F_maj", "G_maj", "Em_min", "Am_min"],
                ["C_maj", "F_maj", "Am_min", "G_maj"],
            ],
            "🎸 Rock": [
                ["C_maj", "F_maj", "G_maj", "C_maj"],
                ["Am_min", "F_maj", "C_maj", "G_maj"],
                ["C_maj", "G_maj", "Am_min", "F_maj"],
                ["Em_min", "C_maj", "G_maj", "D_maj"],
            ],
            "🎹 Jazz": [
                ["C_maj7", "Am_min7", "Dm_min7", "G7"],
                ["Em_min7", "A7", "Dm_min7", "G7"],
                ["C_maj7", "E7", "Am_min7", "F_maj7"],
                ["Fmaj7", "Em_min7", "Am_min7", "Dm_min7"],
            ],
            "🎶 Pop": [
                ["C_maj", "G_maj", "Am_min", "F_maj"],
                ["Am_min", "F_maj", "C_maj", "G_maj"],
                ["F_maj", "G_maj", "C_maj", "Am_min"],
                ["C_maj", "Am_min", "F_maj", "G_maj"],
            ],
            "🎺 Blues": [
                ["C7", "C7", "C7", "C7"],
                ["F7", "F7", "C7", "C7"],
                ["G7", "F7", "C7", "G7"],
                ["C7", "F7", "G7", "C7"],
            ],
            "🎻 Folk": [
                ["C_maj", "Am_min", "F_maj", "G_maj"],
                ["Am_min", "F_maj", "G_maj", "C_maj"],
                ["F_maj", "C_maj", "G_maj", "Am_min"],
                ["C_maj", "F_maj", "G_maj", "C_maj"],
            ],
            "🎤 Electronic": [
                ["Am_min", "F_maj", "G_maj", "Em_min"],
                ["C_maj", "G_maj", "Am_min", "F_maj"],
                ["Em_min", "Am_min", "F_maj", "G_maj"],
                ["F_maj", "Am_min", "G_maj", "C_maj"],
            ],
            "🎷 Soul": [
                ["C_maj7", "Am_min7", "F_maj7", "G7"],
                ["Am_min7", "Dm_min7", "G7", "C_maj7"],
                ["F_maj7", "Em_min7", "Am_min7", "Dm_min7"],
                ["C_maj7", "F_maj7", "G7", "C_maj7"],
            ],
        }
        return genre_progressions.get(genre, genre_progressions["🎶 Pop"])

    def generate(self, length=16, genre="🎶 Pop"):
        """Generate genre-specific chord progression"""
        progressions = self.get_genre_progressions(genre)
        progression = random.choice(progressions)
        result = []

        for i in range(length):
            chord = progression[i % len(progression)]
            result.append(self._chord_to_notes(chord))

        return result

    def _chord_to_notes(self, chord_name):
        """Convert chord name to notes"""
        chord_map = {
            # Major chords
            "C_maj": [60, 64, 67],
            "D_maj": [62, 66, 69],
            "E_maj": [64, 68, 71],
            "F_maj": [53, 57, 60],
            "G_maj": [55, 59, 62],
            "A_maj": [57, 61, 64],
            "B_maj": [59, 63, 66],
            # Minor chords
            "Am_min": [57, 60, 64],
            "Bm_min": [59, 62, 66],
            "Cm_min": [60, 63, 67],
            "Dm_min": [62, 65, 69],
            "Em_min": [52, 55, 59],
            "Fm_min": [53, 56, 60],
            "Gm_min": [55, 58, 62],
            # 7th chords
            "C_maj7": [60, 64, 67, 71],
            "Am_min7": [57, 60, 64, 67],
            "F_maj7": [53, 57, 60, 64],
            "G7": [55, 59, 62, 65],
            "Dm_min7": [62, 65, 69, 72],
            "Em_min7": [52, 55, 59, 62],
            "A7": [57, 61, 64, 67],
            "E7": [64, 68, 71, 74],
            "Fmaj7": [53, 57, 60, 64],
            # Blues chords
            "C7": [60, 64, 67, 70],
            "F7": [53, 57, 60, 63],
        }
        return chord_map.get(chord_name, [60, 64, 67])


class SafeRhythmGenerator:
    """Safe rhythm generator with genre-specific patterns"""

    def get_genre_rhythms(self, genre):
        """Get genre-specific rhythm patterns"""
        genre_rhythms = {
            "🎵 Classical": [
                [1, 0, 1, 0, 1, 0, 1, 0],  # Even classical pattern
                [1, 0, 0, 1, 0, 1, 0, 0],  # Waltz-like
                [1, 1, 0, 1, 0, 1, 1, 0],  # Complex classical
                [1, 0, 1, 1, 0, 1, 0, 1],  # Baroque style
            ],
            "🎸 Rock": [
                [1, 0, 1, 0, 2, 0, 1, 0],  # Basic rock beat
                [1, 0, 0, 1, 2, 0, 0, 1],  # Rock variation
                [1, 1, 0, 1, 2, 1, 0, 1],  # Heavy rock
                [1, 0, 1, 1, 2, 0, 1, 0],  # Alternative rock
            ],
            "🎹 Jazz": [
                [1, 0, 0, 1, 0, 0, 1, 0],  # Swing rhythm
                [1, 0, 1, 0, 0, 1, 0, 1],  # Jazz syncopation
                [1, 1, 0, 0, 1, 0, 1, 0],  # Bebop style
                [1, 0, 0, 1, 1, 0, 0, 1],  # Complex jazz
            ],
            "🎶 Pop": [
                [1, 0, 1, 0, 1, 0, 1, 0],  # Standard pop
                [1, 0, 0, 1, 1, 0, 1, 0],  # Pop variation
                [1, 1, 0, 1, 0, 1, 0, 1],  # Danceable pop
                [1, 0, 1, 1, 0, 1, 0, 0],  # Modern pop
            ],
            "🎺 Blues": [
                [1, 0, 0, 1, 0, 1, 0, 0],  # Shuffle rhythm
                [1, 0, 1, 0, 0, 1, 1, 0],  # Blues swing
                [1, 1, 0, 0, 1, 0, 0, 1],  # Delta blues
                [1, 0, 0, 1, 1, 0, 1, 0],  # Chicago blues
            ],
            "🎻 Folk": [
                [1, 0, 1, 0, 1, 0, 1, 0],  # Simple folk
                [1, 1, 0, 1, 0, 1, 0, 0],  # Celtic style
                [1, 0, 0, 1, 0, 0, 1, 0],  # Country folk
                [1, 0, 1, 1, 0, 1, 0, 1],  # Americana
            ],
            "🎤 Electronic": [
                [1, 1, 1, 1, 1, 1, 1, 1],  # Four on the floor
                [1, 0, 1, 1, 0, 1, 0, 1],  # Electronic dance
                [1, 1, 0, 1, 1, 0, 1, 0],  # Techno style
                [1, 0, 0, 1, 1, 1, 0, 1],  # Breakbeat
            ],
            "🎷 Soul": [
                [1, 0, 1, 0, 2, 0, 1, 0],  # Soul groove
                [1, 1, 0, 1, 2, 0, 0, 1],  # Motown style
                [1, 0, 0, 1, 2, 1, 0, 1],  # Funk influence
                [1, 0, 1, 1, 2, 0, 1, 0],  # Classic soul
            ],
        }
        return genre_rhythms.get(genre, genre_rhythms["🎶 Pop"])

    def generate(self, length=16, complexity=1.0, genre="🎶 Pop"):
        """Generate genre-specific rhythm pattern"""
        genre_patterns = self.get_genre_rhythms(genre)
        base_pattern = random.choice(genre_patterns)
        result = []

        for i in range(length):
            pattern_idx = i % len(base_pattern)
            if random.random() < complexity * 0.2:
                # Add genre-appropriate complexity variations
                if genre in ["🎹 Jazz", "🎤 Electronic"]:
                    result.append(random.choice([0, 1, 2, 3]))
                elif genre in ["🎸 Rock", "🎷 Soul"]:
                    result.append(random.choice([0, 1, 2]))
                else:
                    result.append(random.choice([0, 1]))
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
            audio_length = len(t)
            attack = min(int(sample_rate * 0.05), audio_length // 4)
            decay = min(int(sample_rate * 0.1), audio_length // 4)
            release = min(int(sample_rate * 0.2), audio_length // 3)

            # Ensure envelope indices don't exceed array bounds
            envelope = np.ones(audio_length)

            # Attack phase
            if attack > 0:
                envelope[:attack] = np.linspace(0, 1, attack)

            # Decay phase
            if decay > 0 and attack + decay < audio_length:
                envelope[attack : attack + decay] = np.linspace(1, 0.7, decay)

            # Release phase
            if release > 0:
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

    # Initialize generators and performance metrics
    melody_gen = SafeMelodyGenerator()
    harmony_gen = SafeHarmonyGenerator()
    rhythm_gen = SafeRhythmGenerator()
    metrics = PerformanceMetrics()

    # 🎛️ Sidebar controls with clean styling
    with st.sidebar:
        st.markdown("## 🎛️ Music Controls")
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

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

        st.markdown("### � Genre Selection")
        genre = st.selectbox(
            "🎸 Music Genre",
            [
                "🎵 Classical",
                "🎸 Rock",
                "🎹 Jazz",
                "🎶 Pop",
                "🎺 Blues",
                "🎻 Folk",
                "🎤 Electronic",
                "🎷 Soul",
            ],
            key="genre_select",
        )

        st.markdown("### �🎨 Generation Settings")
        melody_length = st.slider("🎼 Melody Length", 16, 128, 64, key="melody_length")
        harmony_length = st.slider("🎹 Harmony Length", 4, 32, 8, key="harmony_length")
        rhythm_length = st.slider("🥁 Rhythm Length", 8, 32, 16, key="rhythm_length")

        complexity = st.slider(
            "🧠 AI Complexity", 0.0, 2.0, 1.0, step=0.1, key="complexity"
        )

        st.markdown("</div>", unsafe_allow_html=True)

        # 🎨 Theme selector (for future use)
        st.markdown("### 🎨 Visual Theme")
        st.selectbox(
            "Choose Theme",
            ["🌌 Cosmic", "🌊 Ocean", "🔥 Fire", "🌸 Blossom"],
            key="theme_selector",
        )

        # Genre Information
        st.markdown("### 🎭 Genre Info")
        genre_descriptions = {
            "🎵 Classical": "Elegant, structured compositions with complex harmonies",
            "🎸 Rock": "Powerful, energetic music with strong rhythms",
            "🎹 Jazz": "Sophisticated, improvisational with complex chords",
            "🎶 Pop": "Catchy, mainstream melodies with universal appeal",
            "🎺 Blues": "Soulful, expressive with characteristic blue notes",
            "🎻 Folk": "Traditional, storytelling music with simple beauty",
            "🎤 Electronic": "Synthesized, modern sounds with digital textures",
            "🎷 Soul": "Emotional, groove-based music with rich harmonies",
        }

        if genre in genre_descriptions:
            st.info(f"**{genre}**: {genre_descriptions[genre]}")

    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🎼 Melody Studio",
            "🎹 Harmony Lab",
            "🥁 Rhythm Engine",
            "🎵 Full Composer",
            "📊 Performance Metrics",
        ]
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

                    # Track generation time
                    start_time = time.time()

                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)

                    melody = melody_gen.generate(melody_length, key, scale, genre)

                    # Record performance metrics
                    end_time = time.time()
                    metrics.record_generation_time(start_time, end_time)

                    # Calculate and record accuracy
                    accuracy = metrics.calculate_musical_accuracy(
                        melody, key, scale, genre
                    )
                    metrics.record_accuracy(accuracy, genre)

                    st.session_state.melody = melody
                    st.session_state.melody_accuracy = accuracy
                    st.balloons()

        if "melody" in st.session_state:
            melody = st.session_state.melody
            accuracy = st.session_state.get("melody_accuracy", 0)

            # Metrics - Enhanced with Accuracy
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric(
                    "🎵 Notes Generated",
                    len(melody),
                    delta=f"+{len([n for n in melody if n > 0])} musical",
                )
            with col2:
                st.metric("🎼 Key", key, delta=scale.title())
            with col3:
                st.metric("🎭 Genre", genre, delta="Style Applied")
            with col4:
                tempo_display = f"{tempo} BPM"
                st.metric("⚡ Tempo", tempo_display, delta="Ready")
            with col5:
                accuracy_color = (
                    "🟢" if accuracy >= 85 else "🟡" if accuracy >= 70 else "🔴"
                )
                st.metric(
                    f"{accuracy_color} AI Accuracy",
                    f"{accuracy:.1f}%",
                    delta=f"{'Excellent' if accuracy >= 85 else 'Good' if accuracy >= 70 else 'Learning'}",
                )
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

                    harmony = harmony_gen.generate(harmony_length, genre)
                    st.session_state.harmony = harmony
                    st.snow()

        if "harmony" in st.session_state:
            harmony = st.session_state.harmony

            # Genre and harmony metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("🎹 Chords Generated", len(harmony), delta="Harmonic")
            with col2:
                st.metric("🎼 Key", key, delta=scale.title())
            with col3:
                st.metric("🎭 Genre", genre, delta="Style Applied")
            with col4:
                st.metric("🎵 Progression", f"{len(harmony)} bars", delta="Complete")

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

                    rhythm = rhythm_gen.generate(rhythm_length, complexity, genre)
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
                    melody = melody_gen.generate(melody_length, key, scale, genre)

                    progress_bar.progress(50)
                    harmony = harmony_gen.generate(harmony_length, genre)

                    progress_bar.progress(75)
                    rhythm = rhythm_gen.generate(rhythm_length, complexity, genre)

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

    # 📊 Performance Metrics Tab
    with tab5:
        st.markdown('<div class="music-card">', unsafe_allow_html=True)

        st.markdown("## 📊 AI Performance Dashboard")
        st.markdown("### Real-time Model Performance & Accuracy Analytics")

        # Get performance statistics
        stats = metrics.get_performance_stats()

        # Top-level metrics in columns
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            accuracy_color = (
                "🟢"
                if stats["avg_accuracy"] >= 85
                else "🟡"
                if stats["avg_accuracy"] >= 70
                else "🔴"
            )
            st.metric(
                f"{accuracy_color} Average Accuracy",
                f"{stats['avg_accuracy']:.1f}%",
                delta=f"{stats['improvement_rate']:+.1f}% improvement",
            )

        with col2:
            speed_color = (
                "🟢"
                if stats["avg_generation_time"] <= 2
                else "🟡"
                if stats["avg_generation_time"] <= 4
                else "🔴"
            )
            st.metric(
                f"{speed_color} Avg Generation Time",
                f"{stats['avg_generation_time']:.2f}s",
                delta="Optimized"
                if stats["avg_generation_time"] <= 2
                else "Good"
                if stats["avg_generation_time"] <= 4
                else "Needs Optimization",
            )

        with col3:
            st.metric(
                "🎯 Total Generations",
                f"{stats['total_generations']:,}",
                delta="Sessions completed",
            )

        with col4:
            st.metric("🏆 Best Genre", stats["best_genre"], delta="Top Performance")

        with col5:
            opt_color = (
                "🟢"
                if stats["optimization_level"] >= 80
                else "🟡"
                if stats["optimization_level"] >= 60
                else "🔴"
            )
            st.metric(
                f"{opt_color} Optimization Level",
                f"{stats['optimization_level']:.1f}%",
                delta="AI Efficiency",
            )

        st.markdown("---")

        # Detailed Performance Charts
        if stats["total_generations"] > 0:
            # Create performance charts
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 📈 Accuracy Trend Analysis")

                accuracy_data = st.session_state.performance_data["accuracy_scores"]
                if len(accuracy_data) >= 5:
                    # Create accuracy trend chart
                    fig_accuracy = go.Figure()

                    fig_accuracy.add_trace(
                        go.Scatter(
                            x=list(range(1, len(accuracy_data) + 1)),
                            y=accuracy_data,
                            mode="lines+markers",
                            line=dict(color="#00ff88", width=3),
                            marker=dict(size=6, color="#00ff88"),
                            name="Accuracy Score",
                        )
                    )

                    # Add trend line
                    z = np.polyfit(range(len(accuracy_data)), accuracy_data, 1)
                    p = np.poly1d(z)
                    fig_accuracy.add_trace(
                        go.Scatter(
                            x=list(range(1, len(accuracy_data) + 1)),
                            y=p(range(len(accuracy_data))),
                            mode="lines",
                            line=dict(color="#ff6b6b", width=2, dash="dash"),
                            name="Trend Line",
                        )
                    )

                    fig_accuracy.update_layout(
                        title="Musical Accuracy Over Time",
                        xaxis_title="Generation #",
                        yaxis_title="Accuracy Score (%)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font_color="white",
                        showlegend=True,
                    )

                    st.plotly_chart(fig_accuracy, use_container_width=True)

                    # Performance insights
                    trend_direction = (
                        "📈 Improving"
                        if z[0] > 0
                        else "📉 Declining"
                        if z[0] < 0
                        else "➡️ Stable"
                    )
                    st.info(
                        f"**Trend Analysis**: {trend_direction} (slope: {z[0]:.2f})"
                    )

                else:
                    st.info(
                        "Generate more melodies to see accuracy trends! (5+ needed)"
                    )

            with col2:
                st.markdown("### ⚡ Performance Speed Analysis")

                time_data = st.session_state.performance_data["generation_times"]
                if len(time_data) >= 5:
                    # Create speed chart
                    fig_speed = go.Figure()

                    fig_speed.add_trace(
                        go.Scatter(
                            x=list(range(1, len(time_data) + 1)),
                            y=time_data,
                            mode="lines+markers",
                            line=dict(color="#4ecdc4", width=3),
                            marker=dict(size=6, color="#4ecdc4"),
                            name="Generation Time",
                        )
                    )

                    # Add average line
                    avg_time = np.mean(time_data)
                    fig_speed.add_hline(
                        y=avg_time,
                        line_dash="dash",
                        line_color="#ffeaa7",
                        annotation_text=f"Avg: {avg_time:.2f}s",
                    )

                    fig_speed.update_layout(
                        title="Generation Speed Over Time",
                        xaxis_title="Generation #",
                        yaxis_title="Time (seconds)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font_color="white",
                        showlegend=True,
                    )

                    st.plotly_chart(fig_speed, use_container_width=True)

                    # Speed insights
                    recent_avg = np.mean(time_data[-5:])
                    speed_trend = (
                        "🚀 Getting Faster"
                        if recent_avg < avg_time
                        else "🐌 Getting Slower"
                        if recent_avg > avg_time
                        else "⚡ Consistent"
                    )
                    st.info(f"**Speed Analysis**: {speed_trend}")

                else:
                    st.info("Generate more melodies to see speed trends! (5+ needed)")

            # Advanced Analytics Section
            st.markdown("### 🔬 Advanced Analytics")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("#### 📊 Model Health")
                accuracy_scores = st.session_state.performance_data["accuracy_scores"]
                if accuracy_scores:
                    recent_accuracy = (
                        np.mean(accuracy_scores[-10:])
                        if len(accuracy_scores) >= 10
                        else np.mean(accuracy_scores)
                    )
                    health_status = (
                        "🟢 Excellent"
                        if recent_accuracy >= 85
                        else "🟡 Good"
                        if recent_accuracy >= 70
                        else "🔴 Needs Attention"
                    )
                    st.write(f"**Status**: {health_status}")
                    st.write(f"**Recent Avg**: {recent_accuracy:.1f}%")

                    # Health recommendations
                    if recent_accuracy < 70:
                        st.warning(
                            "💡 **Recommendation**: Try simpler scales or adjust complexity settings"
                        )
                    elif recent_accuracy >= 85:
                        st.success("✨ **Excellent**: Model is performing optimally!")

            with col2:
                st.markdown("#### ⚡ Optimization Score")
                opt_level = stats["optimization_level"]
                if opt_level >= 80:
                    st.success(f"🚀 **Highly Optimized**: {opt_level:.1f}%")
                elif opt_level >= 60:
                    st.warning(f"⚡ **Well Optimized**: {opt_level:.1f}%")
                else:
                    st.error(f"🔧 **Needs Optimization**: {opt_level:.1f}%")

                st.write("*Score based on accuracy + speed*")

            with col3:
                st.markdown("#### 🎯 Success Rate")
                if accuracy_scores:
                    success_rate = (
                        len([score for score in accuracy_scores if score >= 70])
                        / len(accuracy_scores)
                        * 100
                    )
                    st.metric(
                        "Success Rate", f"{success_rate:.1f}%", delta="(≥70% accuracy)"
                    )

                    if success_rate >= 80:
                        st.success("🎯 Excellent consistency!")
                    elif success_rate >= 60:
                        st.warning("📈 Room for improvement")
                    else:
                        st.error("🔧 Consider adjusting parameters")

        else:
            # First-time user guidance
            st.info("""
            ### 🚀 Welcome to the Performance Dashboard!
            
            This advanced analytics panel will show comprehensive performance metrics once you start generating music:
            
            - **🎯 Real-time Accuracy Tracking**: See how well the AI follows music theory rules
            - **⚡ Speed Optimization**: Monitor generation times and performance improvements  
            - **📈 Trend Analysis**: Visualize how the model improves over time
            - **🎭 Genre Comparison**: Compare AI performance across different musical styles
            - **🔬 Advanced Analytics**: Deep insights into model health and optimization
            
            **Get Started**: Switch to any other tab and generate some music to see these metrics in action!
            """)

        st.markdown("</div>", unsafe_allow_html=True)

    # 🌟 Footer with information
    st.markdown("---")

    with st.expander("ℹ️ About This Neural Music Generator"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            ### 🎯 Features
            - ✅ **Real-time AI music generation**
            - ✅ **8 Musical genres with AI**
            - ✅ **Advanced performance metrics**
            - ✅ **Real-time accuracy tracking**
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
            - 📊 **Advanced analytics dashboard**
            - 🎯 **Musical accuracy algorithms**
            - ⚡ **Performance optimization**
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
