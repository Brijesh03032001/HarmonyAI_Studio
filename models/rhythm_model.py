import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Conv1D,
    GlobalMaxPooling1D,
    Embedding,
)
from tensorflow.keras.optimizers import Adam
import random


class RhythmModel:
    """CNN-based rhythm pattern generation model"""

    def __init__(self, vocab_size=16, embedding_dim=32, filters=64):
        self.vocab_size = vocab_size  # Different drum hits/rests
        self.embedding_dim = embedding_dim
        self.filters = filters
        self.pattern_length = 16  # 16th notes in a bar
        self.model = None
        self.beat_to_int = {}
        self.int_to_beat = {}
        self._build_model()
        self._init_rhythm_vocabulary()

    def _init_rhythm_vocabulary(self):
        """Initialize rhythm vocabulary"""
        # Define different drum elements
        beats = [
            "rest",  # 0
            "kick",  # 1
            "snare",  # 2
            "hi_hat",  # 3
            "kick_snare",  # 4 (both)
            "kick_hat",  # 5
            "snare_hat",  # 6
            "all",  # 7 (kick + snare + hat)
            "open_hat",  # 8
            "crash",  # 9
            "ride",  # 10
            "tom_high",  # 11
            "tom_mid",  # 12
            "tom_low",  # 13
            "accent",  # 14 (emphasized hit)
            "ghost",  # 15 (quiet hit)
        ]

        self.beat_to_int = {beat: i for i, beat in enumerate(beats)}
        self.int_to_beat = {i: beat for i, beat in enumerate(beats)}

    def _build_model(self):
        """Build the CNN model for rhythm generation"""
        self.model = Sequential(
            [
                Embedding(
                    self.vocab_size,
                    self.embedding_dim,
                    input_length=self.pattern_length,
                ),
                Conv1D(self.filters, 3, activation="relu", padding="same"),
                Conv1D(self.filters, 3, activation="relu", padding="same"),
                GlobalMaxPooling1D(),
                Dense(self.filters, activation="relu"),
                Dropout(0.3),
                Dense(self.vocab_size, activation="softmax"),
            ]
        )

        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    def generate(self, length=16, complexity=1.0, style="rock"):
        """Generate a rhythm pattern"""
        if self.model is None:
            return self._generate_rule_based_rhythm(length, complexity, style)

        # For now, use rule-based generation
        # In a full implementation, this would use the trained neural network
        return self._generate_rule_based_rhythm(length, complexity, style)

    def _generate_rule_based_rhythm(self, length, complexity, style):
        """Generate rhythm using rule-based approach"""
        patterns = self._get_style_patterns(style)
        base_pattern = random.choice(patterns)

        # Repeat base pattern to fill length
        result = []
        for i in range(length):
            pattern_idx = i % len(base_pattern)
            base_element = base_pattern[pattern_idx]

            # Add complexity variations
            if complexity > 1.0 and random.random() < (complexity - 1.0) * 0.3:
                # Add fills or variations
                element = self._add_complexity(base_element, i, length)
            else:
                element = base_element

            result.append(element)

        return result

    def _get_style_patterns(self, style):
        """Get rhythm patterns for different musical styles"""
        patterns = {
            "rock": [
                [1, 0, 3, 0, 2, 0, 3, 0, 1, 0, 3, 0, 2, 0, 3, 0],  # Basic rock beat
                [1, 0, 3, 1, 2, 0, 3, 0, 1, 3, 0, 0, 2, 0, 3, 0],  # Rock variation
            ],
            "jazz": [
                [1, 0, 10, 10, 2, 0, 10, 10, 1, 0, 10, 10, 2, 0, 10, 10],  # Jazz swing
                [
                    0,
                    10,
                    0,
                    10,
                    2,
                    10,
                    0,
                    10,
                    0,
                    10,
                    0,
                    10,
                    2,
                    10,
                    0,
                    10,
                ],  # Ride pattern
            ],
            "funk": [
                [1, 0, 15, 2, 0, 15, 0, 1, 0, 2, 15, 0, 2, 0, 15, 0],  # Funk groove
                [1, 15, 0, 2, 15, 0, 1, 0, 15, 2, 0, 15, 2, 15, 0, 0],  # Funk variation
            ],
            "latin": [
                [1, 0, 1, 0, 2, 0, 1, 2, 1, 0, 1, 0, 2, 0, 1, 0],  # Latin groove
                [1, 0, 0, 1, 2, 1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1],  # Bossa nova
            ],
            "electronic": [
                [1, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0],  # Four-on-floor
                [1, 0, 3, 0, 2, 3, 0, 3, 1, 3, 0, 0, 2, 0, 3, 0],  # Electronic dance
            ],
        }

        return patterns.get(style, patterns["rock"])

    def _add_complexity(self, base_element, position, total_length):
        """Add complexity to a rhythm element"""
        # Add fills near the end of phrases
        if position >= total_length - 4:
            fill_elements = [11, 12, 13, 9]  # Toms and crash
            if random.random() < 0.5:
                return random.choice(fill_elements)

        # Add ghost notes
        if base_element == 0 and random.random() < 0.3:
            return 15  # Ghost note

        # Add accents
        if base_element in [1, 2] and random.random() < 0.2:
            return 14  # Accented hit

        # Add hi-hat variations
        if base_element == 3 and random.random() < 0.3:
            return 8  # Open hi-hat

        return base_element

    def pattern_to_midi_notes(self, pattern):
        """Convert rhythm pattern to MIDI drum notes"""
        drum_map = {
            "rest": [],
            "kick": [36],
            "snare": [38],
            "hi_hat": [42],
            "kick_snare": [36, 38],
            "kick_hat": [36, 42],
            "snare_hat": [38, 42],
            "all": [36, 38, 42],
            "open_hat": [46],
            "crash": [49],
            "ride": [51],
            "tom_high": [50],
            "tom_mid": [47],
            "tom_low": [43],
            "accent": [38],  # Accented snare
            "ghost": [38],  # Ghost snare (lower velocity)
        }

        result = []
        for element in pattern:
            if isinstance(element, int):
                beat_name = self.int_to_beat.get(element, "rest")
            else:
                beat_name = element

            midi_notes = drum_map.get(beat_name, [])

            # Special handling for accents and ghost notes
            if beat_name == "accent":
                result.append({"notes": midi_notes, "velocity": 100})
            elif beat_name == "ghost":
                result.append({"notes": midi_notes, "velocity": 40})
            else:
                result.append({"notes": midi_notes, "velocity": 80})

        return result

    def train(self, rhythm_patterns, epochs=30, batch_size=32):
        """Train the model on rhythm patterns"""
        X, y = self._prepare_training_data(rhythm_patterns)

        if len(X) == 0:
            print("No training data available")
            return

        history = self.model.fit(
            X, y, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=1
        )

        return history

    def _prepare_training_data(self, patterns):
        """Prepare rhythm patterns for training"""
        X, y = [], []

        for pattern in patterns:
            # Convert to integers
            int_pattern = []
            for beat in pattern:
                if isinstance(beat, str) and beat in self.beat_to_int:
                    int_pattern.append(self.beat_to_int[beat])
                elif isinstance(beat, int):
                    int_pattern.append(beat)
                else:
                    int_pattern.append(0)  # Default to rest

            # Create training sequences
            if len(int_pattern) >= self.pattern_length:
                for i in range(len(int_pattern) - self.pattern_length + 1):
                    if i + self.pattern_length < len(int_pattern):
                        X.append(int_pattern[i : i + self.pattern_length])
                        y.append(int_pattern[i + self.pattern_length])

        return np.array(X), np.array(y)

    def analyze_pattern_complexity(self, pattern):
        """Analyze the complexity of a rhythm pattern"""
        unique_elements = len(set(pattern))
        non_rest_ratio = sum(1 for x in pattern if x != 0) / len(pattern)

        # Calculate syncopation (off-beat emphasis)
        syncopation = 0
        strong_beats = [0, 4, 8, 12]  # Downbeats in 4/4 time
        for i, element in enumerate(pattern):
            if element != 0 and i not in strong_beats:
                syncopation += 1

        syncopation_ratio = syncopation / len(pattern)

        return {
            "unique_elements": unique_elements,
            "density": non_rest_ratio,
            "syncopation": syncopation_ratio,
            "complexity_score": (
                unique_elements * 0.3 + non_rest_ratio * 0.4 + syncopation_ratio * 0.3
            ),
        }
