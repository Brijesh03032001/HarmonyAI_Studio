import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, Embedding
from tensorflow.keras.optimizers import Adam
import random


class HarmonyModel:
    """Neural network model for generating chord progressions"""

    def __init__(self, vocab_size=24, embedding_dim=32, lstm_units=64):
        self.vocab_size = vocab_size  # Number of different chord types
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.sequence_length = 8  # Length of chord progression context
        self.model = None
        self.chord_to_int = {}
        self.int_to_chord = {}
        self._build_model()
        self._init_chord_vocabulary()

    def _init_chord_vocabulary(self):
        """Initialize chord vocabulary"""
        chord_types = ["maj", "min", "dim", "aug", "maj7", "min7", "dom7"]
        note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

        chord_vocab = []
        for note in note_names:
            for chord_type in chord_types:
                chord_vocab.append(f"{note}_{chord_type}")

        self.chord_to_int = {chord: i for i, chord in enumerate(chord_vocab)}
        self.int_to_chord = {i: chord for i, chord in enumerate(chord_vocab)}
        self.vocab_size = len(chord_vocab)

    def _build_model(self):
        """Build the chord progression model"""
        self.model = Sequential(
            [
                Embedding(
                    self.vocab_size,
                    self.embedding_dim,
                    input_length=self.sequence_length,
                ),
                LSTM(self.lstm_units, return_sequences=True, dropout=0.2),
                LSTM(self.lstm_units, dropout=0.2),
                Dense(self.lstm_units, activation="relu"),
                Dropout(0.3),
                Dense(self.vocab_size, activation="softmax"),
            ]
        )

        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    def generate(self, length=8, key="C", scale="Major", temperature=1.0):
        """Generate a chord progression"""
        # Define common chord progressions for each key
        progressions = self._get_common_progressions(key, scale)

        if self.model is None or len(self.chord_to_int) == 0:
            # Use rule-based generation if no trained model
            return self._generate_rule_based_progression(
                length, key, scale, progressions
            )

        # Use neural network if available
        return self._generate_neural_progression(
            length, key, scale, temperature, progressions
        )

    def _get_common_progressions(self, key="C", scale="Major"):
        """Get common chord progressions for a key"""
        note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        root_idx = note_names.index(key)

        if scale == "Major":
            # Major scale chord progressions (I-ii-iii-IV-V-vi-vii°)
            scale_chords = [
                (root_idx, "maj"),  # I
                ((root_idx + 2) % 12, "min"),  # ii
                ((root_idx + 4) % 12, "min"),  # iii
                ((root_idx + 5) % 12, "maj"),  # IV
                ((root_idx + 7) % 12, "maj"),  # V
                ((root_idx + 9) % 12, "min"),  # vi
                ((root_idx + 11) % 12, "dim"),  # vii°
            ]
        else:  # Minor scale
            scale_chords = [
                (root_idx, "min"),  # i
                ((root_idx + 2) % 12, "dim"),  # ii°
                ((root_idx + 3) % 12, "maj"),  # III
                ((root_idx + 5) % 12, "min"),  # iv
                ((root_idx + 7) % 12, "min"),  # v
                ((root_idx + 8) % 12, "maj"),  # VI
                ((root_idx + 10) % 12, "maj"),  # VII
            ]

        # Convert to chord names
        chord_names = []
        for note_idx, chord_type in scale_chords:
            chord_name = f"{note_names[note_idx]}_{chord_type}"
            chord_names.append(chord_name)

        return {
            "scale_chords": chord_names,
            "common_progressions": [
                [0, 5, 3, 4],  # I-vi-IV-V
                [0, 3, 4, 0],  # I-IV-V-I
                [5, 3, 0, 4],  # vi-IV-I-V
                [0, 1, 3, 4],  # I-ii-IV-V
            ],
        }

    def _generate_rule_based_progression(self, length, key, scale, progressions):
        """Generate chord progression using music theory rules"""
        scale_chords = progressions["scale_chords"]
        common_patterns = progressions["common_progressions"]

        result = []
        current_chord_idx = 0  # Start with tonic

        for i in range(length):
            if i < len(common_patterns[0]):
                # Use a common progression for the first few chords
                pattern = random.choice(common_patterns)
                chord_idx = pattern[i % len(pattern)]
            else:
                # Apply voice leading rules
                # Prefer chords that are close in the circle of fifths
                possible_next = self._get_next_chord_options(
                    current_chord_idx, scale_chords
                )
                chord_idx = random.choice(possible_next)

            result.append(scale_chords[chord_idx])
            current_chord_idx = chord_idx

        # Convert chord names to note arrays
        return self._chord_names_to_notes(result)

    def _generate_neural_progression(
        self, length, key, scale, temperature, progressions
    ):
        """Generate using neural network"""
        # This would use the trained model - simplified for demo
        return self._generate_rule_based_progression(length, key, scale, progressions)

    def _get_next_chord_options(self, current_idx, scale_chords):
        """Get musically logical next chord options"""
        # Simplified voice leading: prefer chords with common tones
        total_chords = len(scale_chords)

        # Strong progressions (by scale degree):
        strong_moves = {
            0: [3, 4, 5],  # I -> IV, V, vi
            1: [0, 4],  # ii -> I, V
            2: [1, 5],  # iii -> ii, vi
            3: [0, 1, 4],  # IV -> I, ii, V
            4: [0, 5],  # V -> I, vi
            5: [1, 3, 4],  # vi -> ii, IV, V
            6: [0, 4],  # vii° -> I, V
        }

        if current_idx in strong_moves:
            return strong_moves[current_idx]
        else:
            # Default: any chord
            return list(range(total_chords))

    def _chord_names_to_notes(self, chord_names):
        """Convert chord names to arrays of MIDI note numbers"""
        note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

        result = []
        for chord_name in chord_names:
            parts = chord_name.split("_")
            root_name = parts[0]
            chord_type = parts[1] if len(parts) > 1 else "maj"

            root_note = note_names.index(root_name)

            # Define chord intervals
            if chord_type == "maj":
                intervals = [0, 4, 7]
            elif chord_type == "min":
                intervals = [0, 3, 7]
            elif chord_type == "dim":
                intervals = [0, 3, 6]
            elif chord_type == "aug":
                intervals = [0, 4, 8]
            elif chord_type == "maj7":
                intervals = [0, 4, 7, 11]
            elif chord_type == "min7":
                intervals = [0, 3, 7, 10]
            elif chord_type == "dom7":
                intervals = [0, 4, 7, 10]
            else:
                intervals = [0, 4, 7]  # Default to major

            # Convert to MIDI notes (starting from C3 = 48)
            chord_notes = [(root_note + interval) % 12 + 48 for interval in intervals]
            result.append(chord_notes)

        return result

    def train(self, chord_progressions, epochs=50, batch_size=16):
        """Train the model on chord progressions"""
        # Convert chord progressions to integer sequences
        X, y = self._prepare_training_data(chord_progressions)

        if len(X) == 0:
            print("No training data available")
            return

        history = self.model.fit(
            X, y, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=1
        )

        return history

    def _prepare_training_data(self, progressions):
        """Prepare chord progressions for training"""
        X, y = [], []

        for progression in progressions:
            # Convert to integers
            int_progression = []
            for chord in progression:
                if chord in self.chord_to_int:
                    int_progression.append(self.chord_to_int[chord])

            # Create sequences
            if len(int_progression) > self.sequence_length:
                for i in range(len(int_progression) - self.sequence_length):
                    X.append(int_progression[i : i + self.sequence_length])
                    y.append(int_progression[i + self.sequence_length])

        return np.array(X), np.array(y)
