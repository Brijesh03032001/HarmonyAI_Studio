import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding, Input
from tensorflow.keras.optimizers import Adam
import random
import pickle
import os


class MelodyModel:
    """LSTM-based melody generation model"""

    def __init__(self, vocab_size=128, embedding_dim=64, lstm_units=128):
        self.vocab_size = vocab_size  # MIDI note range 0-127
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.sequence_length = 32
        self.model = None
        self.note_to_int = {}
        self.int_to_note = {}
        self._build_model()

    def _build_model(self):
        """Build the LSTM model architecture"""
        self.model = Sequential(
            [
                Embedding(
                    self.vocab_size,
                    self.embedding_dim,
                    input_length=self.sequence_length,
                ),
                LSTM(
                    self.lstm_units,
                    return_sequences=True,
                    dropout=0.2,
                    recurrent_dropout=0.2,
                ),
                LSTM(self.lstm_units, dropout=0.2, recurrent_dropout=0.2),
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

    def prepare_training_data(self, note_sequences):
        """Prepare sequences for training"""
        # Flatten all sequences
        all_notes = []
        for sequence in note_sequences:
            all_notes.extend(sequence)

        # Create vocabulary
        unique_notes = sorted(set(all_notes))
        self.note_to_int = {note: i for i, note in enumerate(unique_notes)}
        self.int_to_note = {i: note for i, note in enumerate(unique_notes)}

        # Convert to integer sequences
        int_sequences = []
        for sequence in note_sequences:
            int_seq = [
                self.note_to_int[note] for note in sequence if note in self.note_to_int
            ]
            int_sequences.append(int_seq)

        # Create training pairs
        X, y = [], []
        for sequence in int_sequences:
            for i in range(len(sequence) - self.sequence_length):
                X.append(sequence[i : i + self.sequence_length])
                y.append(sequence[i + self.sequence_length])

        return np.array(X), np.array(y)

    def train(self, note_sequences, epochs=50, batch_size=32):
        """Train the model on note sequences"""
        X, y = self.prepare_training_data(note_sequences)

        if len(X) == 0:
            print("No training data available")
            return

        # Update vocab size if needed
        self.vocab_size = len(self.note_to_int)
        self._build_model()

        history = self.model.fit(
            X, y, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=1
        )

        return history

    def generate(
        self, length=64, temperature=1.0, key="C", scale="Major", seed_sequence=None
    ):
        """Generate a melody sequence"""
        if self.model is None:
            # Use pre-trained weights or generate random melody
            return self._generate_random_melody(length, key, scale)

        if seed_sequence is None:
            # Start with a random sequence
            seed_sequence = self._create_seed_sequence(key, scale)

        # Convert seed to integers
        if len(self.note_to_int) == 0:
            return self._generate_random_melody(length, key, scale)

        generated = list(seed_sequence)
        current_sequence = [
            self.note_to_int.get(note, 0)
            for note in seed_sequence[-self.sequence_length :]
        ]

        for _ in range(length):
            # Pad sequence if too short
            while len(current_sequence) < self.sequence_length:
                current_sequence.insert(0, 0)

            # Predict next note
            prediction_input = np.array([current_sequence[-self.sequence_length :]])
            predictions = self.model.predict(prediction_input, verbose=0)[0]

            # Apply temperature
            predictions = np.log(predictions + 1e-7) / temperature
            exp_preds = np.exp(predictions)
            predictions = exp_preds / np.sum(exp_preds)

            # Sample next note
            next_note_int = np.random.choice(len(predictions), p=predictions)
            next_note = self.int_to_note.get(next_note_int, 60)

            generated.append(next_note)
            current_sequence.append(next_note_int)

        return generated

    def _create_seed_sequence(self, key="C", scale="Major"):
        """Create a seed sequence based on key and scale"""
        note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        scales = {
            "Major": [0, 2, 4, 5, 7, 9, 11],
            "Minor": [0, 2, 3, 5, 7, 8, 10],
            "Dorian": [0, 2, 3, 5, 7, 9, 10],
            "Mixolydian": [0, 2, 4, 5, 7, 9, 10],
            "Pentatonic": [0, 2, 4, 7, 9],
        }

        root_note = note_names.index(key)
        scale_intervals = scales.get(scale, scales["Major"])
        scale_notes = [
            (root_note + interval) % 12 + 60 for interval in scale_intervals
        ]  # Start at middle C

        # Create a simple ascending pattern
        seed = []
        for i in range(min(8, self.sequence_length)):
            seed.append(scale_notes[i % len(scale_notes)])

        return seed

    def _generate_random_melody(self, length, key="C", scale="Major"):
        """Generate a random melody when no trained model is available"""
        note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        scales = {
            "Major": [0, 2, 4, 5, 7, 9, 11],
            "Minor": [0, 2, 3, 5, 7, 8, 10],
            "Dorian": [0, 2, 3, 5, 7, 9, 10],
            "Mixolydian": [0, 2, 4, 5, 7, 9, 10],
            "Pentatonic": [0, 2, 4, 7, 9],
        }

        root_note = note_names.index(key)
        scale_intervals = scales.get(scale, scales["Major"])
        scale_notes = [
            (root_note + interval) % 12 + 60 for interval in scale_intervals
        ]  # Middle C octave

        # Add notes from adjacent octaves
        all_scale_notes = []
        for octave in range(3):  # 3 octaves
            for note in scale_notes:
                all_scale_notes.append(note + (octave - 1) * 12)

        # Generate melody with some musical logic
        melody = []
        current_note_idx = len(all_scale_notes) // 2  # Start in middle

        for i in range(length):
            # Add some randomness but prefer stepwise motion
            step = random.choice([-2, -1, -1, 0, 0, 1, 1, 2])  # Bias toward small steps
            current_note_idx = max(
                0, min(len(all_scale_notes) - 1, current_note_idx + step)
            )

            # Occasionally add rests
            if random.random() < 0.1:
                melody.append(0)  # Rest
            else:
                melody.append(all_scale_notes[current_note_idx])

        return melody

    def save_model(self, filepath):
        """Save the trained model"""
        if self.model:
            self.model.save_weights(filepath + "_weights.h5")

        # Save vocabulary
        vocab_data = {
            "note_to_int": self.note_to_int,
            "int_to_note": self.int_to_note,
            "vocab_size": self.vocab_size,
        }
        with open(filepath + "_vocab.pkl", "wb") as f:
            pickle.dump(vocab_data, f)

    def load_model(self, filepath):
        """Load a trained model"""
        try:
            # Load vocabulary
            with open(filepath + "_vocab.pkl", "rb") as f:
                vocab_data = pickle.load(f)

            self.note_to_int = vocab_data["note_to_int"]
            self.int_to_note = vocab_data["int_to_note"]
            self.vocab_size = vocab_data["vocab_size"]

            # Rebuild and load model
            self._build_model()
            self.model.load_weights(filepath + "_weights.h5")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
