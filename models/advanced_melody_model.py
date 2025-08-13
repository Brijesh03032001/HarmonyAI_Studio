import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
    Attention,
    LayerNormalization,
    MultiHeadAttention,
    Embedding,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import pickle
import os


class AdvancedMelodyModel:
    """Advanced Transformer-based melody generation model with attention mechanisms"""

    def __init__(
        self, vocab_size=128, d_model=256, num_heads=8, num_layers=6, dropout_rate=0.1
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.sequence_length = 64
        self.model = None
        self.note_to_int = {}
        self.int_to_note = {}
        self._build_transformer_model()

    def _build_transformer_model(self):
        """Build a Transformer model for melody generation"""
        # Input layer
        inputs = Input(shape=(self.sequence_length,))

        # Embedding layer
        embedding = Embedding(self.vocab_size, self.d_model)(inputs)

        # Positional encoding
        positions = tf.range(start=0, limit=self.sequence_length, delta=1)
        positions = tf.cast(positions, tf.float32)
        pos_encoding = self._positional_encoding(positions, self.d_model)
        x = embedding + pos_encoding

        # Transformer blocks
        for _ in range(self.num_layers):
            x = self._transformer_block(x)

        # Output layer
        outputs = Dense(self.vocab_size, activation="softmax")(x)

        # Take only the last time step for next note prediction
        outputs = tf.keras.layers.Lambda(lambda x: x[:, -1, :])(outputs)

        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    def _transformer_block(self, x):
        """Single transformer block with multi-head attention"""
        # Multi-head self-attention
        attention_output = MultiHeadAttention(
            num_heads=self.num_heads, key_dim=self.d_model
        )(x, x)
        attention_output = Dropout(self.dropout_rate)(attention_output)
        x1 = LayerNormalization()(x + attention_output)

        # Feed forward network
        ffn_output = Dense(self.d_model * 4, activation="relu")(x1)
        ffn_output = Dense(self.d_model)(ffn_output)
        ffn_output = Dropout(self.dropout_rate)(ffn_output)
        x2 = LayerNormalization()(x1 + ffn_output)

        return x2

    def _positional_encoding(self, positions, d_model):
        """Add positional encoding to embeddings"""
        angle_rads = self._get_angles(
            positions[:, tf.newaxis], tf.range(d_model)[tf.newaxis, :], d_model
        )

        # Apply sin to even indices in the array
        angle_rads = tf.cast(angle_rads, tf.float32)
        sines = tf.math.sin(angle_rads[:, 0::2])
        cosines = tf.math.cos(angle_rads[:, 1::2])

        pos_encoding = tf.concat([sines, cosines], axis=-1)
        pos_encoding = pos_encoding[tf.newaxis, ...]

        return tf.cast(pos_encoding, tf.float32)

    def _get_angles(self, pos, i, d_model):
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
        return pos * angle_rates

    def train_on_custom_data(self, midi_files_path, epochs=100, batch_size=32):
        """Train the model on custom MIDI files"""
        print("Loading and preprocessing MIDI files...")
        sequences = self._load_midi_files(midi_files_path)

        if not sequences:
            print("No valid MIDI files found!")
            return None

        print(f"Loaded {len(sequences)} musical sequences")

        # Prepare training data
        X, y = self._prepare_sequences(sequences)

        if len(X) == 0:
            print("No training data generated!")
            return None

        print(f"Training data shape: X={X.shape}, y={y.shape}")

        # Setup callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ModelCheckpoint("best_melody_model.h5", save_best_only=True),
        ]

        # Train the model
        history = self.model.fit(
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1,
        )

        return history

    def _load_midi_files(self, midi_path):
        """Load and process MIDI files from directory"""
        sequences = []

        try:
            import pretty_midi
            import glob

            midi_files = glob.glob(os.path.join(midi_path, "*.mid")) + glob.glob(
                os.path.join(midi_path, "*.midi")
            )

            for midi_file in midi_files:
                try:
                    midi_data = pretty_midi.PrettyMIDI(midi_file)

                    for instrument in midi_data.instruments:
                        if not instrument.is_drum:
                            notes = []
                            for note in instrument.notes:
                                notes.append(
                                    {
                                        "pitch": note.pitch,
                                        "start": note.start,
                                        "end": note.end,
                                        "velocity": note.velocity,
                                    }
                                )

                            if len(notes) > self.sequence_length:
                                # Convert to sequence of pitches
                                pitch_sequence = [note["pitch"] for note in notes]
                                sequences.append(pitch_sequence)

                except Exception as e:
                    print(f"Error processing {midi_file}: {e}")
                    continue

        except ImportError:
            print("pretty_midi not installed. Using demo data instead.")
            # Fallback to demo data
            sequences = self._generate_demo_sequences()

        return sequences

    def _generate_demo_sequences(self):
        """Generate demo training sequences"""
        sequences = []

        # Generate various musical patterns
        scales = {
            "major": [0, 2, 4, 5, 7, 9, 11],
            "minor": [0, 2, 3, 5, 7, 8, 10],
            "pentatonic": [0, 2, 4, 7, 9],
        }

        for scale_name, intervals in scales.items():
            for root in range(12):  # All 12 keys
                base_notes = [(root + interval) % 12 + 60 for interval in intervals]

                # Generate ascending sequences
                for start_octave in range(3):
                    sequence = []
                    for octave in range(start_octave, start_octave + 3):
                        for note in base_notes:
                            sequence.append(note + octave * 12)
                    sequences.append(sequence[: self.sequence_length + 20])

                # Generate common patterns
                patterns = [
                    [0, 2, 4, 2, 0, 2, 4, 2],  # Ascending-descending
                    [0, 4, 2, 6, 1, 5, 3, 0],  # Arpeggiated
                    [0, 0, 2, 2, 4, 4, 2, 0],  # Repeated notes
                ]

                for pattern in patterns:
                    sequence = []
                    for _ in range(20):  # Repeat pattern
                        for p in pattern:
                            if p < len(base_notes):
                                sequence.append(base_notes[p])
                    sequences.append(sequence)

        return sequences

    def _prepare_sequences(self, sequences):
        """Prepare sequences for training"""
        # Create vocabulary
        all_notes = []
        for seq in sequences:
            all_notes.extend(seq)

        unique_notes = sorted(set(all_notes))
        self.note_to_int = {note: i for i, note in enumerate(unique_notes)}
        self.int_to_note = {i: note for i, note in enumerate(unique_notes)}
        self.vocab_size = len(unique_notes)

        # Rebuild model with correct vocab size
        self._build_transformer_model()

        # Convert sequences to training pairs
        X, y = [], []

        for sequence in sequences:
            int_sequence = [
                self.note_to_int[note] for note in sequence if note in self.note_to_int
            ]

            if len(int_sequence) > self.sequence_length:
                for i in range(len(int_sequence) - self.sequence_length):
                    X.append(int_sequence[i : i + self.sequence_length])
                    y.append(int_sequence[i + self.sequence_length])

        return np.array(X), np.array(y)

    def generate_advanced(self, length=64, temperature=1.0, seed_sequence=None):
        """Generate music using the trained transformer model"""
        if self.model is None or len(self.note_to_int) == 0:
            return self._generate_fallback_sequence(length)

        if seed_sequence is None:
            # Start with a random note from vocabulary
            seed_sequence = [list(self.note_to_int.keys())[0]] * min(
                self.sequence_length, len(self.note_to_int)
            )

        # Convert seed to integers
        current_sequence = [
            self.note_to_int.get(note, 0)
            for note in seed_sequence[-self.sequence_length :]
        ]
        generated = list(seed_sequence)

        for _ in range(length):
            # Pad sequence if needed
            input_sequence = current_sequence[-self.sequence_length :]
            while len(input_sequence) < self.sequence_length:
                input_sequence.insert(0, 0)

            # Predict next note
            prediction_input = np.array([input_sequence])
            predictions = self.model.predict(prediction_input, verbose=0)[0]

            # Apply temperature sampling
            predictions = np.log(predictions + 1e-7) / temperature
            exp_preds = np.exp(predictions)
            predictions = exp_preds / np.sum(exp_preds)

            # Sample next note
            next_note_int = np.random.choice(len(predictions), p=predictions)
            next_note = self.int_to_note.get(next_note_int, 60)

            generated.append(next_note)
            current_sequence.append(next_note_int)

        return generated

    def _generate_fallback_sequence(self, length):
        """Fallback generation when model isn't trained"""
        base_notes = [60, 62, 64, 65, 67, 69, 71, 72]  # C major scale
        sequence = []

        for i in range(length):
            # Simple random walk in scale
            if i == 0:
                note = base_notes[0]
            else:
                current_idx = (
                    base_notes.index(sequence[-1]) if sequence[-1] in base_notes else 0
                )
                step = np.random.choice([-1, 0, 1], p=[0.3, 0.4, 0.3])
                new_idx = max(0, min(len(base_notes) - 1, current_idx + step))
                note = base_notes[new_idx]

            sequence.append(note)

        return sequence

    def save_model(self, filepath):
        """Save the trained model and vocabulary"""
        if self.model:
            self.model.save_weights(filepath + "_transformer_weights.h5")

        # Save vocabulary and config
        config = {
            "note_to_int": self.note_to_int,
            "int_to_note": self.int_to_note,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
        }

        with open(filepath + "_config.pkl", "wb") as f:
            pickle.dump(config, f)

    def load_model(self, filepath):
        """Load a trained model"""
        try:
            # Load config
            with open(filepath + "_config.pkl", "rb") as f:
                config = pickle.load(f)

            self.note_to_int = config["note_to_int"]
            self.int_to_note = config["int_to_note"]
            self.vocab_size = config["vocab_size"]
            self.d_model = config["d_model"]
            self.num_heads = config["num_heads"]
            self.num_layers = config["num_layers"]

            # Rebuild and load model
            self._build_transformer_model()
            self.model.load_weights(filepath + "_transformer_weights.h5")
            return True

        except Exception as e:
            print(f"Error loading model: {e}")
            return False
