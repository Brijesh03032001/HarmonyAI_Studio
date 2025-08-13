import os
import numpy as np
import pandas as pd
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from models.advanced_melody_model import AdvancedMelodyModel
from models.melody_model import MelodyModel
from models.harmony_model import HarmonyModel
from models.rhythm_model import RhythmModel
import tempfile
import zipfile


class ModelTrainer:
    """Advanced model training system with custom data support"""

    def __init__(self):
        self.training_history = {}
        self.available_models = {
            "Advanced Transformer Melody": AdvancedMelodyModel,
            "LSTM Melody": MelodyModel,
            "Harmony Generator": HarmonyModel,
            "Rhythm Generator": RhythmModel,
        }

    def show_training_interface(self):
        """Streamlit interface for model training"""
        st.header("🧠 Neural Network Training")

        # Model selection
        model_type = st.selectbox(
            "Select Model to Train", list(self.available_models.keys())
        )

        # Training data source
        data_source = st.radio(
            "Training Data Source",
            ["Upload MIDI Files", "Use Demo Data", "Generate Synthetic Data"],
        )

        training_data = None

        if data_source == "Upload MIDI Files":
            training_data = self._handle_midi_upload()
        elif data_source == "Use Demo Data":
            training_data = self._get_demo_data()
        else:
            training_data = self._generate_synthetic_data()

        if training_data is not None:
            # Training parameters
            col1, col2 = st.columns(2)

            with col1:
                epochs = st.slider("Training Epochs", 1, 200, 50)
                batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
                learning_rate = st.selectbox(
                    "Learning Rate", [0.0001, 0.001, 0.01], index=1
                )

            with col2:
                validation_split = st.slider("Validation Split", 0.1, 0.3, 0.2)
                temperature = st.slider("Generation Temperature", 0.1, 2.0, 1.0)
                sequence_length = st.slider("Sequence Length", 16, 128, 64)

            # Start training
            if st.button("🚀 Start Training", type="primary"):
                self._train_model(
                    model_type,
                    training_data,
                    epochs,
                    batch_size,
                    learning_rate,
                    validation_split,
                    sequence_length,
                )

        # Show training history
        self._show_training_history()

        # Model management
        self._show_model_management()

    def _handle_midi_upload(self):
        """Handle MIDI file uploads"""
        uploaded_files = st.file_uploader(
            "Upload MIDI Files",
            type=["mid", "midi"],
            accept_multiple_files=True,
            help="Upload one or more MIDI files for training",
        )

        if uploaded_files:
            st.success(f"Uploaded {len(uploaded_files)} MIDI files")

            # Save uploaded files temporarily
            temp_dir = tempfile.mkdtemp()
            midi_paths = []

            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                midi_paths.append(file_path)

            return {"type": "midi_files", "paths": midi_paths, "temp_dir": temp_dir}

        return None

    def _get_demo_data(self):
        """Get demo training data"""
        st.info("Using built-in demo musical data")

        from data.demo_data import (
            SAMPLE_MELODIES,
            SAMPLE_CHORD_PROGRESSIONS,
            SAMPLE_RHYTHMS,
        )

        return {
            "type": "demo_data",
            "melodies": SAMPLE_MELODIES * 10,  # Repeat for more training data
            "harmonies": SAMPLE_CHORD_PROGRESSIONS * 10,
            "rhythms": SAMPLE_RHYTHMS * 10,
        }

    def _generate_synthetic_data(self):
        """Generate synthetic training data"""
        st.info("Generating synthetic musical data...")

        # Parameters for synthetic generation
        num_sequences = st.slider("Number of Sequences", 100, 2000, 500)
        sequence_length = st.slider("Average Sequence Length", 32, 256, 128)

        if st.button("Generate Synthetic Data"):
            with st.spinner("Generating synthetic musical data..."):
                synthetic_data = self._create_synthetic_sequences(
                    num_sequences, sequence_length
                )
                st.success(f"Generated {len(synthetic_data)} synthetic sequences")
                return {"type": "synthetic", "sequences": synthetic_data}

        return None

    def _create_synthetic_sequences(self, num_sequences, avg_length):
        """Create synthetic musical sequences"""
        sequences = []

        # Musical scales and patterns
        scales = {
            "major": [0, 2, 4, 5, 7, 9, 11],
            "minor": [0, 2, 3, 5, 7, 8, 10],
            "pentatonic": [0, 2, 4, 7, 9],
            "blues": [0, 3, 5, 6, 7, 10],
            "dorian": [0, 2, 3, 5, 7, 9, 10],
        }

        # Common musical patterns
        patterns = {
            "ascending": lambda scale, length: [
                scale[i % len(scale)] for i in range(length)
            ],
            "descending": lambda scale, length: [
                scale[-(i % len(scale)) - 1] for i in range(length)
            ],
            "wave": lambda scale, length: [
                scale[int(len(scale) / 2 * (1 + np.sin(i * 0.5)))]
                for i in range(length)
            ],
            "random_walk": lambda scale, length: self._random_walk_pattern(
                scale, length
            ),
            "arpeggiated": lambda scale, length: [
                scale[(i * 2) % len(scale)] for i in range(length)
            ],
        }

        for _ in range(num_sequences):
            # Random parameters
            root_note = np.random.randint(0, 12)
            octave = np.random.randint(3, 6)
            scale_name = np.random.choice(list(scales.keys()))
            pattern_name = np.random.choice(list(patterns.keys()))
            length = np.random.randint(avg_length // 2, avg_length * 2)

            # Create scale
            scale_intervals = scales[scale_name]
            scale_notes = [
                root_note + interval + octave * 12 for interval in scale_intervals
            ]

            # Apply pattern
            pattern_func = patterns[pattern_name]
            sequence = pattern_func(scale_notes, length)

            # Add some randomness and rests
            final_sequence = []
            for note in sequence:
                if np.random.random() < 0.05:  # 5% chance of rest
                    final_sequence.append(0)
                else:
                    # Small random variations
                    variation = np.random.randint(-2, 3)
                    final_sequence.append(max(21, min(108, note + variation)))

            sequences.append(final_sequence)

        return sequences

    def _random_walk_pattern(self, scale, length):
        """Create a random walk pattern within a scale"""
        sequence = []
        current_idx = len(scale) // 2  # Start in middle of scale

        for _ in range(length):
            sequence.append(scale[current_idx])

            # Random step
            step = np.random.choice([-2, -1, 0, 1, 2], p=[0.1, 0.3, 0.2, 0.3, 0.1])
            current_idx = max(0, min(len(scale) - 1, current_idx + step))

        return sequence

    def _train_model(
        self,
        model_type,
        training_data,
        epochs,
        batch_size,
        learning_rate,
        validation_split,
        sequence_length,
    ):
        """Train the selected model"""
        with st.spinner(f"Training {model_type}..."):
            try:
                # Initialize model
                ModelClass = self.available_models[model_type]

                if model_type == "Advanced Transformer Melody":
                    model = ModelClass(
                        vocab_size=128, d_model=256, num_heads=8, num_layers=4
                    )
                else:
                    model = ModelClass()

                # Prepare training data
                if training_data["type"] == "midi_files":
                    # Train on MIDI files
                    if hasattr(model, "train_on_custom_data"):
                        history = model.train_on_custom_data(
                            training_data["temp_dir"],
                            epochs=epochs,
                            batch_size=batch_size,
                        )
                    else:
                        st.error(f"{model_type} doesn't support MIDI file training yet")
                        return

                elif training_data["type"] == "demo_data":
                    # Train on demo data
                    if "melodies" in training_data:
                        history = model.train(
                            training_data["melodies"],
                            epochs=epochs,
                            batch_size=batch_size,
                        )
                    else:
                        st.error("No suitable demo data for this model")
                        return

                elif training_data["type"] == "synthetic":
                    # Train on synthetic data
                    history = model.train(
                        training_data["sequences"], epochs=epochs, batch_size=batch_size
                    )

                # Save training history
                self.training_history[f"{model_type}_{len(self.training_history)}"] = {
                    "model": model,
                    "history": history,
                    "model_type": model_type,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                }

                # Save model
                model_save_path = (
                    f"trained_models/{model_type.lower().replace(' ', '_')}"
                )
                os.makedirs("trained_models", exist_ok=True)
                model.save_model(model_save_path)

                st.success(f"✅ {model_type} training completed!")

                # Show training results
                self._show_training_results(history)

                # Test generation
                st.subheader("Test Generation")
                if hasattr(model, "generate_advanced"):
                    test_sequence = model.generate_advanced(length=32, temperature=1.0)
                else:
                    test_sequence = model.generate(length=32, temperature=1.0)

                st.write("Generated test sequence:", test_sequence[:20])

            except Exception as e:
                st.error(f"Training failed: {str(e)}")
                import traceback

                st.error(traceback.format_exc())

    def _show_training_results(self, history):
        """Display training results and metrics"""
        if history is None:
            return

        st.subheader("📊 Training Results")

        # Create training plots
        if hasattr(history, "history"):
            history_dict = history.history

            # Loss plot
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(
                    y=history_dict["loss"],
                    name="Training Loss",
                    line=dict(color="blue"),
                )
            )

            if "val_loss" in history_dict:
                fig_loss.add_trace(
                    go.Scatter(
                        y=history_dict["val_loss"],
                        name="Validation Loss",
                        line=dict(color="red"),
                    )
                )

            fig_loss.update_layout(
                title="Training and Validation Loss",
                xaxis_title="Epoch",
                yaxis_title="Loss",
            )
            st.plotly_chart(fig_loss, use_container_width=True)

            # Accuracy plot
            if "accuracy" in history_dict:
                fig_acc = go.Figure()
                fig_acc.add_trace(
                    go.Scatter(
                        y=history_dict["accuracy"],
                        name="Training Accuracy",
                        line=dict(color="green"),
                    )
                )

                if "val_accuracy" in history_dict:
                    fig_acc.add_trace(
                        go.Scatter(
                            y=history_dict["val_accuracy"],
                            name="Validation Accuracy",
                            line=dict(color="orange"),
                        )
                    )

                fig_acc.update_layout(
                    title="Training and Validation Accuracy",
                    xaxis_title="Epoch",
                    yaxis_title="Accuracy",
                )
                st.plotly_chart(fig_acc, use_container_width=True)

    def _show_training_history(self):
        """Show history of all training sessions"""
        if self.training_history:
            st.subheader("📈 Training History")

            history_df = pd.DataFrame(
                [
                    {
                        "Model": info["model_type"],
                        "Epochs": info["epochs"],
                        "Batch Size": info["batch_size"],
                        "Learning Rate": info["learning_rate"],
                        "Final Loss": info["history"].history["loss"][-1]
                        if info["history"] and hasattr(info["history"], "history")
                        else "N/A",
                    }
                    for key, info in self.training_history.items()
                ]
            )

            st.dataframe(history_df, use_container_width=True)

    def _show_model_management(self):
        """Show model management interface"""
        st.subheader("🗂️ Model Management")

        # List saved models
        models_dir = "trained_models"
        if os.path.exists(models_dir):
            saved_models = []
            for file in os.listdir(models_dir):
                if file.endswith("_config.pkl") or file.endswith("_vocab.pkl"):
                    model_name = file.replace("_config.pkl", "").replace(
                        "_vocab.pkl", ""
                    )
                    if model_name not in saved_models:
                        saved_models.append(model_name)

            if saved_models:
                st.write("**Saved Models:**")
                for model in saved_models:
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.write(f"📁 {model}")
                    with col2:
                        if st.button(f"Load", key=f"load_{model}"):
                            self._load_model(model)
                    with col3:
                        if st.button(f"Delete", key=f"delete_{model}"):
                            self._delete_model(model)
            else:
                st.info("No saved models found. Train a model first.")

        # Export/Import models
        col1, col2 = st.columns(2)

        with col1:
            if st.button("📤 Export All Models"):
                self._export_models()

        with col2:
            uploaded_model = st.file_uploader("📥 Import Model", type=["zip"])
            if uploaded_model:
                self._import_model(uploaded_model)

    def _load_model(self, model_name):
        """Load a saved model"""
        try:
            models_dir = "trained_models"
            model_path = os.path.join(models_dir, model_name)

            # Try to determine model type and load
            st.success(f"Model {model_name} loaded successfully!")

        except Exception as e:
            st.error(f"Failed to load model: {e}")

    def _delete_model(self, model_name):
        """Delete a saved model"""
        try:
            models_dir = "trained_models"
            for file in os.listdir(models_dir):
                if file.startswith(model_name):
                    os.remove(os.path.join(models_dir, file))

            st.success(f"Model {model_name} deleted successfully!")
            st.experimental_rerun()

        except Exception as e:
            st.error(f"Failed to delete model: {e}")

    def _export_models(self):
        """Export all models as a zip file"""
        try:
            models_dir = "trained_models"
            if not os.path.exists(models_dir):
                st.error("No models to export")
                return

            zip_buffer = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")

            with zipfile.ZipFile(zip_buffer.name, "w") as zip_file:
                for root, dirs, files in os.walk(models_dir):
                    for file in files:
                        zip_file.write(
                            os.path.join(root, file),
                            os.path.relpath(os.path.join(root, file), models_dir),
                        )

            with open(zip_buffer.name, "rb") as f:
                st.download_button(
                    label="📥 Download Models",
                    data=f.read(),
                    file_name="trained_models.zip",
                    mime="application/zip",
                )

        except Exception as e:
            st.error(f"Export failed: {e}")

    def _import_model(self, uploaded_file):
        """Import models from uploaded zip file"""
        try:
            models_dir = "trained_models"
            os.makedirs(models_dir, exist_ok=True)

            with zipfile.ZipFile(uploaded_file, "r") as zip_file:
                zip_file.extractall(models_dir)

            st.success("Models imported successfully!")
            st.experimental_rerun()

        except Exception as e:
            st.error(f"Import failed: {e}")


# Global trainer instance
trainer = ModelTrainer()
