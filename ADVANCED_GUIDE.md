# 🚀 Advanced Features Guide

This guide explains how to use the sophisticated neural networks, custom training, MIDI export, and advanced synthesis features.

## 🧠 1. Sophisticated Neural Networks

### Transformer-Based Melody Model

The `AdvancedMelodyModel` uses a Transformer architecture with attention mechanisms:

```python
from models.advanced_melody_model import AdvancedMelodyModel

# Initialize advanced model
model = AdvancedMelodyModel(
    vocab_size=128,      # MIDI note range
    d_model=256,         # Model dimension
    num_heads=8,         # Attention heads
    num_layers=6,        # Transformer layers
    dropout_rate=0.1     # Regularization
)

# Generate advanced melody
melody = model.generate_advanced(
    length=64,
    temperature=1.2,
    key='Dm',
    scale='Minor'
)
```

**Key Features:**
- Multi-head self-attention for long-term dependencies
- Positional encoding for sequence awareness
- Advanced sampling with temperature control
- Scale and key-aware generation

### How to Train Your Own Models

#### 1. Prepare Training Data

```python
# Option 1: Use MIDI files
midi_files_path = "path/to/your/midi/files"
history = model.train_on_custom_data(
    midi_files_path=midi_files_path,
    epochs=100,
    batch_size=32
)

# Option 2: Use custom sequences
training_sequences = [
    [60, 62, 64, 65, 67, 69, 71, 72],  # C major scale
    [60, 63, 65, 67, 70, 72, 75, 77],  # C minor pentatonic
    # ... more sequences
]

history = model.train(
    training_sequences,
    epochs=50,
    batch_size=16
)
```

#### 2. Training Parameters

- **Epochs**: 50-200 (start with 50, increase if loss keeps decreasing)
- **Batch Size**: 16-64 (depends on your hardware)
- **Learning Rate**: 0.001 (default), try 0.0001 for fine-tuning
- **Validation Split**: 0.2 (20% for validation)

#### 3. Monitor Training

```python
# Plot training progress
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.show()
```

#### 4. Save and Load Models

```python
# Save trained model
model.save_model('my_trained_model')

# Load model later
model.load_model('my_trained_model')
```

## 🎵 2. MIDI Export with Custom Instruments

### Basic MIDI Export

```python
from utils.midi_exporter import midi_exporter

# Create MIDI from generated sequences
midi_data = midi_exporter.create_advanced_midi(
    melody=generated_melody,
    harmony=generated_chords,
    rhythm=generated_rhythm,
    melody_instrument='Acoustic Grand Piano',
    harmony_instrument='Electric Piano',
    drum_kit='Standard Kit',
    tempo=120,
    title="My Generated Song"
)

# Export to file
filename = midi_exporter.export_to_file(midi_data, "my_song.mid")
```

### Advanced MIDI Features

```python
# Custom instrument mapping
custom_instruments = {
    'Lead Synth': 80,      # Synth Lead
    'Bass Synth': 81,      # Synth Bass
    'Pad': 88,             # Synth Pad
    'Strings': 48          # String Ensemble
}

# Multi-track composition
midi_data = midi_exporter.create_advanced_midi(
    melody=melody_track,
    harmony=chord_progression,
    rhythm=drum_pattern,
    melody_instrument='Lead Synth',
    harmony_instrument='Pad',
    drum_kit='Electronic Kit',
    tempo=128,
    time_signature=(4, 4),
    key_signature=0,       # C major
    title="Electronic Composition"
)

# Analyze MIDI complexity
analysis = midi_exporter.analyze_midi_complexity(midi_data)
print(f"Pitch entropy: {analysis['pitch_entropy']}")
print(f"Rhythm complexity: {analysis['rhythm_complexity']}")
```

## 🎛️ 3. Advanced Audio Synthesis

### Synthesis Methods

The advanced synthesizer supports multiple synthesis techniques:

#### Additive Synthesis
```python
from utils.advanced_synthesizer import advanced_synthesizer

# Create custom instrument with additive synthesis
piano_preset = {
    'method': 'Additive Synthesis',
    'harmonics': [1.0, 0.5, 0.25, 0.125, 0.0625],
    'attack': 0.01,
    'decay': 0.3,
    'sustain': 0.7,
    'release': 1.0,
    'filter_cutoff': 2000,
    'filter_resonance': 0.5
}

# Synthesize note
audio = advanced_synthesizer.synthesize_note(
    frequency=440,  # A4
    duration=2.0,
    velocity=80,
    instrument='Piano'
)
```

#### FM Synthesis
```python
# Create FM synth lead
fm_lead = {
    'method': 'FM Synthesis',
    'carrier_freq': 1.0,
    'modulator_freq': 2.0,
    'modulation_index': 5.0,
    'attack': 0.05,
    'decay': 0.2,
    'sustain': 0.6,
    'release': 0.3
}

advanced_synthesizer.create_custom_instrument('FM Lead', 'FM Synthesis', fm_lead)
```

#### Physical Modeling
```python
# Guitar-like plucked string
guitar_preset = {
    'method': 'Physical Modeling',
    'damping': 0.995,
    'attack': 0.01,
    'decay': 0.1,
    'sustain': 0.8,
    'release': 0.5
}
```

### Audio Effects

```python
# Add effects to instruments
effects_preset = {
    'method': 'Subtractive Synthesis',
    'distortion': 0.3,    # Overdrive effect
    'reverb': 0.4,        # Reverb amount
    'chorus': 0.2,        # Chorus effect
    'filter_cutoff': 1500,
    'filter_resonance': 0.7
}
```

### Custom Synthesis Pipeline

```python
# Create complete synthesis chain
def create_epic_lead():
    return {
        'method': 'FM Synthesis',
        'carrier_freq': 1.0,
        'modulator_freq': 3.14,
        'modulation_index': 8.0,
        'attack': 0.1,
        'decay': 0.3,
        'sustain': 0.7,
        'release': 0.5,
        'filter_cutoff': 2500,
        'filter_resonance': 0.8,
        'distortion': 0.2,
        'reverb': 0.3,
        'chorus': 0.15
    }

# Register custom instrument
advanced_synthesizer.create_custom_instrument('Epic Lead', 'FM Synthesis', create_epic_lead())

# Use in composition
epic_audio = advanced_synthesizer.synthesize_sequence(
    melody_sequence,
    instrument='Epic Lead',
    tempo=140
)
```

## 🎯 4. Complete Workflow Example

Here's a complete workflow from training to final export:

```python
# 1. Train a custom model
from models.advanced_melody_model import AdvancedMelodyModel

model = AdvancedMelodyModel()
model.train_on_custom_data("my_midi_collection/", epochs=100)
model.save_model("my_epic_model")

# 2. Generate music
melody = model.generate_advanced(length=128, temperature=1.3, key='Em', scale='Minor')
harmony = generate_dark_chord_progression(32, 'Em')
rhythm = generate_epic_drums(128)

# 3. Create custom instruments
advanced_synthesizer.create_custom_instrument('Dark Lead', 'FM Synthesis', {
    'method': 'FM Synthesis',
    'modulation_index': 10.0,
    'distortion': 0.4,
    'reverb': 0.5
})

# 4. Synthesize audio
lead_audio = advanced_synthesizer.synthesize_sequence(melody, 'Dark Lead', 140)
bass_audio = advanced_synthesizer.synthesize_sequence(harmony, 'Bass Synth', 140)

# 5. Export MIDI
midi_data = midi_exporter.create_advanced_midi(
    melody=melody,
    harmony=harmony,
    rhythm=rhythm,
    tempo=140,
    title="Epic Dark Composition"
)

# 6. Save everything
midi_exporter.export_to_file(midi_data, "epic_composition.mid")
# Save audio to file (would need additional audio export functionality)
```

## 🎚️ 5. Parameter Tuning Guide

### Neural Network Parameters

| Parameter | Low Value | Medium Value | High Value | Effect |
|-----------|-----------|--------------|------------|---------|
| Temperature | 0.5 | 1.0 | 2.0 | Creativity/Randomness |
| Learning Rate | 0.0001 | 0.001 | 0.01 | Training Speed |
| Batch Size | 8 | 32 | 128 | Memory vs Stability |
| Model Dimension | 128 | 256 | 512 | Model Capacity |

### Synthesis Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| Attack | 0.01-2.0s | Note start time |
| Decay | 0.01-2.0s | Peak to sustain time |
| Sustain | 0.0-1.0 | Sustained amplitude |
| Release | 0.01-3.0s | Note end time |
| Filter Cutoff | 100-8000Hz | Brightness |
| Resonance | 0.0-1.0 | Filter emphasis |

### Musical Parameters

| Parameter | Values | Description |
|-----------|--------|-------------|
| Sequence Length | 16-256 | Number of notes |
| Tempo | 60-200 BPM | Speed |
| Key | C, C#, D, etc. | Tonal center |
| Scale | Major, Minor, etc. | Note collection |

## 🔧 6. Troubleshooting

### Common Issues

**Model won't train:**
- Check if you have enough training data (>100 sequences)
- Reduce batch size if you get memory errors
- Lower learning rate if loss explodes

**Generated music sounds bad:**
- Try different temperature values (0.8-1.5)
- Ensure your training data is good quality
- Check that your model has enough capacity

**MIDI export fails:**
- Make sure pretty_midi is installed: `pip install pretty_midi`
- Check that note values are in valid MIDI range (21-108)
- Verify sequence formats are correct

**Audio synthesis is slow:**
- Reduce sample rate for faster processing
- Use simpler synthesis methods
- Generate shorter sequences for testing

### Performance Tips

1. **Use GPU for training**: Install TensorFlow-GPU if you have a NVIDIA GPU
2. **Optimize batch sizes**: Find the largest batch size that fits in memory
3. **Cache generated audio**: Store synthesized audio to avoid re-computation
4. **Use multiprocessing**: Process multiple tracks simultaneously

This guide should help you get started with the advanced features. Experiment with different combinations to create unique musical styles!
