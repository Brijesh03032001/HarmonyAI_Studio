# Music Generation with Neural Networks

A Python-based music generation application using neural networks and AI-inspired algorithms to create melodies, harmonies, and rhythms. This project provides both a simplified demo version and a full neural network implementation for advanced music generation.

## 🎵 Features

- **AI-Powered Music Generation**: Generate melodies, harmonies, and rhythms using neural networks
- **Real-time Audio Synthesis**: Convert musical sequences to audio with sine wave synthesis
- **Interactive Web Interface**: Streamlit-based frontend for easy interaction
- **Multiple Generation Models**: Support for melody, harmony, rhythm, and full composition
- **Customizable Parameters**: Control creativity, tempo, key, and scale
- **Audio Visualization**: Real-time waveform display
- **Multiple Musical Styles**: Support for different scales and musical modes

## 🚀 Quick Start

1. **Clone and Setup**:
   ```bash
   cd /path/to/project
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Demo Application**:
   ```bash
   streamlit run app_simple.py
   ```

4. **Open in Browser**: 
   Navigate to `http://localhost:8501`

## 📁 Project Structure

```
songAudio/
├── app.py                 # Full neural network application
├── app_simple.py          # Simplified demo version
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── models/               # Neural network models
│   ├── __init__.py
│   ├── melody_model.py   # LSTM melody generator
│   ├── harmony_model.py  # Chord progression generator
│   └── rhythm_model.py   # CNN rhythm pattern generator
├── utils/                # Utility functions
│   ├── __init__.py
│   ├── audio_processor.py # Audio processing and synthesis
│   └── midi_generator.py  # MIDI file generation
├── data/                 # Training data and demos
│   └── demo_data.py      # Sample musical data
└── .github/
    └── copilot-instructions.md
```

## 🎹 How to Use

### Demo Application (app_simple.py)

1. **Select Generator Type**:
   - Melody Generator: Creates melodic sequences
   - Harmony Generator: Generates chord progressions
   - Rhythm Generator: Creates drum patterns
   - Full Composition: Combines all elements

2. **Adjust Parameters**:
   - **Sequence Length**: Number of notes/beats to generate (8-64)
   - **Creativity**: Controls randomness and variation (0.1-2.0)
   - **Tempo**: Speed in beats per minute (60-180)
   - **Key**: Musical key (C, C#, D, etc.)
   - **Scale**: Musical scale (Major, Minor, Pentatonic, etc.)

3. **Generate Music**:
   - Click "Generate Music" button
   - Listen to the generated audio
   - View the waveform visualization

### Full Neural Network Application (app.py)

For advanced features with trained neural networks:
```bash
streamlit run app.py
```

## 🧠 Models and Algorithms

### Melody Generator
- **Architecture**: LSTM (Long Short-Term Memory) neural network
- **Input**: Musical sequences in MIDI format
- **Output**: Generated melodic lines with musical coherence
- **Features**: Scale-aware generation, customizable creativity

### Harmony Generator  
- **Architecture**: Rule-based system with neural network option
- **Input**: Key and scale information
- **Output**: Chord progressions following music theory
- **Features**: Common progressions, voice leading, modulation

### Rhythm Generator
- **Architecture**: CNN (Convolutional Neural Network)
- **Input**: Rhythm patterns and style parameters
- **Output**: Drum patterns with realistic timing
- **Features**: Multiple styles (rock, jazz, electronic, etc.)

### Audio Synthesis
- **Method**: Sine wave synthesis with envelope shaping
- **Features**: MIDI to audio conversion, real-time playback
- **Future**: Integration with advanced synthesis techniques

## 🎼 Musical Theory Integration

The application incorporates fundamental music theory:

- **Scales**: Major, Minor, Dorian, Mixolydian, Pentatonic, Blues
- **Chord Progressions**: Common patterns (I-vi-IV-V, ii-V-I, etc.)
- **Voice Leading**: Smooth transitions between chords
- **Rhythm Patterns**: Style-specific drum patterns
- **Key Relationships**: Circle of fifths progression

## 🔧 Technical Requirements

- **Python**: 3.8 or higher
- **Core Dependencies**:
  - streamlit (web interface)
  - numpy (numerical computing)
  - matplotlib (visualization)
  - plotly (interactive plots)

- **Optional Dependencies** (for full neural network features):
  - tensorflow (neural networks)
  - librosa (audio analysis)
  - pretty_midi (MIDI processing)
  - soundfile (audio I/O)

## 🎯 Usage Examples

### Generate a C Major Melody
```python
from models.melody_model import MelodyModel

melody_gen = MelodyModel()
melody = melody_gen.generate(length=32, key='C', scale='Major')
print(f"Generated melody: {melody}")
```

### Create a Chord Progression
```python
from models.harmony_model import HarmonyModel

harmony_gen = HarmonyModel()
chords = harmony_gen.generate(length=8, key='Am', scale='Minor')
print(f"Chord progression: {chords}")
```

### Generate a Drum Pattern
```python
from models.rhythm_model import RhythmModel

rhythm_gen = RhythmModel()
pattern = rhythm_gen.generate(length=16, complexity=1.5)
print(f"Rhythm pattern: {pattern}")
```

## 🚀 Future Enhancements

- **Advanced Neural Architectures**: Transformer models for music generation
- **Real Instrument Sampling**: Replace sine waves with realistic instruments
- **MIDI Export**: Save generated music as MIDI files
- **Training Interface**: Allow users to train models on custom datasets
- **Style Transfer**: Apply the style of one piece to another
- **Collaborative Generation**: Multi-user music creation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Music theory concepts from classical composition
- Neural network architectures inspired by modern AI research
- Streamlit for the excellent web framework
- The open-source music generation community

---

**Note**: The current version includes a working demo with rule-based generation. Neural network training requires additional setup and training data.
