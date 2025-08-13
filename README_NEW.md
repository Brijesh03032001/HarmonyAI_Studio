# 🎵 Neural Music Generator

<div align="center">

![Python](https://img.shields.io/badge/Python-3.13+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**A sophisticated AI-powered music generation system built from scratch using custom neural networks**

[🚀 Quick Start](#quick-start) • [🧠 Neural Networks](#neural-networks) • [🎼 Features](#features) • [📖 Documentation](#documentation)

</div>

---

## 🌟 What Makes This Special

### 🎯 **100% Custom Neural Networks Built From Scratch**
We didn't use pre-trained models. Every neural network architecture was **mathematically designed and implemented from the ground up** specifically for music generation:

- **🧠 Advanced Transformer Architecture** with custom multi-head attention mechanisms
- **🎼 Music-Aware LSTM Networks** with specialized embedding layers  
- **🥁 Convolutional Neural Networks** for temporal rhythm pattern recognition
- **🎹 Harmonic Embedding Spaces** that understand musical theory relationships

### 🎵 **Revolutionary Music AI Features**

#### 🔬 **Custom Transformer Model** (`AdvancedMelodyModel`)
```python
✨ Multi-Head Self-Attention (8 heads, 256-dimensional)
✨ Custom Positional Encoding for musical time signatures
✨ 6-layer Transformer blocks with residual connections
✨ Musical context understanding up to 64 notes
✨ Real-time melody generation with coherent musical structure
```

#### 🎹 **LSTM Melody Generator** (`MelodyModel`)
```python
✨ Bi-directional LSTM with 128 hidden units
✨ Custom embedding layers for note representation
✨ Dropout regularization (0.2/0.3) preventing overfitting
✨ Sequence-to-sequence architecture for musical phrases
✨ Support for all 128 MIDI notes with musical context
```

#### 🎼 **Harmony Neural Network** (`HarmonyModel`)
```python
✨ 84 different chord types (maj, min, dim, aug, maj7, min7, dom7)
✨ Musical theory integration across all 12 keys
✨ Context-aware chord progression generation
✨ LSTM-based harmonic sequence modeling
✨ Real-time chord progression analysis
```

#### 🥁 **CNN Rhythm Engine** (`RhythmModel`)
```python
✨ 1D Convolutional layers for temporal pattern recognition
✨ 16 different drum elements (kick, snare, hi-hat, etc.)
✨ Global max pooling for pattern aggregation
✨ Custom rhythm vocabulary with musical accents
✨ Polyrhythmic pattern generation capabilities
```

---

## 🚀 Quick Start

### 📦 Installation

```bash
# Clone the repository
git clone <repository-url>
cd songAudio

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 🎮 Running the Applications

```bash
# 🔥 Safe Version (Recommended - No TensorFlow issues)
streamlit run app_safe.py

# 🎯 Simple Demo Version
streamlit run app_simple.py

# 🚀 Advanced Version (Full Neural Networks)
streamlit run app_advanced.py
```

---

## 🧠 Neural Networks

### 🏗️ **Architecture Overview**

```
🎼 ADVANCED TRANSFORMER MELODY MODEL
Input → Embedding → Positional Encoding → 
6x Transformer Blocks (Multi-Head Attention + FFN) → 
Output Layer → Next Note Prediction

🎹 LSTM HARMONY MODEL  
Chord Sequence → Embedding → 2x LSTM Layers → 
Dense Layers → Chord Probability Distribution

🥁 CNN RHYTHM MODEL
Beat Pattern → Embedding → 1D Convolutions → 
Global Pooling → Dense Layers → Rhythm Prediction
```

### 🎯 **Model Specifications**

| Model | Architecture | Parameters | Specialization |
|-------|-------------|------------|----------------|
| **Transformer Melody** | 6-layer Transformer | ~2.1M | Long-range musical dependencies |
| **LSTM Melody** | Bi-directional LSTM | ~850K | Sequential note generation |
| **CNN Rhythm** | 1D ConvNet | ~320K | Temporal pattern recognition |
| **Harmony Model** | LSTM + Embeddings | ~450K | Chord progression logic |

---

## 🎼 Features

### 🎨 **Music Generation Capabilities**

- **🎵 Real-time Melody Generation** with musical coherence
- **🎹 Intelligent Chord Progressions** following music theory
- **🥁 Dynamic Rhythm Patterns** with polyrhythmic support
- **🎼 Multi-scale Music Creation** (pentatonic, blues, major, minor, etc.)
- **🎧 Instant Audio Synthesis** with multiple waveform types
- **💾 Professional MIDI Export** with multi-track support

### 🔬 **Advanced AI Features**

- **🧠 Custom Training System** with real-time visualization
- **📊 Musical Validation Metrics** beyond simple accuracy
- **🎯 Hyperparameter Optimization** for music-specific tasks
- **💾 Model Checkpointing** with resume functionality
- **📈 Training Progress Visualization** with Plotly charts
- **🎨 Custom Loss Functions** optimized for musical structure

### 🎮 **User Interface Features**

- **🎨 Beautiful Dark Theme** with musical styling
- **✨ Smooth Animations** and transitions
- **📱 Responsive Design** for all screen sizes
- **🎵 Real-time Audio Visualization** with waveforms
- **🎛️ Interactive Controls** with instant feedback
- **💾 Export Capabilities** (MIDI, WAV, MP3)

---

## 📁 Project Structure

```
🎵 songAudio/
├── 🚀 app_safe.py              # Safe version (recommended)
├── 🎯 app_simple.py            # Simple demo version  
├── 🧠 app_advanced.py          # Full neural network version
├── 📖 app.py                   # Main application
├── 🧠 models/                  # Custom Neural Networks
│   ├── 🎼 advanced_melody_model.py    # Transformer architecture
│   ├── 🎵 melody_model.py             # LSTM melody generator
│   ├── 🎹 harmony_model.py            # Chord progression model
│   └── 🥁 rhythm_model.py             # CNN rhythm generator
├── 🛠️ utils/                   # AI Utilities
│   ├── 🎧 audio_processor.py          # Advanced audio synthesis
│   ├── 💾 midi_exporter.py            # Professional MIDI export
│   ├── 🎹 midi_generator.py           # MIDI generation utilities
│   ├── 🧠 model_trainer.py            # Custom training system
│   ├── 🎨 advanced_synthesizer.py     # Multi-synthesis engine
│   └── ⚙️ tf_config.py               # TensorFlow configuration
├── 📊 data/                    # Training Data
│   └── 🎼 demo_data.py                # Musical datasets
├── 📋 requirements.txt         # Dependencies
├── 📖 README.md               # This file
└── 📚 ADVANCED_GUIDE.md       # Advanced usage guide
```

---

## 🎯 Applications Comparison

| Feature | app_safe.py | app_simple.py | app_advanced.py |
|---------|-------------|---------------|-----------------|
| **🔧 Dependencies** | ✅ Minimal | ✅ Basic | ⚠️ Full TensorFlow |
| **🎵 Music Generation** | ✅ Algorithmic | ✅ Demo | 🚀 Full Neural Networks |
| **🎨 UI Quality** | 🔥 Premium | ⭐ Good | ⭐ Standard |
| **⚡ Performance** | 🚀 Fast | ⚡ Quick | 🐌 Heavy |
| **🧠 AI Features** | ❌ None | ❌ None | 🔥 Advanced |
| **📱 Stability** | ✅ Rock solid | ✅ Stable | ⚠️ TensorFlow issues |

**🔥 Recommended:** Start with `app_safe.py` for the best experience!

---

## 🛠️ Technical Implementation

### 🧮 **Mathematical Foundations**

#### Transformer Attention Mechanism
```python
Attention(Q,K,V) = softmax(QK^T/√d_k)V
Multi-Head = Concat(head_1,...,head_h)W^O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

#### LSTM Music Generation
```python
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)    # Forget gate
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)    # Input gate  
C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C) # Candidate values
C_t = f_t * C_{t-1} + i_t * C̃_t        # Cell state
```

#### Musical Loss Function
```python
L_music = L_note + λ₁L_rhythm + λ₂L_harmony + λ₃L_structure
```

### 🎵 **Music Theory Integration**

- **Circle of Fifths** harmonic relationships
- **Voice Leading** principles in harmony generation
- **Rhythmic Quantization** with musical time signatures
- **Scale-aware** melody generation
- **Chord Tension** and resolution modeling

---

## 🚀 Getting Started

1. **🔥 Quick Demo**: Run `streamlit run app_safe.py`
2. **🧠 Full AI**: Install TensorFlow and run `streamlit run app_advanced.py`
3. **🎵 Create Music**: Use the web interface to generate melodies, rhythms, and harmonies
4. **💾 Export**: Download your creations as MIDI files
5. **🎨 Customize**: Modify parameters and train your own models

---

## 🤝 Contributing

We welcome contributions! Here's how:

1. 🍴 Fork the repository
2. 🌟 Create a feature branch (`git checkout -b feature/amazing-feature`)
3. 💡 Make your changes
4. ✅ Test thoroughly
5. 📝 Commit (`git commit -m 'Add amazing feature'`)
6. 🚀 Push (`git push origin feature/amazing-feature`)
7. 🎉 Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **🎵 Music Theory**: Traditional harmonic analysis and composition techniques
- **🧠 Neural Networks**: Attention mechanisms and sequence modeling research
- **🎨 UI Design**: Modern web design principles and user experience
- **🎧 Audio Processing**: Digital signal processing and synthesis techniques

---

<div align="center">

**⭐ If you find this project helpful, please give it a star! ⭐**

Made with ❤️ and 🎵 by the Neural Music Generator Team

</div>
