# Demo data for training neural music models

# Sample melody sequences (MIDI note numbers)
SAMPLE_MELODIES = [
    [60, 62, 64, 65, 67, 69, 71, 72],  # C major scale
    [60, 63, 65, 67, 70, 72, 75, 77],  # C minor pentatonic
    [67, 65, 64, 62, 60, 62, 64, 67],  # Descending pattern
    [60, 67, 64, 71, 65, 72, 69, 76],  # Interval jumps
]

# Sample chord progressions
SAMPLE_CHORD_PROGRESSIONS = [
    ["C_maj", "Am_min", "F_maj", "G_maj"],  # vi-IV-I-V
    ["C_maj", "F_maj", "G_maj", "C_maj"],  # I-IV-V-I
    ["Am_min", "F_maj", "C_maj", "G_maj"],  # vi-IV-I-V
    ["C_maj", "Em_min", "Am_min", "F_maj"],  # I-iii-vi-IV
]

# Sample rhythm patterns
SAMPLE_RHYTHMS = [
    [1, 0, 3, 0, 2, 0, 3, 0, 1, 0, 3, 0, 2, 0, 3, 0],  # Basic rock
    [1, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0],  # Four on floor
    [1, 0, 3, 1, 2, 0, 3, 0, 1, 3, 0, 0, 2, 0, 3, 0],  # Syncopated
]

# Musical scales
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "pentatonic": [0, 2, 4, 7, 9],
    "blues": [0, 3, 5, 6, 7, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
}

# Chord templates
CHORD_TEMPLATES = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "diminished": [0, 3, 6],
    "augmented": [0, 4, 8],
    "major7": [0, 4, 7, 11],
    "minor7": [0, 3, 7, 10],
    "dominant7": [0, 4, 7, 10],
}
