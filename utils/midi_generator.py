import numpy as np
import pretty_midi
from collections import namedtuple
import random

# Musical constants
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SCALES = {
    "Major": [0, 2, 4, 5, 7, 9, 11],
    "Minor": [0, 2, 3, 5, 7, 8, 10],
    "Dorian": [0, 2, 3, 5, 7, 9, 10],
    "Mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "Pentatonic": [0, 2, 4, 7, 9],
}

Note = namedtuple("Note", ["pitch", "velocity", "start_time", "end_time"])
Chord = namedtuple("Chord", ["notes", "start_time", "end_time"])


class MidiGenerator:
    """Converts musical sequences to MIDI format"""

    def __init__(self):
        self.ticks_per_beat = 480
        self.default_velocity = 80

    def sequence_to_midi(self, sequence, tempo=120, key="C", scale="Major"):
        """Convert a note sequence to MIDI"""
        midi_file = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        piano_program = pretty_midi.instrument_name_to_program("Acoustic Grand Piano")
        piano = pretty_midi.Instrument(program=piano_program)

        # Get scale notes
        root_note = NOTE_NAMES.index(key)
        scale_notes = [(root_note + interval) % 12 for interval in SCALES[scale]]

        current_time = 0.0
        beat_duration = 60.0 / tempo  # Duration of one beat in seconds

        for note_data in sequence:
            if isinstance(note_data, dict):
                pitch = note_data.get("pitch", 60)
                velocity = note_data.get("velocity", self.default_velocity)
                duration = note_data.get("duration", 0.5)
            elif isinstance(note_data, (list, tuple)):
                pitch, velocity, duration = (
                    note_data
                    if len(note_data) >= 3
                    else (note_data[0], self.default_velocity, 0.5)
                )
            else:
                # Assume it's just a pitch value
                pitch = int(note_data) if note_data >= 0 else 60
                velocity = self.default_velocity
                duration = 0.5

            # Ensure pitch is in valid MIDI range
            pitch = max(0, min(127, pitch))

            if pitch > 0:  # 0 represents a rest
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=current_time,
                    end=current_time + duration * beat_duration,
                )
                piano.notes.append(note)

            current_time += duration * beat_duration

        midi_file.instruments.append(piano)
        return midi_file

    def chords_to_midi(self, chord_progression, tempo=120, key="C", scale="Major"):
        """Convert chord progression to MIDI"""
        midi_file = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        piano_program = pretty_midi.instrument_name_to_program("Acoustic Grand Piano")
        piano = pretty_midi.Instrument(program=piano_program)

        root_note = NOTE_NAMES.index(key)
        scale_notes = [(root_note + interval) % 12 for interval in SCALES[scale]]

        current_time = 0.0
        beat_duration = 60.0 / tempo
        chord_duration = beat_duration * 4  # Each chord lasts 4 beats

        for chord_data in chord_progression:
            if isinstance(chord_data, dict):
                chord_type = chord_data.get("type", "major")
                root = chord_data.get("root", 0)
                duration = chord_data.get("duration", 4)
            elif isinstance(chord_data, (list, tuple)):
                # Chord is given as list of notes
                chord_notes = chord_data
                for i, pitch in enumerate(chord_notes):
                    note = pretty_midi.Note(
                        velocity=self.default_velocity - 10,
                        pitch=pitch + 48,  # Base octave
                        start=current_time,
                        end=current_time + chord_duration,
                    )
                    piano.notes.append(note)
                current_time += chord_duration
                continue
            else:
                # Simple chord index
                root = chord_data % len(scale_notes)
                chord_type = "major"
                duration = 4

            # Generate chord notes
            chord_notes = self._generate_chord(scale_notes[root], chord_type)

            for pitch in chord_notes:
                note = pretty_midi.Note(
                    velocity=self.default_velocity - 10,
                    pitch=pitch + 48,  # Base octave
                    start=current_time,
                    end=current_time + chord_duration * duration / 4,
                )
                piano.notes.append(note)

            current_time += chord_duration * duration / 4

        midi_file.instruments.append(piano)
        return midi_file

    def rhythm_to_midi(self, rhythm_pattern, tempo=120):
        """Convert rhythm pattern to MIDI (using percussion)"""
        midi_file = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        drums = pretty_midi.Instrument(program=0, is_drum=True)

        current_time = 0.0
        beat_duration = 60.0 / tempo / 4  # Sixteenth note duration

        kick_drum = 36
        snare_drum = 38
        hi_hat = 42

        for beat in rhythm_pattern:
            if isinstance(beat, dict):
                instruments = beat.get("instruments", [])
                velocity = beat.get("velocity", self.default_velocity)
                duration = beat.get("duration", 0.25)
            elif isinstance(beat, (list, tuple)):
                instruments = beat
                velocity = self.default_velocity
                duration = 0.25
            else:
                # Simple pattern: 1=kick, 2=snare, 3=hi-hat, 0=rest
                instruments = []
                if beat == 1:
                    instruments = [kick_drum]
                elif beat == 2:
                    instruments = [snare_drum]
                elif beat == 3:
                    instruments = [hi_hat]
                velocity = self.default_velocity
                duration = 0.25

            for drum_pitch in instruments:
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=drum_pitch,
                    start=current_time,
                    end=current_time + duration * beat_duration,
                )
                drums.notes.append(note)

            current_time += beat_duration

        midi_file.instruments.append(drums)
        return midi_file

    def compose_full_track(self, melody, harmony, rhythm, tempo=120):
        """Combine melody, harmony, and rhythm into a full MIDI track"""
        midi_file = pretty_midi.PrettyMIDI(initial_tempo=tempo)

        # Melody track
        melody_program = pretty_midi.instrument_name_to_program("Acoustic Grand Piano")
        melody_track = pretty_midi.Instrument(program=melody_program)

        # Harmony track
        harmony_program = pretty_midi.instrument_name_to_program("Electric Piano 1")
        harmony_track = pretty_midi.Instrument(program=harmony_program)

        # Rhythm track
        rhythm_track = pretty_midi.Instrument(program=0, is_drum=True)

        beat_duration = 60.0 / tempo

        # Add melody
        current_time = 0.0
        for note_data in melody:
            pitch = (
                note_data if isinstance(note_data, int) else note_data.get("pitch", 60)
            )
            velocity = (
                self.default_velocity
                if isinstance(note_data, int)
                else note_data.get("velocity", self.default_velocity)
            )
            duration = (
                0.5 if isinstance(note_data, int) else note_data.get("duration", 0.5)
            )

            if pitch > 0:
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=current_time,
                    end=current_time + duration * beat_duration,
                )
                melody_track.notes.append(note)

            current_time += duration * beat_duration

        # Add harmony
        current_time = 0.0
        chord_duration = beat_duration * 4
        for chord_data in harmony:
            if isinstance(chord_data, (list, tuple)):
                for pitch in chord_data:
                    note = pretty_midi.Note(
                        velocity=self.default_velocity - 20,
                        pitch=pitch + 36,  # Lower octave
                        start=current_time,
                        end=current_time + chord_duration,
                    )
                    harmony_track.notes.append(note)
            current_time += chord_duration

        # Add rhythm
        current_time = 0.0
        rhythm_beat_duration = beat_duration / 4
        for beat in rhythm:
            drum_pitch = (
                36 if beat == 1 else (38 if beat == 2 else (42 if beat == 3 else None))
            )
            if drum_pitch:
                note = pretty_midi.Note(
                    velocity=self.default_velocity,
                    pitch=drum_pitch,
                    start=current_time,
                    end=current_time + rhythm_beat_duration,
                )
                rhythm_track.notes.append(note)
            current_time += rhythm_beat_duration

        midi_file.instruments.extend([melody_track, harmony_track, rhythm_track])
        return midi_file

    def _generate_chord(self, root, chord_type="major"):
        """Generate chord notes from root and type"""
        if chord_type == "major":
            intervals = [0, 4, 7]
        elif chord_type == "minor":
            intervals = [0, 3, 7]
        elif chord_type == "diminished":
            intervals = [0, 3, 6]
        elif chord_type == "augmented":
            intervals = [0, 4, 8]
        elif chord_type == "dominant7":
            intervals = [0, 4, 7, 10]
        elif chord_type == "minor7":
            intervals = [0, 3, 7, 10]
        elif chord_type == "major7":
            intervals = [0, 4, 7, 11]
        else:
            intervals = [0, 4, 7]  # Default to major

        return [(root + interval) % 12 for interval in intervals]
