import numpy as np
import tempfile
import os
import struct
import streamlit as st


class MidiExporter:
    """Advanced MIDI export functionality with custom instruments and effects"""

    def __init__(self):
        self.instruments = {
            "Acoustic Grand Piano": 0,
            "Electric Piano": 4,
            "Harpsichord": 6,
            "Clavinet": 7,
            "Celesta": 8,
            "Music Box": 10,
            "Vibraphone": 11,
            "Marimba": 12,
            "Xylophone": 13,
            "Tubular Bells": 14,
            "Electric Guitar (Clean)": 27,
            "Electric Guitar (Distorted)": 30,
            "Acoustic Bass": 32,
            "Electric Bass": 33,
            "Violin": 40,
            "Viola": 41,
            "Cello": 42,
            "Contrabass": 43,
            "Harp": 46,
            "String Ensemble": 48,
            "Choir": 52,
            "Voice": 53,
            "Trumpet": 56,
            "Trombone": 57,
            "Tuba": 58,
            "French Horn": 60,
            "Brass Section": 61,
            "Saxophone": 64,
            "Oboe": 68,
            "Clarinet": 71,
            "Flute": 73,
            "Recorder": 74,
            "Pan Flute": 75,
            "Synth Lead": 80,
            "Synth Pad": 88,
            "Synth Effects": 96,
        }

        self.drum_kits = {
            "Standard Kit": 0,
            "Room Kit": 8,
            "Power Kit": 16,
            "Electronic Kit": 24,
            "Jazz Kit": 32,
            "Brush Kit": 40,
            "Orchestra Kit": 48,
        }

    def create_advanced_midi(
        self,
        melody=None,
        harmony=None,
        rhythm=None,
        melody_instrument="Acoustic Grand Piano",
        harmony_instrument="Electric Piano",
        drum_kit="Standard Kit",
        tempo=120,
        time_signature=(4, 4),
        key_signature=0,
        title="Generated Music",
    ):
        """Create an advanced MIDI file with multiple tracks and metadata"""

        try:
            # Try to use pretty_midi if available
            import pretty_midi

            return self._create_pretty_midi(
                melody,
                harmony,
                rhythm,
                melody_instrument,
                harmony_instrument,
                drum_kit,
                tempo,
                time_signature,
                key_signature,
                title,
            )
        except ImportError:
            # Fallback to basic MIDI creation
            return self._create_basic_midi(
                melody,
                harmony,
                rhythm,
                melody_instrument,
                harmony_instrument,
                tempo,
                title,
            )

    def _create_pretty_midi(
        self,
        melody,
        harmony,
        rhythm,
        melody_instrument,
        harmony_instrument,
        drum_kit,
        tempo,
        time_signature,
        key_signature,
        title,
    ):
        """Create MIDI using pretty_midi library"""
        import pretty_midi

        # Create MIDI object
        midi_file = pretty_midi.PrettyMIDI(initial_tempo=tempo)

        # Add metadata
        midi_file.lyrics.append(pretty_midi.Lyric(text=title, time=0))

        # Create melody track
        if melody and len(melody) > 0:
            melody_program = self.instruments.get(melody_instrument, 0)
            melody_track = pretty_midi.Instrument(program=melody_program, name="Melody")

            current_time = 0.0
            beat_duration = 60.0 / tempo

            for i, note_data in enumerate(melody):
                if isinstance(note_data, dict):
                    pitch = note_data.get("pitch", 60)
                    velocity = note_data.get("velocity", 80)
                    duration = note_data.get("duration", 0.5)
                elif isinstance(note_data, (list, tuple)) and len(note_data) >= 2:
                    pitch, velocity = note_data[0], note_data[1]
                    duration = note_data[2] if len(note_data) > 2 else 0.5
                else:
                    pitch = int(note_data) if note_data != 0 else 0
                    velocity = 80
                    duration = 0.5

                if pitch > 0 and 21 <= pitch <= 108:  # Valid MIDI range
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=pitch,
                        start=current_time,
                        end=current_time + duration * beat_duration,
                    )
                    melody_track.notes.append(note)

                current_time += duration * beat_duration

            midi_file.instruments.append(melody_track)

        # Create harmony track
        if harmony and len(harmony) > 0:
            harmony_program = self.instruments.get(harmony_instrument, 4)
            harmony_track = pretty_midi.Instrument(
                program=harmony_program, name="Harmony"
            )

            current_time = 0.0
            chord_duration = 60.0 / tempo * 2  # 2 beats per chord

            for chord_data in harmony:
                if isinstance(chord_data, (list, tuple)):
                    chord_notes = chord_data
                    velocity = 70
                    duration = chord_duration
                elif isinstance(chord_data, dict):
                    chord_notes = chord_data.get("notes", [])
                    velocity = chord_data.get("velocity", 70)
                    duration = chord_data.get("duration", chord_duration)
                else:
                    continue

                for pitch in chord_notes:
                    if 21 <= pitch <= 108:
                        note = pretty_midi.Note(
                            velocity=velocity,
                            pitch=pitch,
                            start=current_time,
                            end=current_time + duration,
                        )
                        harmony_track.notes.append(note)

                current_time += duration

            midi_file.instruments.append(harmony_track)

        # Create rhythm track
        if rhythm and len(rhythm) > 0:
            drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")

            current_time = 0.0
            beat_duration = 60.0 / tempo / 4  # 16th note duration

            drum_mapping = {
                0: [],  # Rest
                1: [36],  # Kick
                2: [38],  # Snare
                3: [42],  # Hi-hat closed
                4: [36, 38],  # Kick + Snare
                5: [36, 42],  # Kick + Hi-hat
                6: [38, 42],  # Snare + Hi-hat
                7: [36, 38, 42],  # All
                8: [46],  # Hi-hat open
                9: [49],  # Crash
                10: [51],  # Ride
                11: [50],  # High tom
                12: [47],  # Mid tom
                13: [43],  # Low tom
                14: [38],  # Accent (snare)
                15: [38],  # Ghost (snare)
            }

            for beat_data in rhythm:
                if isinstance(beat_data, dict):
                    drum_notes = beat_data.get("notes", [])
                    velocity = beat_data.get("velocity", 80)
                    duration = beat_data.get("duration", beat_duration)
                elif isinstance(beat_data, int):
                    drum_notes = drum_mapping.get(beat_data, [])
                    velocity = 80 if beat_data != 15 else 40  # Ghost notes quieter
                    duration = beat_duration
                else:
                    drum_notes = []
                    velocity = 80
                    duration = beat_duration

                for drum_pitch in drum_notes:
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=drum_pitch,
                        start=current_time,
                        end=current_time + duration * 0.1,  # Short drum hits
                    )
                    drums.notes.append(note)

                current_time += beat_duration

            midi_file.instruments.append(drums)

        return midi_file

    def _create_basic_midi(
        self,
        melody,
        harmony,
        rhythm,
        melody_instrument,
        harmony_instrument,
        tempo,
        title,
    ):
        """Create basic MIDI file without external dependencies"""

        # This is a simplified MIDI creation - would need full implementation
        # For now, return a placeholder
        class BasicMIDI:
            def __init__(self):
                self.data = b"Basic MIDI placeholder"

            def save(self, filename):
                with open(filename, "wb") as f:
                    f.write(self.data)

        return BasicMIDI()

    def export_to_file(self, midi_data, filename):
        """Export MIDI data to file"""
        try:
            midi_data.save(filename)
            return filename
        except Exception as e:
            st.error(f"Error saving MIDI file: {e}")
            return None

    def create_download_link(self, midi_data, filename="generated_music.mid"):
        """Create a download link for MIDI data in Streamlit"""
        try:
            # Save to temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mid")
            midi_data.save(temp_file.name)

            # Read file data
            with open(temp_file.name, "rb") as f:
                midi_bytes = f.read()

            # Clean up temp file
            os.unlink(temp_file.name)

            # Create download button
            st.download_button(
                label="🎵 Download MIDI File",
                data=midi_bytes,
                file_name=filename,
                mime="audio/midi",
            )

            return True

        except Exception as e:
            st.error(f"Error creating download link: {e}")
            return False

    def show_midi_info(self, midi_data):
        """Display MIDI file information"""
        try:
            import pretty_midi

            if isinstance(midi_data, pretty_midi.PrettyMIDI):
                st.subheader("🎼 MIDI File Information")

                col1, col2 = st.columns(2)

                with col1:
                    st.write(f"**Duration:** {midi_data.get_end_time():.2f} seconds")
                    st.write(
                        f"**Tempo:** {midi_data.get_tempo_changes()[1][0]:.0f} BPM"
                    )
                    st.write(f"**Number of Tracks:** {len(midi_data.instruments)}")

                with col2:
                    total_notes = sum(len(inst.notes) for inst in midi_data.instruments)
                    st.write(f"**Total Notes:** {total_notes}")
                    st.write(f"**Key Changes:** {len(midi_data.key_signature_changes)}")
                    st.write(
                        f"**Time Changes:** {len(midi_data.time_signature_changes)}"
                    )

                # Show track information
                if midi_data.instruments:
                    st.subheader("Track Details")
                    for i, instrument in enumerate(midi_data.instruments):
                        with st.expander(f"Track {i + 1}: {instrument.name}"):
                            st.write(
                                f"**Instrument:** {pretty_midi.program_to_instrument_name(instrument.program)}"
                            )
                            st.write(f"**Notes:** {len(instrument.notes)}")
                            st.write(f"**Is Drum:** {instrument.is_drum}")

                            if instrument.notes:
                                pitches = [note.pitch for note in instrument.notes]
                                st.write(
                                    f"**Pitch Range:** {min(pitches)} - {max(pitches)}"
                                )
                                velocities = [
                                    note.velocity for note in instrument.notes
                                ]
                                st.write(
                                    f"**Velocity Range:** {min(velocities)} - {max(velocities)}"
                                )

        except ImportError:
            st.info("Install pretty_midi for detailed MIDI information")
        except Exception as e:
            st.error(f"Error displaying MIDI info: {e}")

    def analyze_midi_complexity(self, midi_data):
        """Analyze the complexity of generated MIDI"""
        try:
            import pretty_midi

            if not isinstance(midi_data, pretty_midi.PrettyMIDI):
                return {}

            analysis = {}

            # Overall metrics
            analysis["duration"] = midi_data.get_end_time()
            analysis["total_notes"] = sum(
                len(inst.notes) for inst in midi_data.instruments
            )
            analysis["tracks"] = len(midi_data.instruments)

            # Melodic complexity
            melody_tracks = [inst for inst in midi_data.instruments if not inst.is_drum]
            if melody_tracks:
                all_pitches = []
                for inst in melody_tracks:
                    all_pitches.extend([note.pitch for note in inst.notes])

                if all_pitches:
                    analysis["pitch_range"] = max(all_pitches) - min(all_pitches)
                    analysis["unique_pitches"] = len(set(all_pitches))

                    # Calculate pitch entropy (measure of melodic complexity)
                    from collections import Counter

                    pitch_counts = Counter(all_pitches)
                    total_notes = sum(pitch_counts.values())
                    entropy = -sum(
                        (count / total_notes) * np.log2(count / total_notes)
                        for count in pitch_counts.values()
                    )
                    analysis["pitch_entropy"] = entropy

            # Rhythmic complexity
            drum_tracks = [inst for inst in midi_data.instruments if inst.is_drum]
            if drum_tracks:
                all_onsets = []
                for inst in drum_tracks:
                    all_onsets.extend([note.start for note in inst.notes])

                if len(all_onsets) > 1:
                    all_onsets.sort()
                    intervals = [
                        all_onsets[i + 1] - all_onsets[i]
                        for i in range(len(all_onsets) - 1)
                    ]
                    analysis["rhythm_complexity"] = len(set(intervals))
                    analysis["average_note_interval"] = np.mean(intervals)

            return analysis

        except Exception as e:
            st.error(f"Error analyzing MIDI: {e}")
            return {}


# Global MIDI exporter instance
midi_exporter = MidiExporter()
