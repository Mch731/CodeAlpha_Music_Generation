import os
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical

MIDI_FOLDER = "midi_files"
SEQUENCE_LENGTH = 50
EPOCHS = 30


def extract_notes():
    notes = []

    for file in os.listdir(MIDI_FOLDER):
        if file.endswith(".mid") or file.endswith(".midi"):
            file_path = os.path.join(MIDI_FOLDER, file)
            print(f"Reading {file_path}")

            midi = converter.parse(file_path)
            parts = instrument.partitionByInstrument(midi)

            if parts:
                elements = parts.parts[0].recurse()
            else:
                elements = midi.flat.notes

            for element in elements:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append(".".join(str(n) for n in element.normalOrder))

    return notes


def prepare_sequences(notes):
    unique_notes = sorted(set(notes))
    note_to_int = {n: i for i, n in enumerate(unique_notes)}

    network_input = []
    network_output = []

    for i in range(0, len(notes) - SEQUENCE_LENGTH):
        sequence_in = notes[i:i + SEQUENCE_LENGTH]
        sequence_out = notes[i + SEQUENCE_LENGTH]

        network_input.append([note_to_int[n] for n in sequence_in])
        network_output.append(note_to_int[sequence_out])

    n_patterns = len(network_input)

    network_input = np.reshape(network_input, (n_patterns, SEQUENCE_LENGTH, 1))
    network_input = network_input / float(len(unique_notes))
    network_output = to_categorical(network_output)

    return network_input, network_output, unique_notes, note_to_int


def build_model(input_shape, output_size):
    model = Sequential()
    model.add(LSTM(256, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(256))
    model.add(Dense(256))
    model.add(Dropout(0.3))
    model.add(Dense(output_size))
    model.add(Activation("softmax"))

    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model


def generate_music(model, network_input, unique_notes):
    int_to_note = {i: n for i, n in enumerate(unique_notes)}

    start = np.random.randint(0, len(network_input) - 1)
    pattern = network_input[start].flatten().tolist()

    prediction_output = []

    for _ in range(100):
        prediction_input = np.reshape(pattern, (1, SEQUENCE_LENGTH, 1))
        prediction_input = prediction_input / float(len(unique_notes))

        prediction = model.predict(prediction_input, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]

        prediction_output.append(result)

        pattern.append(index)
        pattern = pattern[1:]

    return prediction_output


def create_midi(prediction_output, filename="generated_music.mid"):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if "." in pattern or pattern.isdigit():
            notes_in_chord = pattern.split(".")
            chord_notes = []

            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)

            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)

        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=filename)
    print(f"Generated music saved as {filename}")


def main():
    notes = extract_notes()

    if len(notes) < SEQUENCE_LENGTH + 1:
        print("Not enough MIDI data. Add more .mid files inside midi_files folder.")
        return

    print(f"Total notes extracted: {len(notes)}")

    network_input, network_output, unique_notes, note_to_int = prepare_sequences(notes)

    model = build_model(
        input_shape=(network_input.shape[1], network_input.shape[2]),
        output_size=len(unique_notes)
    )

    print("Training model...")
    model.fit(network_input, network_output, epochs=EPOCHS, batch_size=64)

    print("Generating new music...")
    prediction_output = generate_music(model, network_input, unique_notes)

    create_midi(prediction_output)


if __name__ == "__main__":
    main()