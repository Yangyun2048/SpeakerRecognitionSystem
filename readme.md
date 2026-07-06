# MFCC-GMM Speaker Recognition

A lightweight speaker recognition system based on MFCC feature extraction and Gaussian Mixture Models (GMM).

This project was developed as a course project to demonstrate the basic workflow of traditional speaker recognition, including audio recording, feature extraction, speaker enrollment, identification, verification, and model saving/loading.

## Features

* Record speech from microphone
* Extract MFCC, Delta, and Delta-Delta features
* Train a GMM model for each speaker
* Identify a speaker from registered candidates
* Verify whether a voice belongs to a specific speaker
* Save and load trained speaker models
* List and delete registered speakers

## Project Structure

```text
.
├── main.py                  # Command-line interface
├── speaker_recognition.py   # Core speaker recognition system
├──requirements.txt
└── README.md
```

## Usage

Run the program:

```bash
python main.py
```

Then choose an option from the menu:

```text
1. Enroll speaker
2. Identify speaker
3. Verify speaker
4. List speakers
5. Delete speaker
6. Save model
7. Load model
8. Exit
```

## Method

The system first extracts MFCC-based acoustic features from speech signals. Delta and Delta-Delta features are also used to capture dynamic speech information.

For each enrolled speaker, a Gaussian Mixture Model is trained using the extracted features. During identification, the input speech is compared with all registered speaker models, and the speaker with the highest likelihood score is selected.

## Notes

* A quiet recording environment is recommended.
* Each speaker should record at least 5 seconds of speech during enrollment.
* This project is intended for learning and demonstration purposes, not for production-level biometric authentication.
