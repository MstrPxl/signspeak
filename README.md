# SignSpeak

Arabic Sign Language (ArSL) letter recognition that runs entirely in the browser.

Hold one of the 28 ArSL alphabet signs in front of a webcam and SignSpeak adds that
letter to the line you are writing. Lines build into a paragraph, and the browser can
read the text aloud in Arabic. Nothing is sent to a server.

**Live:** https://signspeak.alialqahtani.net

Graduation project (CS499), Department of Computer Science, Prince Sultan University,
2025. Built by Ali Saad AlQahtani.

## How it works

1. **Camera to landmarks.** [MediaPipe Hands](https://github.com/google-ai-edge/mediapipe)
   finds 21 points on the hand in each camera frame, each with x, y and z.
2. **Landmarks to features.** The points are centred on the wrist and scaled by the
   farthest point, so the result does not depend on where the hand is or how close it
   is to the camera. Flattened, that is 63 numbers.
3. **Features to a letter.** A small neural network (63 inputs, two hidden layers of
   128 and 64 units with dropout, 28 outputs) predicts the letter. It runs in the
   browser with TensorFlow.js about every 400 ms. A prediction below 60% confidence is
   ignored.
4. **A letter is confirmed only when held.** The same letter has to be held steadily
   for the confirmation time (3 seconds by default, adjustable from 1 to 5) before it
   is added. This keeps passing hand shapes out of the text.
5. **Text and speech.** Confirmed letters build words, lines and a paragraph that can
   be reviewed and edited. The Web Speech API reads lines and the final paragraph
   aloud, using an Arabic voice when the device has one.

## Run it locally

Any static file server works:

```bash
python -m http.server 8000
```

Then open http://localhost:8000. The browser only allows camera access on
`localhost` or over HTTPS.

## How the model was trained

The scripts are in [`training/`](training/):

| Script | What it does |
|---|---|
| `01_extract_frames.py` | Reads the recorded videos, one set per letter, and keeps every third frame (OpenCV). |
| `02_build_landmarks_dataset.py` | Runs MediaPipe Hands on each frame and saves the 63-number feature vector with its letter. Frames with no detected hand are dropped. |
| `03_train_arsl_model.py` | Trains the network with TensorFlow/Keras (Adam, learning rate 0.001) on an 80/20 split and saves the Keras model. |

The Keras model is then converted for the browser with the TensorFlow.js converter;
see [`training/CONVERT.md`](training/CONVERT.md). The result is the two files in
[`model/`](model/).

The recordings and the dataset file are not in this repository.

## Limits

- **Still signs only.** Signs that involve movement are not recognised.
- **One hand.** Two-handed signs are not supported.
- **Right-hand recordings by one signer.** Left-handed signing, and other people's
  hands, may be recognised less well.
- **Accuracy on an independent recording has not been measured yet.** That is the
  next piece of work.
- **Speech depends on the device.** If no Arabic voice is installed, playback falls
  back to whatever the browser offers.

## Licence

[MIT](LICENSE)
