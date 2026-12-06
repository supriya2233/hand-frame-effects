# Hand Frame FX

Hold both hands up in front of your webcam like you are framing a shot, and a live visual effect appears only inside the shape formed by your fingertips.
Bring your two hands close together and spread them apart to switch effects, or use the keyboard controls below.

## Effects

1. `comic`: bold pop-art red, orange, and yellow posterization
2. `glass`: frosted glassmorphism with diagonal sheen and grain
3. `duotone`: deep navy to violet to hot pink gradient map
4. `paper`: black-and-white ink outline on dotted stipple paper
5. `colorpop red`: black-and-white skin with a deep red background
6. `grid`: greyscale subject under a technical blueprint grid
7. `holographic`: iridescent surface-gradient sheen
8. `hero suit`: dark tactical tones with glowing edge outlines and particles
9. `neon bloom`: glowing neon edge lines on a dark background

## Requirements

- **Python 3.11** (recommended: [Python 3.11.9](https://www.python.org/downloads/release/python-3119/), because `mediapipe==0.10.21` ships prebuilt wheels for 3.11 and includes the `mp.solutions.hands` API)
- **Webcam** (optional if you only want to run the contact sheet preview)
- **Python packages** (listed in `requirements.txt`):
  - `opencv-python>=4.8,<4.10`: webcam capture, image processing, and video recording
  - `mediapipe==0.10.21`: real-time hand landmark detection
  - `numpy>=1.24,<2.0`: fast array math for filters and masks

## Setup

1. Clone the repository and enter the project folder:
   ```bash
   git clone <your-repository-url>
   cd hand-frame-fx
   ```

2. Create and activate a Python 3.11 virtual environment:
   ```bat
   py -3.11 -m venv venv
   venv\Scripts\activate
   ```
   On macOS/Linux: `python3.11 -m venv venv && source venv/bin/activate`

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Or install the project in editable mode:
   ```bash
   pip install -e .
   ```

## Usage

Run the live webcam app:
```bash
python handy_eff.py
```
To save recordings in another folder:
```bash
python handy_eff.py --recording-dir "path/to/recordings"
```
To change frame edge softness:
```bash
python handy_eff.py --feather 11
```
To process a saved MP4 or AVI file:
```bash
python handy_eff.py --video "path/to/video.mp4"
```

Controls (while the webcam window is focused):
- **Hands close together, then apart**: switch to the next effect
- **`Space`**: manually switch to the next effect
- **`r`**: start or stop recording a video (`.mp4` / `.avi`, saved in the project folder)
- **`l`**: toggle the hand-landmark skeleton overlay
- **`c`**: show or hide the control panel
- **`n`**: select the next effect
- **`p`**: select the previous effect
- **`+` / `-`**: increase or decrease effect strength
- **`0`**: reset effect strength to full
- **`1`-`4`**: use subtle, poster, stage, or blueprint presets
- **`s`**: save the current session
- **`o`**: load the saved session
- **`q`**: quit

Preview all effects without a webcam:
```bash
python make_contact_sheet.py                # synthetic demo scene
python make_contact_sheet.py cam            # grab one webcam frame
python make_contact_sheet.py path/to/pic.jpg  # use your own image
```
This saves `effects_contact_sheet.png` showing the original image next to all 9 effects.

Choose a custom preview size or output file:
```bash
python make_contact_sheet.py path/to/pic.jpg --width 500 --output preview.png
```

## Project structure

- `handy_eff.py` runs the webcam or video app.
- `app_config.py` stores app settings.
- `camera.py` finds available webcams.
- `hand_geometry.py` reads hand landmark points.
- `effect_registry.py` defines the effect list and categories.
- `effect_presets.py` provides simple visual presets.
- `color_presets.py` provides built-in and custom color palettes.
- `recorder.py` saves MP4 or AVI recordings.
- `session_store.py` saves and loads app sessions.
- `make_contact_sheet.py` creates an effect preview sheet.
- `benchmark_effects.py` measures effect processing time.
- `tests/test_core.py` checks core calculations and effects.

## Privacy

The app processes webcam frames on the local computer. It does not send webcam frames to a server. Recording files are saved locally in the project folder or in the folder selected with `--recording-dir`.

## Troubleshooting

- If the webcam does not open, run `python handy_eff.py --camera 1`.
- If MediaPipe or OpenCV does not install, confirm that Python 3.11 is active.
- If a saved video does not open, check the file path and video codec.
- If hand detection flickers, improve lighting and keep both hands fully visible.
- If the frame moves too much, try a lower camera resolution.

## Performance

Effect processing is capped at a working resolution of `420px` by default so large hand frames stay responsive. Measured locally with `python benchmark_effects.py --width 640 --height 480 --repeats 20`:

| Effect | Avg. Frame Time |
| --- | --- |
| `duotone` | 0.77 ms |
| `grid` | 1.26 ms |
| `comic` | 1.88 ms |
| `holographic` | 3.72 ms |
| `colorpop red` | 4.17 ms |
| `neon bloom` | 4.36 ms |
| `paper` | 7.38 ms |
| `hero suit` | 9.51 ms |
| `glass` | 12.92 ms |

Run your own local benchmark with:
```bash
python benchmark_effects.py --width 640 --height 480 --repeats 20
```

## Known limitations

- Tracking works best with clear lighting and a visible camera view.
- Two-hand gestures may switch hands if hands cross.
- The app depends on MediaPipe's legacy `mp.solutions` API.
- Performance depends on camera quality and computer hardware.
- Hand landmarks are used for the frame; body segmentation is not included.

## Tests

Run the test suite with:
```bash
python -m unittest discover -s tests -v
```
