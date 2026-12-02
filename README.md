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

1. Clone the repository:
   ```bash
   git clone https://github.com/supriya2233/hand-frame-effects.git
   cd hand-frame-effects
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

## Usage

Run the live webcam app:
```bash
python handy_eff.py
```

Controls (while the webcam window is focused):
- **Hands close together, then apart**: switch to the next effect
- **`Space`**: manually switch to the next effect
- **`r`**: start or stop recording a video (`.mp4` / `.avi`, saved in the project folder)
- **`l`**: toggle the hand-landmark skeleton overlay
- **`q`**: quit

Preview all effects without a webcam:
```bash
python make_contact_sheet.py                # synthetic demo scene
python make_contact_sheet.py cam            # grab one webcam frame
python make_contact_sheet.py path/to/pic.jpg  # use your own image
```
This saves `effects_contact_sheet.png` showing the original image next to all 9 effects.
