# Hand Frame FX

Hold both hands up in front of your webcam like you are framing a shot—a live visual effect appears **only inside the shape formed by your fingertips**.

Bring your two hands close together and spread them apart to cycle through effects, or use the keyboard controls below.

---

## Included Effects

1. `comic` — bold pop-art red/orange/yellow posterization
2. `glass` — frosted glassmorphism with diagonal sheen and grain
3. `duotone` — deep navy to violet to hot pink gradient map
4. `paper` — black-and-white ink outline on dotted stipple paper
5. `colorpop red` — black-and-white skin with a deep red background
6. `grid` — greyscale subject under a technical blueprint grid
7. `holographic` — iridescent surface-gradient sheen
8. `hero suit` — dark tactical tones with glowing edge outlines and particles
9. `neon bloom` — glowing neon edge lines on a dark background

---

## Requirements

- **Python 3.11** (recommended: [Python 3.11.9](https://www.python.org/downloads/release/python-3119/), because `mediapipe==0.10.21` ships prebuilt wheels for 3.11 and retains the `mp.solutions.hands` API)
- A working webcam (optional if you only want to run the contact sheet preview)

---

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
   *(On macOS/Linux: `python3.11 -m venv venv && source venv/bin/activate`)*

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Live Webcam App
```bash
python handy_eff.py
```

#### Controls (while the webcam window is focused)
- **Hands close together → apart**: switch to the next effect
- **`Space`**: manually switch to the next effect
- **`r`**: start / stop recording a video (`.mp4` / `.avi`, saved in the project folder without HUD overlays)
- **`l`**: toggle the hand-landmark skeleton overlay
- **`q`**: quit cleanly

### Preview All Effects (No Webcam Required)
```bash
python make_contact_sheet.py                # synthetic demo scene
python make_contact_sheet.py cam            # grab one webcam frame
python make_contact_sheet.py path/to/pic.jpg  # use your own image
```
This writes `effects_contact_sheet.png` showing the original image next to all 9 effects.

---

## Project Structure

```text
hand-frame-effects/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── handy_eff.py
└── make_contact_sheet.py
```

---

## Troubleshooting

- **`No suitable Python runtime found` or `mediapipe` install fails:** Make sure Python 3.11 (64-bit) is installed with **"Add python.exe to PATH"** checked.
- **Webcam window won't open:** Close other apps using your camera (Zoom, Teams, Discord, etc.) and try again.

---

## License

This project is licensed under the [MIT License](LICENSE).
