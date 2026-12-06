import json

import numpy as np


BUILTIN_PALETTES = {
    "default": {
        "comic": [
            (0.00, (20, 0, 10)),
            (0.30, (30, 20, 215)),
            (0.60, (30, 140, 255)),
            (0.80, (70, 235, 255)),
            (1.00, (240, 250, 255)),
        ],
        "duotone": [
            (0.00, (70, 20, 10)),
            (0.33, (140, 40, 120)),
            (0.67, (90, 60, 235)),
            (1.00, (225, 215, 255)),
        ],
    },
    "sunset": {
        "comic": [
            (0.00, (20, 10, 20)),
            (0.35, (50, 50, 230)),
            (0.65, (40, 150, 255)),
            (1.00, (240, 220, 255)),
        ],
        "duotone": [
            (0.00, (40, 10, 30)),
            (0.50, (100, 70, 210)),
            (1.00, (230, 180, 255)),
        ],
    },
    "ocean": {
        "comic": [
            (0.00, (20, 20, 30)),
            (0.35, (110, 50, 40)),
            (0.65, (220, 150, 50)),
            (1.00, (255, 235, 180)),
        ],
        "duotone": [
            (0.00, (40, 30, 20)),
            (0.50, (130, 100, 40)),
            (1.00, (245, 220, 150)),
        ],
    },
}

CUSTOM_PALETTES = {}


def load_palette_file(path):
    with open(path, "r", encoding="utf-8") as palette_file:
        data = json.load(palette_file)
    if not isinstance(data, dict):
        raise ValueError("Palette JSON must contain named palettes.")
    for name, colors in data.items():
        if not isinstance(colors, dict):
            raise ValueError(f"Palette '{name}' must contain effect color lists.")
        CUSTOM_PALETTES[name] = colors
    return sorted(set(BUILTIN_PALETTES) | set(CUSTOM_PALETTES))


def get_palette(name):
    if name in CUSTOM_PALETTES:
        return CUSTOM_PALETTES[name]
    if name in BUILTIN_PALETTES:
        return BUILTIN_PALETTES[name]
    raise ValueError(f"Unknown palette '{name}'.")

