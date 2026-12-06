import argparse
import time

import numpy as np

from handy_eff import EFFECTS, apply_effect


def make_benchmark_frame(width, height):
    yy, xx = np.mgrid[0:height, 0:width]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[..., 0] = (xx * 255 / max(1, width)).astype(np.uint8)
    frame[..., 1] = (yy * 255 / max(1, height)).astype(np.uint8)
    frame[..., 2] = np.clip(xx + yy, 0, 255).astype(np.uint8)
    return frame


def benchmark(width=640, height=480, repeats=20):
    frame = make_benchmark_frame(width, height)
    print(f"Frame: {width}x{height}, repeats: {repeats}")
    for name, effect in EFFECTS:
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            apply_effect(effect, frame)
            elapsed.append((time.perf_counter() - start) * 1000)
        average = sum(elapsed) / len(elapsed)
        print(f"{name}: {average:.2f} ms")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Hand Frame FX effects")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    benchmark(args.width, args.height, args.repeats)


if __name__ == "__main__":
    main()
