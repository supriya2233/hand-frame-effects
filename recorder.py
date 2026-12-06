import os
from datetime import datetime

import cv2


def start_recording(width, height, fps, output_directory=None):
    """Open an MP4 or AVI recorder beside the app or in a chosen folder."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_directory = output_directory or os.path.dirname(
        os.path.abspath(__file__)
    )
    os.makedirs(output_directory, exist_ok=True)

    for extension, codec_name in ((".mp4", "mp4v"), (".avi", "XVID")):
        path = os.path.join(
            output_directory,
            f"hand_frame_fx_{stamp}{extension}",
        )
        writer = cv2.VideoWriter(
            path,
            cv2.VideoWriter_fourcc(*codec_name),
            fps,
            (width, height),
        )
        if writer.isOpened():
            print(f"Recording -> {path}  (press r to stop)")
            return writer, path
        writer.release()

    print("Could not open a video writer — recording unavailable.")
    return None, None
