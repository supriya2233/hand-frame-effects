from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    camera_index: int = 0
    frame_width: int = 960
    frame_height: int = 540
    detect_scale: float = 0.5
    smoothing: float = 0.55
    near_on: float = 1.5
    near_off: float = 2.6
    hold_frames: int = 5
    change_cooldown: int = 5
    effect_work_resolution: int = 420
    recording_fps: int = 30
    show_skeleton: bool = False
    effect_strength: float = 1.0
    recording_directory: str | None = None
    frame_feather: int = 11
    palette: str = "default"
    palette_file: str | None = None
    video_path: str | None = None
