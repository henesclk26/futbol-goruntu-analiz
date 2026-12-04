"""Merkezi YAML konfigürasyon yükleyici ve doğrulayıcı."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


@dataclass
class ProjectConfig:
    name: str = "football-analytics"
    seed: int = 42
    device: str = "auto"


@dataclass
class IOConfig:
    min_height: int = 720
    min_fps: float = 15.0
    supported_video_exts: list[str] = field(
        default_factory=lambda: [".mp4", ".avi", ".mov", ".mkv"]
    )
    supported_image_exts: list[str] = field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    )
    video_codec: str = "avc1"


@dataclass
class DetectionConfig:
    weights: str = "weights/yolo12s.pt"
    imgsz: int = 1280
    conf: float = 0.25
    iou: float = 0.45
    half: bool = True
    batch_size: int = 4
    class_names: dict[int, str] = field(
        default_factory=lambda: {
            0: "ball",
            1: "goalkeeper",
            2: "player",
            3: "referee",
        }
    )


@dataclass
class CMCConfig:
    enabled: bool = True
    method: str = "sparseOptFlow"
    downscale: int = 2


@dataclass
class TeamConfig:
    color_space: str = "hsv"
    lab_l_weight: float = 0.4
    crop_y_range: tuple[float, float] = (0.20, 0.60)
    crop_x_range: tuple[float, float] = (0.0, 1.0)
    grass_hsv_lower: tuple[int, int, int] = (35, 40, 40)
    grass_hsv_upper: tuple[int, int, int] = (85, 255, 255)
    sample_frames_for_fit: int = 60
    temporal_voting: str = "sliding_window"
    voting_window_frames: int = 45


@dataclass
class CalibrationConfig:
    mode: str = "manual"
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    ransac_reproj_thresh_px: float = 5.0
    ema_alpha: float = 0.25
    propagate_with_cmc: bool = True


@dataclass
class StitchingConfig:
    enabled: bool = False
    max_gap_sec: float = 2.0
    max_speed_mps: float = 10.0
    ambiguity_margin_m: float = 2.0


@dataclass
class BallTrackingConfig:
    max_jump_px: float = 120.0
    max_speed_mps: float = 38.0
    max_interp_gap_frames: int = 10
    require_inside_pitch: bool = True


@dataclass
class TrackingConfig:
    player_tracker: str = "botsort"
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer: int = 30
    match_thresh: float = 0.8
    stitching: StitchingConfig = field(default_factory=StitchingConfig)
    ball: BallTrackingConfig = field(default_factory=BallTrackingConfig)


@dataclass
class StatsConfig:
    max_interp_gap_sec: float = 0.5
    savgol_window_sec: float = 0.5
    savgol_polyorder: int = 2
    max_player_speed_mps: float = 11.0
    sprint_speed_kmh: float = 25.0
    sprint_min_duration_sec: float = 1.0
    min_track_duration_sec: float = 1.5
    heatmap_bins: tuple[int, int] = (42, 27)
    possession_radius_m: float = 2.0
    possession_min_frames: int = 4


@dataclass
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    io: IOConfig = field(default_factory=IOConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    cmc: CMCConfig = field(default_factory=CMCConfig)
    team: TeamConfig = field(default_factory=TeamConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.project.device not in {"auto", "cuda", "cpu"}:
            raise ValueError(f"Geçersiz device değeri: {self.project.device}")
        if self.io.min_height <= 0 or self.io.min_fps <= 0:
            raise ValueError("io.min_height ve io.min_fps pozitif olmalıdır.")
        if not self.io.video_codec or len(self.io.video_codec) != 4:
            raise ValueError(f"io.video_codec 4 karakterli FourCC olmalıdır: {self.io.video_codec}")

        if self.detection.imgsz <= 0 or self.detection.batch_size <= 0:
            raise ValueError("detection.imgsz ve batch_size pozitif olmalıdır.")
        if not (0.0 < self.detection.conf <= 1.0) or not (0.0 < self.detection.iou <= 1.0):
            raise ValueError("detection.conf ve iou (0, 1] aralığında olmalıdır.")
        if not self.detection.class_names:
            raise ValueError("detection.class_names boş olamaz.")

        if self.cmc.method not in {"sparseOptFlow", "orb", "none"}:
            raise ValueError(f"Geçersiz cmc.method: {self.cmc.method}")
        if self.cmc.downscale < 1:
            raise ValueError("cmc.downscale en az 1 olmalıdır.")

        if self.team.color_space not in {"hsv", "lab", "rgb", "hsv_trig"}:
            raise ValueError(f"Geçersiz team.color_space: {self.team.color_space}")
        if self.team.lab_l_weight < 0.0:
            raise ValueError("team.lab_l_weight negatif olamaz.")
        y0, y1 = self.team.crop_y_range
        x0, x1 = self.team.crop_x_range
        if not (0.0 <= y0 < y1 <= 1.0) or not (0.0 <= x0 < x1 <= 1.0):
            raise ValueError("team.crop_y_range ve crop_x_range [0, 1] içinde ve artan olmalıdır.")
        if len(self.team.grass_hsv_lower) != 3 or len(self.team.grass_hsv_upper) != 3:
            raise ValueError("team.grass_hsv_lower ve upper 3 elemanlı (H, S, V) olmalıdır.")
        hsv_max = (179, 255, 255)
        for lo, hi, bound in zip(self.team.grass_hsv_lower, self.team.grass_hsv_upper, hsv_max):
            if not (0 <= lo <= hi <= bound):
                raise ValueError(
                    "team.grass_hsv sınırları OpenCV HSV aralığında ve lo <= hi olmalı."
                )
        if self.team.sample_frames_for_fit < 1:
            raise ValueError("team.sample_frames_for_fit en az 1 olmalıdır.")
        if self.team.temporal_voting not in {"none", "track_majority", "sliding_window"}:
            raise ValueError(f"Geçersiz team.temporal_voting: {self.team.temporal_voting}")
        if self.team.voting_window_frames < 1:
            raise ValueError("team.voting_window_frames en az 1 olmalıdır.")

        if self.calibration.mode not in {"manual", "auto"}:
            raise ValueError(f"Geçersiz calibration.mode: {self.calibration.mode}")
        if self.calibration.pitch_length_m <= 0 or self.calibration.pitch_width_m <= 0:
            raise ValueError("Saha boyutları pozitif olmalıdır.")
        if self.calibration.ransac_reproj_thresh_px <= 0:
            raise ValueError("calibration.ransac_reproj_thresh_px pozitif olmalıdır.")
        if not (0.0 < self.calibration.ema_alpha <= 1.0):
            raise ValueError("calibration.ema_alpha (0, 1] aralığında olmalıdır.")

        if self.tracking.player_tracker not in {"botsort", "bytetrack"}:
            raise ValueError(f"Geçersiz tracking.player_tracker: {self.tracking.player_tracker}")
        for name in (
            "track_high_thresh",
            "track_low_thresh",
            "new_track_thresh",
            "match_thresh",
        ):
            val = getattr(self.tracking, name)
            if not (0.0 < val <= 1.0):
                raise ValueError(f"tracking.{name} (0, 1] aralığında olmalıdır: {val}")
        if self.tracking.track_low_thresh > self.tracking.track_high_thresh:
            raise ValueError("tracking.track_low_thresh <= track_high_thresh olmalıdır.")
        if self.tracking.track_buffer < 1:
            raise ValueError("tracking.track_buffer en az 1 olmalıdır.")
        if (
            self.tracking.stitching.max_gap_sec <= 0
            or self.tracking.stitching.max_speed_mps <= 0
            or self.tracking.stitching.ambiguity_margin_m < 0
        ):
            raise ValueError("tracking.stitching parametreleri geçersiz.")
        if (
            self.tracking.ball.max_jump_px <= 0
            or self.tracking.ball.max_speed_mps <= 0
            or self.tracking.ball.max_interp_gap_frames < 0
        ):
            raise ValueError("tracking.ball parametreleri geçersiz.")

        if self.stats.max_interp_gap_sec < 0 or self.stats.min_track_duration_sec < 0:
            raise ValueError("stats.max_interp_gap_sec ve min_track_duration_sec negatif olamaz.")
        if self.stats.savgol_window_sec <= 0 or self.stats.savgol_polyorder < 1:
            raise ValueError("stats.savgol_window_sec > 0 ve savgol_polyorder >= 1 olmalıdır.")
        if (
            self.stats.max_player_speed_mps <= 0
            or self.stats.sprint_speed_kmh <= 0
            or self.stats.sprint_min_duration_sec <= 0
        ):
            raise ValueError("Hız ve sprint eşikleri pozitif olmalıdır.")
        if self.stats.heatmap_bins[0] < 1 or self.stats.heatmap_bins[1] < 1:
            raise ValueError("stats.heatmap_bins değerleri en az 1 olmalıdır.")
        if self.stats.possession_radius_m <= 0 or self.stats.possession_min_frames < 1:
            raise ValueError("stats top sahipliği parametreleri pozitif olmalıdır.")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """YAML yapılandırma dosyasını yükler, isteğe bağlı overrides ile birleştirip doğrular."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Konfigürasyon dosyası bulunamadı: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    if overrides:
        raw = _deep_merge(raw, overrides)

    det_raw = dict(raw.get("detection", {}))
    if "class_names" in det_raw:
        det_raw["class_names"] = {int(k): str(v) for k, v in det_raw["class_names"].items()}

    team_raw = dict(raw.get("team", {}))
    for k in ("crop_y_range", "crop_x_range"):
        if k in team_raw:
            team_raw[k] = (float(team_raw[k][0]), float(team_raw[k][1]))
    for k in ("grass_hsv_lower", "grass_hsv_upper"):
        if k in team_raw:
            team_raw[k] = tuple(int(v) for v in team_raw[k])

    trk_raw = dict(raw.get("tracking", {}))
    stitching_cfg = StitchingConfig(**trk_raw.pop("stitching", {}))
    ball_cfg = BallTrackingConfig(**trk_raw.pop("ball", {}))

    stats_raw = dict(raw.get("stats", {}))
    if "heatmap_bins" in stats_raw:
        bins = stats_raw["heatmap_bins"]
        stats_raw["heatmap_bins"] = (int(bins[0]), int(bins[1]))

    cfg = AppConfig(
        project=ProjectConfig(**raw.get("project", {})),
        io=IOConfig(**raw.get("io", {})),
        detection=DetectionConfig(**det_raw),
        cmc=CMCConfig(**raw.get("cmc", {})),
        team=TeamConfig(**team_raw),
        calibration=CalibrationConfig(**raw.get("calibration", {})),
        tracking=TrackingConfig(**trk_raw, stitching=stitching_cfg, ball=ball_cfg),
        stats=StatsConfig(**stats_raw),
    )
    cfg.validate()
    return cfg


def set_global_seed(seed: int) -> None:
    """Tekrarlanabilirlik için Python, NumPy ve varsa PyTorch tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
