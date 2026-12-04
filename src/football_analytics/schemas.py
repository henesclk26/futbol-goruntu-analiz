"""Modüller arası sabit veri sözleşmeleri (ADR-003).

Kare içi tespit/takım/iz verisi `supervision.Detections` ile taşınır;
türetilmiş analiz çıktıları ve önbellek zarfları tip güvenli dataclass'lardır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal

import numpy as np
import supervision as sv


class ClassId(IntEnum):
    """Sabit 4 sınıflı nesne tespiti kimlikleri."""

    BALL = 0
    GOALKEEPER = 1
    PLAYER = 2
    REFEREE = 3


class TeamId(IntEnum):
    """Takım ayrımı etiketleri."""

    UNKNOWN = -1
    TEAM_A = 0
    TEAM_B = 1


class DetectionDataKey:
    """`supervision.Detections.data` sözlüğü için sabit anahtar adları."""

    TEAM_ID = "team_id"
    ROLE_ID = "role_id"
    COLOR_FEATURE = "color_feature"
    REID_FEATURE = "reid_feature"
    PITCH_XY = "pitch_xy"


MediaType = Literal["video", "image"]
HomographySource = Literal["manual", "auto", "cmc_propagated", "invalid"]


@dataclass
class MediaInfo:
    """Video veya fotoğraf girdisinin doğrulanmış meta verisi."""

    path: str
    media_type: MediaType
    width: int
    height: int
    fps: float | None
    frame_count: int
    duration_sec: float | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class CacheSourceInfo:
    """Aşama 1 önbelleğinin hangi video, ağırlık ve ayarlarla üretildiğini kaydeder (ADR-002)."""

    video_sha256: str
    weights_sha256: str
    detection_config: dict[str, Any] = field(default_factory=dict)
    cmc_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class HomographyResult:
    """Görüntü piksel düzleminden (x, y) saha metre düzlemine (X, Y) 3×3 homografi."""

    frame_idx: int
    matrix: np.ndarray | None  # shape (3, 3), dtype float64
    source: HomographySource
    inlier_count: int = 0
    reproj_error_px: float | None = None
    is_valid: bool = False


@dataclass
class Stage1Frame:
    """Aşama 1 (görüntü/GPU geçişi) kare bazlı çıktısı — önbelleğe yazılabilir (ADR-002)."""

    frame_idx: int
    timestamp_sec: float
    detections: sv.Detections
    cmc_matrix: np.ndarray | None = None  # shape (2, 3), dtype float32 (prev -> curr)
    pitch_keypoints: np.ndarray | None = None  # shape (K, 3): [x, y, conf], dtype float32


@dataclass
class Stage1Cache:
    """Tüm video/fotoğraf için Aşama 1 ara veri katmanı."""

    media_info: MediaInfo
    frames: list[Stage1Frame]
    source: CacheSourceInfo | None = None
    stage1_elapsed_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameAnalysis:
    """Aşama 2 (takip, takım oylama, homografi, sahiplik) sonrası kare çıktısı."""

    frame_idx: int
    timestamp_sec: float
    detections: sv.Detections
    ball_image_xy: tuple[float, float] | None = None
    ball_pitch_xy: tuple[float, float] | None = None
    ball_interpolated: bool = False
    homography: HomographyResult | None = None
    possession_team_id: int = int(TeamId.UNKNOWN)


@dataclass
class TrackPoint:
    """Tek bir karedeki 2B saha yörünge noktası."""

    frame_idx: int
    timestamp_sec: float
    x_m: float
    y_m: float
    speed_mps: float = 0.0
    interpolated: bool = False


@dataclass
class SprintEvent:
    """En az `sprint_min_duration_sec` süren `>= sprint_speed_kmh` koşu olayı."""

    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    max_speed_kmh: float
    distance_m: float


@dataclass
class PlayerStats:
    """Tek bir takip kimliği (oyuncu/kaleci) için özet fiziksel istatistikler."""

    track_id: int
    team_id: int
    role_id: int
    active_frames: int
    active_duration_sec: float
    total_distance_m: float
    avg_speed_kmh: float
    max_speed_kmh: float
    sprint_count: int
    sprints: list[SprintEvent] = field(default_factory=list)
    heatmap: np.ndarray | None = None  # shape (bins_y, bins_x)


@dataclass
class TeamPossession:
    """Takım bazlı top sahipliği özeti."""

    team_a_frames: int = 0
    team_b_frames: int = 0
    unknown_frames: int = 0

    @property
    def team_a_pct(self) -> float:
        total = self.team_a_frames + self.team_b_frames
        return (100.0 * self.team_a_frames / total) if total > 0 else 0.0

    @property
    def team_b_pct(self) -> float:
        total = self.team_a_frames + self.team_b_frames
        return (100.0 * self.team_b_frames / total) if total > 0 else 0.0


@dataclass
class MatchAnalysis:
    """Uçtan uca video veya fotoğraf analizi üst seviye sonucu."""

    media_info: MediaInfo
    pitch_length_m: float
    pitch_width_m: float
    frames: list[FrameAnalysis]
    player_stats: list[PlayerStats] = field(default_factory=list)
    possession: TeamPossession = field(default_factory=TeamPossession)
    stage1_elapsed_sec: float = 0.0
    stage2_elapsed_sec: float = 0.0
    total_elapsed_sec: float = 0.0

    @property
    def end_to_end_fps(self) -> float:
        if self.total_elapsed_sec <= 0 or not self.frames:
            return 0.0
        return len(self.frames) / self.total_elapsed_sec
