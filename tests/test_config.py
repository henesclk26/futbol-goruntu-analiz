"""Konfigürasyon yükleme, birleştirme, doğrulama, ortam ayarı ve tohum testleri."""

from __future__ import annotations

import os

import numpy as np
import pytest

import football_analytics  # noqa: F401
from football_analytics.config import load_config, set_global_seed


def test_yolo_autoinstall_disabled_on_import() -> None:
    assert os.environ.get("YOLO_AUTOINSTALL") == "false"


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.project.seed == 42
    assert cfg.io.min_height == 720
    assert cfg.io.video_codec == "avc1"
    assert cfg.cmc.method == "sparseOptFlow"
    assert cfg.team.color_space == "hsv"
    assert cfg.team.crop_y_range == (0.20, 0.60)
    assert cfg.team.crop_x_range == (0.0, 1.0)
    assert cfg.detection.imgsz == 1280
    assert cfg.detection.class_names == {
        0: "ball",
        1: "goalkeeper",
        2: "player",
        3: "referee",
    }
    assert cfg.calibration.pitch_length_m == 105.0
    assert cfg.calibration.pitch_width_m == 68.0
    assert cfg.tracking.stitching.enabled is False


def test_load_config_with_deep_overrides() -> None:
    cfg = load_config(
        overrides={
            "calibration": {"pitch_length_m": 90.0, "pitch_width_m": 45.0},
            "tracking": {"player_tracker": "bytetrack", "stitching": {"enabled": True}},
        }
    )
    assert cfg.calibration.pitch_length_m == 90.0
    assert cfg.calibration.pitch_width_m == 45.0
    assert cfg.calibration.ema_alpha == 0.25
    assert cfg.tracking.player_tracker == "bytetrack"
    assert cfg.tracking.stitching.enabled is True
    assert cfg.tracking.stitching.max_gap_sec == 2.0


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="device"):
        load_config(overrides={"project": {"device": "tpu"}})

    with pytest.raises(ValueError, match="video_codec"):
        load_config(overrides={"io": {"video_codec": "h26"}})

    with pytest.raises(ValueError, match="cmc.method"):
        load_config(overrides={"cmc": {"method": "sparse_optflow"}})

    with pytest.raises(ValueError, match="crop_y_range"):
        load_config(overrides={"team": {"crop_y_range": [0.6, 0.2]}})

    with pytest.raises(ValueError, match="grass_hsv"):
        load_config(overrides={"team": {"grass_hsv_lower": [100, 40, 40]}})

    with pytest.raises(ValueError, match="Saha boyutları"):
        load_config(overrides={"calibration": {"pitch_length_m": -10.0}})

    with pytest.raises(ValueError, match="track_low_thresh"):
        load_config(overrides={"tracking": {"track_low_thresh": 0.8, "track_high_thresh": 0.5}})

    with pytest.raises(ValueError, match="heatmap_bins"):
        load_config(overrides={"stats": {"heatmap_bins": [0, 10]}})


def test_set_global_seed_determinism() -> None:
    set_global_seed(123)
    a = np.random.rand(5)
    set_global_seed(123)
    b = np.random.rand(5)
    assert np.allclose(a, b)
