"""Aşama 1 önbellek (Stage1Cache) serileştirme, ReID ve kaynak doğrulama testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import supervision as sv

from football_analytics.config import CMCConfig, DetectionConfig
from football_analytics.io import (
    build_cache_source_info,
    load_stage1_cache,
    save_stage1_cache,
    validate_cache_source,
)
from football_analytics.schemas import (
    ClassId,
    DetectionDataKey,
    MediaInfo,
    Stage1Cache,
    Stage1Frame,
)


def test_stage1_cache_roundtrip_full_with_reid_and_source(tmp_path: Path) -> None:
    fake_video = tmp_path / "mac_01.mp4"
    fake_video.write_bytes(b"fake-video-stream-v1")
    fake_weights = tmp_path / "yolo12s.pt"
    fake_weights.write_bytes(b"fake-weights-v1")

    det_cfg = DetectionConfig()
    cmc_cfg = CMCConfig()
    source_info = build_cache_source_info(fake_video, fake_weights, det_cfg, cmc_cfg)

    media_info = MediaInfo(
        path=str(fake_video),
        media_type="video",
        width=1280,
        height=720,
        fps=25.0,
        frame_count=3,
        duration_sec=0.12,
        warnings=[],
    )

    det0 = sv.Detections(
        xyxy=np.array([[10, 20, 50, 120], [200, 300, 215, 315]], dtype=np.float32),
        confidence=np.array([0.95, 0.72], dtype=np.float32),
        class_id=np.array([int(ClassId.PLAYER), int(ClassId.BALL)], dtype=np.int32),
        data={
            DetectionDataKey.COLOR_FEATURE: np.array(
                [[50.0, 12.0, -5.0], [0.0, 0.0, 0.0]], dtype=np.float32
            ),
            DetectionDataKey.REID_FEATURE: np.array(
                [[0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
            ),
        },
    )
    det1 = sv.Detections.empty()
    det2 = sv.Detections(
        xyxy=np.array([[15, 25, 55, 125]], dtype=np.float32),
        confidence=np.array([0.88], dtype=np.float32),
        class_id=np.array([int(ClassId.GOALKEEPER)], dtype=np.int32),
        data={
            DetectionDataKey.COLOR_FEATURE: np.array([[70.0, -10.0, 25.0]], dtype=np.float32),
            DetectionDataKey.REID_FEATURE: np.array([[0.5, 0.6, 0.7, 0.8]], dtype=np.float32),
        },
    )

    cmc_id = np.array([[1.0, 0.0, 1.5], [0.0, 1.0, -0.5]], dtype=np.float32)
    kp0 = np.array([[100.0, 200.0, 0.9], [500.0, 200.0, 0.85]], dtype=np.float32)

    cache = Stage1Cache(
        media_info=media_info,
        frames=[
            Stage1Frame(0, 0.0, det0, cmc_matrix=None, pitch_keypoints=kp0),
            Stage1Frame(1, 0.04, det1, cmc_matrix=cmc_id, pitch_keypoints=None),
            Stage1Frame(2, 0.08, det2, cmc_matrix=cmc_id, pitch_keypoints=kp0),
        ],
        source=source_info,
        stage1_elapsed_sec=1.23,
        metadata={"note": "phase0.5"},
    )

    out_file = save_stage1_cache(cache, tmp_path / "stage1_test")
    assert out_file.suffix == ".npz"

    with np.load(out_file, allow_pickle=False) as raw:
        assert "header_json" in raw.files
        assert "reid_features" in raw.files

    loaded = load_stage1_cache(out_file)
    assert loaded.media_info == media_info
    assert loaded.source == source_info
    assert loaded.stage1_elapsed_sec == 1.23
    assert len(loaded.frames) == 3

    # Kare 0 + ReID round-trip
    assert np.allclose(
        loaded.frames[0].detections.data[DetectionDataKey.REID_FEATURE],
        det0.data[DetectionDataKey.REID_FEATURE],
    )
    assert np.allclose(
        loaded.frames[2].detections.data[DetectionDataKey.COLOR_FEATURE],
        det2.data[DetectionDataKey.COLOR_FEATURE],
    )

    # Kaynak doğrulama: aynı dosya ve ayarlarla geçmeli
    validate_cache_source(
        loaded,
        video_path=fake_video,
        weights_path=fake_weights,
        detection_cfg=det_cfg,
        cmc_cfg=cmc_cfg,
    )

    # Ağırlık değiştiğinde sessizce kullanılmamalı, hata vermeli
    new_weights = tmp_path / "yolo12s_v2.pt"
    new_weights.write_bytes(b"fake-weights-v2-different")
    with pytest.raises(ValueError, match="ağırlık SHA-256"):
        validate_cache_source(loaded, weights_path=new_weights)

    # Tespit ayarı değiştiğinde hata vermeli
    with pytest.raises(ValueError, match="detection ayarları"):
        validate_cache_source(loaded, detection_cfg=DetectionConfig(imgsz=640))
