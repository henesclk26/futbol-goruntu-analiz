"""Medya okuma, 720p/FPS uyarıları, VFR zaman damgası, SHA-256 ve VideoWriter testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from football_analytics.config import IOConfig
from football_analytics.io import (
    VideoWriter,
    compute_file_sha256,
    inspect_media,
    iter_video_batches,
    iter_video_frames,
    load_image,
    save_image,
)
from football_analytics.io.media import _resolve_timestamp_sec


def _create_synthetic_video(
    path: Path,
    width: int,
    height: int,
    fps: float,
    num_frames: int,
    codec: str = "avc1",
) -> VideoWriter:
    writer = VideoWriter(path, width=width, height=height, fps=fps, codec=codec)
    with writer:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
            writer.write(frame)
    return writer


def test_image_unicode_path_and_resolution_warning(tmp_path: Path) -> None:
    unicode_dir = tmp_path / "görüntü_çalışması"
    img_720 = unicode_dir / "saha_720p.png"
    img_480 = unicode_dir / "saha_480p.jpg"

    save_image(img_720, np.zeros((720, 1280, 3), dtype=np.uint8))
    save_image(img_480, np.zeros((480, 854, 3), dtype=np.uint8))

    loaded = load_image(img_720)
    assert loaded.shape == (720, 1280, 3)

    info_720 = inspect_media(img_720, IOConfig())
    assert info_720.media_type == "image"
    assert info_720.width == 1280 and info_720.height == 720
    assert info_720.warnings == []

    info_480 = inspect_media(img_480, IOConfig())
    assert len(info_480.warnings) == 1
    assert "480px" in info_480.warnings[0]


def test_video_inspect_warnings_and_iteration(tmp_path: Path) -> None:
    video_path = tmp_path / "test_clip.mp4"
    writer = _create_synthetic_video(video_path, width=640, height=480, fps=10.0, num_frames=10)
    assert writer.actual_codec in {"avc1", "mp4v"}

    info = inspect_media(video_path, IOConfig())
    assert info.media_type == "video"
    assert info.width == 640 and info.height == 480
    assert info.frame_count == 10
    assert len(info.warnings) == 2  # hem çözünürlük hem FPS uyarısı

    frames = list(iter_video_frames(video_path, start_frame=2, max_frames=3, stride=2))
    assert [idx for idx, _, _ in frames] == [2, 4, 6]
    # Zaman damgaları kesinlikle artan (monoton) olmalı
    ts = [t for _, t, _ in frames]
    assert ts[0] < ts[1] < ts[2]

    batches = list(iter_video_batches(video_path, batch_size=4))
    assert [len(b) for b in batches] == [4, 4, 2]


def test_vfr_timestamp_resolution_and_fallback() -> None:
    # VFR kareleri: 0ms -> 33ms -> 83ms (değişken aralık korunmalı)
    t0 = _resolve_timestamp_sec(0.0, frame_idx=0, safe_fps=30.0, prev_timestamp_sec=None)
    t1 = _resolve_timestamp_sec(33.0, frame_idx=1, safe_fps=30.0, prev_timestamp_sec=t0)
    t2 = _resolve_timestamp_sec(83.0, frame_idx=2, safe_fps=30.0, prev_timestamp_sec=t1)
    assert t0 == pytest.approx(0.0)
    assert t1 == pytest.approx(0.033)
    assert t2 == pytest.approx(0.083)

    # Bozuk (0.0 veya geriye giden) POS_MSEC durumunda monoton fallback devreye girmeli
    t3 = _resolve_timestamp_sec(0.0, frame_idx=3, safe_fps=25.0, prev_timestamp_sec=t2)
    assert t3 == pytest.approx(0.083 + 0.04)


def test_compute_file_sha256(tmp_path: Path) -> None:
    f = tmp_path / "sample.bin"
    f.write_bytes(b"futbol-analiz-test")
    h1 = compute_file_sha256(f)
    h2 = compute_file_sha256(f)
    assert h1 == h2 and len(h1) == 64


def test_unsupported_extension_and_missing_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("merhaba", encoding="utf-8")

    with pytest.raises(ValueError, match="Desteklenmeyen"):
        inspect_media(bad_file)

    with pytest.raises(FileNotFoundError):
        inspect_media(tmp_path / "yok.mp4")


def test_video_writer_dimension_mismatch(tmp_path: Path) -> None:
    out_path = tmp_path / "out.mp4"
    with VideoWriter(out_path, width=320, height=240, fps=25.0) as writer:
        with pytest.raises(ValueError, match="uyuşmuyor"):
            writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
