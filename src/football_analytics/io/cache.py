"""Aşama 1 ara veri önbelleği (Stage1Cache) serileştirme ve kaynak doğrulama katmanı (ADR-002).

Pickle kullanmadan tek bir sıkıştırılmış `.npz` dosyasında güvenli (`allow_pickle=False`)
okuma/yazma sağlar; video/ağırlık SHA-256 hash ve ayar parmak iziyle kaynak bütünlüğünü korur.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import supervision as sv

from football_analytics.config import CMCConfig, DetectionConfig
from football_analytics.io.media import compute_file_sha256
from football_analytics.schemas import (
    CacheSourceInfo,
    DetectionDataKey,
    MediaInfo,
    Stage1Cache,
    Stage1Frame,
)

CACHE_FORMAT_VERSION = 2


def _normalize_detection_cfg(cfg: DetectionConfig | dict[str, Any]) -> dict[str, Any]:
    raw = asdict(cfg) if isinstance(cfg, DetectionConfig) else dict(cfg)
    class_names = raw.get("class_names", {})
    return {
        "imgsz": int(raw["imgsz"]),
        "conf": float(raw["conf"]),
        "iou": float(raw["iou"]),
        "half": bool(raw["half"]),
        "class_names": {str(k): str(v) for k, v in class_names.items()},
    }


def _normalize_cmc_cfg(cfg: CMCConfig | dict[str, Any]) -> dict[str, Any]:
    raw = asdict(cfg) if isinstance(cfg, CMCConfig) else dict(cfg)
    return {
        "enabled": bool(raw["enabled"]),
        "method": str(raw["method"]),
        "downscale": int(raw["downscale"]),
    }


def build_cache_source_info(
    video_path: str | Path,
    weights_path: str | Path,
    detection_cfg: DetectionConfig | dict[str, Any],
    cmc_cfg: CMCConfig | dict[str, Any],
) -> CacheSourceInfo:
    """Video/ağırlık dosyaları ve yapılandırmadan önbellek kaynak parmak izi oluşturur."""
    return CacheSourceInfo(
        video_sha256=compute_file_sha256(video_path),
        weights_sha256=compute_file_sha256(weights_path),
        detection_config=_normalize_detection_cfg(detection_cfg),
        cmc_config=_normalize_cmc_cfg(cmc_cfg),
    )


def validate_cache_source(
    cache: Stage1Cache,
    *,
    video_path: str | Path | None = None,
    weights_path: str | Path | None = None,
    detection_cfg: DetectionConfig | dict[str, Any] | None = None,
    cmc_cfg: CMCConfig | dict[str, Any] | None = None,
) -> None:
    """Yüklenen önbelleğin mevcut video, ağırlık ve ayarlarla eşleştiğini doğrular."""
    if cache.source is None:
        raise ValueError("Önbellekte kaynak bilgisi (CacheSourceInfo) yok; doğrulama yapılamadı.")

    mismatches: list[str] = []
    if video_path is not None:
        actual = compute_file_sha256(video_path)
        if actual != cache.source.video_sha256:
            mismatches.append("video SHA-256 uyuşmuyor")

    if weights_path is not None:
        actual = compute_file_sha256(weights_path)
        if actual != cache.source.weights_sha256:
            mismatches.append("model ağırlık SHA-256 uyuşmuyor")

    if detection_cfg is not None:
        expected_det = _normalize_detection_cfg(detection_cfg)
        cached_det = _normalize_detection_cfg(cache.source.detection_config)
        if expected_det != cached_det:
            mismatches.append(
                f"detection ayarları uyuşmuyor (önbellek={cached_det}, beklenen={expected_det})"
            )

    if cmc_cfg is not None:
        expected_cmc = _normalize_cmc_cfg(cmc_cfg)
        cached_cmc = _normalize_cmc_cfg(cache.source.cmc_config)
        if expected_cmc != cached_cmc:
            mismatches.append(
                f"cmc ayarları uyuşmuyor (önbellek={cached_cmc}, beklenen={expected_cmc})"
            )

    if mismatches:
        raise ValueError("Önbellek kaynak doğrulaması başarısız: " + "; ".join(mismatches))


def _find_feature_dim(frames: list[Stage1Frame], key: str) -> int | None:
    for frame in frames:
        feat = frame.detections.data.get(key)
        if feat is not None and len(feat) > 0:
            arr = np.asarray(feat, dtype=np.float32)
            if arr.ndim == 2:
                return int(arr.shape[1])
    return None


def _collect_feature_parts(
    frames: list[Stage1Frame],
    key: str,
    dim: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    if dim is None:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.bool_)

    parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    for frame in frames:
        det = frame.detections
        n = len(det)
        if n == 0:
            continue
        feat = det.data.get(key)
        if feat is not None and len(feat) == n:
            arr = np.asarray(feat, dtype=np.float32)
            if arr.shape != (n, dim):
                raise ValueError(f"{key} boyutu ({n}, {dim}) olmalıdır, gelen: {arr.shape}")
            parts.append(arr)
            valid_parts.append(np.ones(n, dtype=np.bool_))
        else:
            parts.append(np.zeros((n, dim), dtype=np.float32))
            valid_parts.append(np.zeros(n, dtype=np.bool_))

    if not parts:
        return np.zeros((0, dim), dtype=np.float32), np.zeros((0,), dtype=np.bool_)
    return np.concatenate(parts, axis=0), np.concatenate(valid_parts, axis=0)


def save_stage1_cache(cache: Stage1Cache, output_path: str | Path) -> Path:
    """`Stage1Cache` nesnesini pickle içermeyen `.npz` dosyasına kaydeder."""
    path = Path(output_path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    num_frames = len(cache.frames)
    frame_indices = np.array([f.frame_idx for f in cache.frames], dtype=np.int64)
    timestamps = np.array([f.timestamp_sec for f in cache.frames], dtype=np.float64)

    offsets = np.zeros(num_frames + 1, dtype=np.int64)
    xyxy_parts: list[np.ndarray] = []
    conf_parts: list[np.ndarray] = []
    cls_parts: list[np.ndarray] = []

    color_dim = _find_feature_dim(cache.frames, DetectionDataKey.COLOR_FEATURE)
    reid_dim = _find_feature_dim(cache.frames, DetectionDataKey.REID_FEATURE)

    cmc_valid = np.zeros(num_frames, dtype=np.bool_)
    cmc_matrices = np.zeros((num_frames, 2, 3), dtype=np.float32)

    kp_count: int | None = None
    for frame in cache.frames:
        if frame.pitch_keypoints is not None:
            kp_arr = np.asarray(frame.pitch_keypoints, dtype=np.float32)
            if kp_arr.ndim == 2 and kp_arr.shape[1] == 3:
                kp_count = int(kp_arr.shape[0])
                break
    kp_valid = np.zeros(num_frames, dtype=np.bool_)
    kp_array = (
        np.zeros((num_frames, kp_count, 3), dtype=np.float32)
        if kp_count is not None
        else np.zeros((0, 0, 3), dtype=np.float32)
    )

    cursor = 0
    for i, frame in enumerate(cache.frames):
        det = frame.detections
        n = len(det)
        offsets[i] = cursor
        cursor += n

        if n > 0:
            xyxy_parts.append(np.asarray(det.xyxy, dtype=np.float32))
            conf = (
                np.asarray(det.confidence, dtype=np.float32)
                if det.confidence is not None
                else np.ones(n, dtype=np.float32)
            )
            cls = (
                np.asarray(det.class_id, dtype=np.int32)
                if det.class_id is not None
                else np.full(n, -1, dtype=np.int32)
            )
            conf_parts.append(conf)
            cls_parts.append(cls)

        if frame.cmc_matrix is not None:
            cmc = np.asarray(frame.cmc_matrix, dtype=np.float32)
            if cmc.shape != (2, 3):
                raise ValueError(f"cmc_matrix (2, 3) boyutunda olmalıdır, gelen: {cmc.shape}")
            cmc_matrices[i] = cmc
            cmc_valid[i] = True

        if frame.pitch_keypoints is not None and kp_count is not None:
            kp = np.asarray(frame.pitch_keypoints, dtype=np.float32)
            if kp.shape != (kp_count, 3):
                raise ValueError(
                    f"pitch_keypoints ({kp_count}, 3) boyutunda olmalıdır, gelen: {kp.shape}"
                )
            kp_array[i] = kp
            kp_valid[i] = True

    offsets[num_frames] = cursor

    xyxy_all = (
        np.concatenate(xyxy_parts, axis=0) if xyxy_parts else np.zeros((0, 4), dtype=np.float32)
    )
    conf_all = (
        np.concatenate(conf_parts, axis=0) if conf_parts else np.zeros((0,), dtype=np.float32)
    )
    cls_all = np.concatenate(cls_parts, axis=0) if cls_parts else np.zeros((0,), dtype=np.int32)

    color_all, color_valid_all = _collect_feature_parts(
        cache.frames, DetectionDataKey.COLOR_FEATURE, color_dim
    )
    reid_all, reid_valid_all = _collect_feature_parts(
        cache.frames, DetectionDataKey.REID_FEATURE, reid_dim
    )

    header: dict[str, Any] = {
        "format_version": CACHE_FORMAT_VERSION,
        "media_info": asdict(cache.media_info),
        "source": asdict(cache.source) if cache.source is not None else None,
        "stage1_elapsed_sec": float(cache.stage1_elapsed_sec),
        "metadata": cache.metadata,
        "has_color": color_dim is not None,
        "has_reid": reid_dim is not None,
        "has_keypoints": kp_count is not None,
    }
    header_raw = json.dumps(header, ensure_ascii=False).encode("utf-8")
    header_bytes = np.frombuffer(header_raw, dtype=np.uint8)

    np.savez_compressed(
        path,
        header_json=header_bytes,
        frame_indices=frame_indices,
        timestamps=timestamps,
        offsets=offsets,
        xyxy=xyxy_all,
        confidence=conf_all,
        class_id=cls_all,
        color_features=color_all,
        color_valid=color_valid_all,
        reid_features=reid_all,
        reid_valid=reid_valid_all,
        cmc_matrices=cmc_matrices,
        cmc_valid=cmc_valid,
        pitch_keypoints=kp_array,
        kp_valid=kp_valid,
    )
    return path


def load_stage1_cache(cache_path: str | Path) -> Stage1Cache:
    """`.npz` dosyasından `Stage1Cache` nesnesini güvenli (`allow_pickle=False`) yükler."""
    path = Path(cache_path)
    if not path.exists():
        raise FileNotFoundError(f"Önbellek dosyası bulunamadı: {path}")

    with np.load(path, allow_pickle=False) as data:
        header = json.loads(data["header_json"].tobytes().decode("utf-8"))
        version = header.get("format_version")
        if version != CACHE_FORMAT_VERSION:
            raise ValueError(
                f"Desteklenmeyen önbellek sürümü: {version} (beklenen: {CACHE_FORMAT_VERSION})"
            )

        media_info = MediaInfo(**header["media_info"])
        source_raw = header.get("source")
        source = CacheSourceInfo(**source_raw) if source_raw is not None else None
        has_color = bool(header.get("has_color", False))
        has_reid = bool(header.get("has_reid", False))
        has_keypoints = bool(header.get("has_keypoints", False))

        frame_indices = data["frame_indices"]
        timestamps = data["timestamps"]
        offsets = data["offsets"]
        xyxy_all = data["xyxy"]
        conf_all = data["confidence"]
        cls_all = data["class_id"]
        color_all = data["color_features"]
        color_valid_all = data["color_valid"]
        reid_all = data["reid_features"]
        reid_valid_all = data["reid_valid"]
        cmc_matrices = data["cmc_matrices"]
        cmc_valid = data["cmc_valid"]
        kp_array = data["pitch_keypoints"]
        kp_valid = data["kp_valid"]

    frames: list[Stage1Frame] = []
    for i in range(len(frame_indices)):
        start, end = int(offsets[i]), int(offsets[i + 1])
        if end > start:
            det_data: dict[str, np.ndarray] = {}
            if has_color and bool(np.any(color_valid_all[start:end])):
                det_data[DetectionDataKey.COLOR_FEATURE] = color_all[start:end].copy()
            if has_reid and bool(np.any(reid_valid_all[start:end])):
                det_data[DetectionDataKey.REID_FEATURE] = reid_all[start:end].copy()
            det = sv.Detections(
                xyxy=xyxy_all[start:end].copy(),
                confidence=conf_all[start:end].copy(),
                class_id=cls_all[start:end].copy(),
                data=det_data,
            )
        else:
            det = sv.Detections.empty()

        cmc = cmc_matrices[i].copy() if bool(cmc_valid[i]) else None
        kp = kp_array[i].copy() if (has_keypoints and bool(kp_valid[i])) else None

        frames.append(
            Stage1Frame(
                frame_idx=int(frame_indices[i]),
                timestamp_sec=float(timestamps[i]),
                detections=det,
                cmc_matrix=cmc,
                pitch_keypoints=kp,
            )
        )

    return Stage1Cache(
        media_info=media_info,
        frames=frames,
        source=source,
        stage1_elapsed_sec=float(header.get("stage1_elapsed_sec", 0.0)),
        metadata=dict(header.get("metadata", {})),
    )
