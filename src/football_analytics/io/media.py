"""Video ve fotoğraf okuma, çözünürlük/FPS doğrulama, hash ve video yazma yardımcıları."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from football_analytics.config import IOConfig
from football_analytics.schemas import MediaInfo, MediaType


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Büyük video/ağırlık dosyaları için bellek dostu SHA-256 özeti hesaplar."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Hash hesaplanacak dosya bulunamadı: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _detect_media_type(path: Path, io_cfg: IOConfig) -> MediaType:
    ext = path.suffix.lower()
    video_exts = {e.lower() for e in io_cfg.supported_video_exts}
    image_exts = {e.lower() for e in io_cfg.supported_image_exts}
    if ext in video_exts:
        return "video"
    if ext in image_exts:
        return "image"
    supported = sorted(video_exts | image_exts)
    raise ValueError(f"Desteklenmeyen dosya uzantısı '{ext}'. Desteklenenler: {supported}")


def load_image(path: str | Path) -> np.ndarray:
    """Türkçe/Unicode dosya yollarında güvenli BGR görüntü okur."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {file_path}")
    raw = np.fromfile(str(file_path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü çözümlenemedi: {file_path}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """Türkçe/Unicode dosya yollarında güvenli BGR görüntü kaydeder."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ext = file_path.suffix or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Görüntü kodlanamadı ({ext}): {file_path}")
    buf.tofile(str(file_path))
    return file_path


def inspect_media(path: str | Path, io_cfg: IOConfig | None = None) -> MediaInfo:
    """Video veya fotoğraf meta verilerini okur; 720p/FPS altı için uyarı üretir."""
    cfg = io_cfg or IOConfig()
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Medya dosyası bulunamadı: {file_path}")

    media_type = _detect_media_type(file_path, cfg)
    media_warnings: list[str] = []

    if media_type == "image":
        image = load_image(file_path)
        height, width = int(image.shape[0]), int(image.shape[1])
        if height < cfg.min_height:
            media_warnings.append(
                f"Düşük çözünürlük uyarısı: yükseklik {height}px (< {cfg.min_height}px)."
            )
        return MediaInfo(
            path=str(file_path),
            media_type="image",
            width=width,
            height=height,
            fps=None,
            frame_count=1,
            duration_sec=None,
            warnings=media_warnings,
        )

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {file_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise ValueError(f"Geçersiz video boyutları ({width}x{height}): {file_path}")

    if height < cfg.min_height:
        media_warnings.append(
            f"Düşük çözünürlük uyarısı: video yüksekliği {height}px (< {cfg.min_height}px)."
        )
    if fps <= 0:
        media_warnings.append("Video FPS bilgisi okunamadı; zaman hesaplamaları etkilenebilir.")
        fps_out: float | None = None
        duration_sec: float | None = None
    else:
        fps_out = fps
        if fps < cfg.min_fps:
            media_warnings.append(f"Düşük FPS uyarısı: {fps:.2f} FPS (< {cfg.min_fps:.1f} FPS).")
        duration_sec = (frame_count / fps) if frame_count > 0 else None

    return MediaInfo(
        path=str(file_path),
        media_type="video",
        width=width,
        height=height,
        fps=fps_out,
        frame_count=max(frame_count, 0),
        duration_sec=duration_sec,
        warnings=media_warnings,
    )


def _resolve_timestamp_sec(
    pos_msec: float,
    frame_idx: int,
    safe_fps: float,
    prev_timestamp_sec: float | None,
) -> float:
    """Değişken kare hızı (VFR) için `CAP_PROP_POS_MSEC` kullanır; bozuk değerde yedekler."""
    candidate = pos_msec / 1000.0 if pos_msec >= 0.0 else -1.0
    fallback = (
        prev_timestamp_sec + (1.0 / safe_fps)
        if prev_timestamp_sec is not None
        else frame_idx / safe_fps
    )
    if frame_idx == 0:
        return candidate if candidate >= 0.0 else 0.0
    if candidate <= 0.0:
        return fallback
    if prev_timestamp_sec is not None and candidate <= prev_timestamp_sec:
        return fallback
    return candidate


def iter_video_frames(
    path: str | Path,
    start_frame: int = 0,
    max_frames: int | None = None,
    stride: int = 1,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Videodan `(frame_idx, timestamp_sec, frame_bgr)` akışı üretir (VFR destekli)."""
    if start_frame < 0:
        raise ValueError("start_frame negatif olamaz.")
    if stride <= 0:
        raise ValueError("stride pozitif olmalıdır.")
    if max_frames is not None and max_frames < 0:
        raise ValueError("max_frames negatif olamaz.")

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {file_path}")

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {file_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        safe_fps = fps if fps > 0 else 25.0

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_idx = start_frame
        yielded = 0
        prev_ts: float | None = None
        while True:
            if max_frames is not None and yielded >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            timestamp_sec = _resolve_timestamp_sec(pos_msec, frame_idx, safe_fps, prev_ts)
            prev_ts = timestamp_sec
            if (frame_idx - start_frame) % stride == 0:
                yield frame_idx, timestamp_sec, frame
                yielded += 1
            frame_idx += 1
    finally:
        cap.release()


def iter_video_batches(
    path: str | Path,
    batch_size: int = 4,
    start_frame: int = 0,
    max_frames: int | None = None,
    stride: int = 1,
) -> Iterator[list[tuple[int, float, np.ndarray]]]:
    """Aşama 1 GPU batch çıkarımı için kareleri sabit boyutlu gruplar halinde üretir."""
    if batch_size <= 0:
        raise ValueError("batch_size pozitif olmalıdır.")
    batch: list[tuple[int, float, np.ndarray]] = []
    for item in iter_video_frames(
        path=path,
        start_frame=start_frame,
        max_frames=max_frames,
        stride=stride,
    ):
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


class VideoWriter:
    """Bağlam yöneticili OpenCV video yazıcı (varsayılan H.264 `avc1`, yedek `mp4v`)."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float,
        codec: str = "avc1",
        fallback_codec: str = "mp4v",
    ) -> None:
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("width, height ve fps pozitif olmalıdır.")
        self.output_path = Path(output_path)
        self.width = width
        self.height = height
        self.fps = fps
        self.codec = codec
        self.fallback_codec = fallback_codec
        self.actual_codec: str | None = None
        self._writer: cv2.VideoWriter | None = None
        self.frames_written: int = 0

    def open(self) -> VideoWriter:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))
        if writer.isOpened():
            self._writer = writer
            self.actual_codec = self.codec
            return self

        writer.release()
        if self.fallback_codec and self.fallback_codec != self.codec:
            warnings.warn(
                f"VideoWriter '{self.codec}' ile açılamadı; '{self.fallback_codec}' kullanılıyor.",
                RuntimeWarning,
                stacklevel=2,
            )
            fb_fourcc = cv2.VideoWriter_fourcc(*self.fallback_codec)
            fb_writer = cv2.VideoWriter(
                str(self.output_path), fb_fourcc, self.fps, (self.width, self.height)
            )
            if fb_writer.isOpened():
                self._writer = fb_writer
                self.actual_codec = self.fallback_codec
                return self
            fb_writer.release()

        raise RuntimeError(f"VideoWriter açılamadı: {self.output_path} (codec={self.codec})")

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("VideoWriter açık değil; önce open() veya 'with' kullanın.")
        h, w = frame.shape[:2]
        if (w, h) != (self.width, self.height):
            raise ValueError(
                f"Kare boyutu uyuşmuyor: beklenen ({self.width}x{self.height}), gelen ({w}x{h})."
            )
        self._writer.write(frame)
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> VideoWriter:
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
