"""Futbol Görüntü Analiz ve İstatistik Projesi (BM405)."""

from __future__ import annotations

import os

# Ultralytics'in çalışma zamanında sessizce paket kurmasını engelle (ADR-001).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

__version__ = "0.1.0"
