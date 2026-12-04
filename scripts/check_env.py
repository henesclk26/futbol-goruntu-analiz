"""Çalışma ortamı, Python sürümü, paket importu ve PyTorch CUDA doğrulama aracı."""

from __future__ import annotations

import os
import sys

import football_analytics


def main() -> None:
    print(f"Python           : {sys.version.split()[0]}")
    print(f"Paket yolu       : {football_analytics.__file__}")
    print(f"YOLO_AUTOINSTALL : {os.environ.get('YOLO_AUTOINSTALL')}")

    import cv2
    import gradio
    import lap
    import numpy as np
    import supervision as sv
    import torch
    import ultralytics

    print(f"PyTorch          : {torch.__version__}")
    print(f"CUDA mevcut      : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        print(f"GPU              : {props.name} ({vram_gb:.2f} GB VRAM)")
        print(f"CUDA runtime     : {torch.version.cuda}")
        x = torch.randn((256, 256), device="cuda", dtype=torch.float16)
        y = x @ x.T
        torch.cuda.synchronize()
        print(f"FP16 matmul      : OK (sum={float(y.float().sum()):.2f})")
    print(f"Ultralytics      : {ultralytics.__version__}")
    print(f"lap              : {lap.__version__}")
    print(f"Supervision      : {sv.__version__}")
    print(f"OpenCV           : {cv2.__version__}")
    print(f"NumPy            : {np.__version__}")
    print(f"Gradio           : {gradio.__version__}")


if __name__ == "__main__":
    main()
