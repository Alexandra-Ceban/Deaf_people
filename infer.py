"""Lip-read a video file with Auto-AVSR (video-only VSR).

Usage:
    .venv/bin/python infer.py path/to/video.mp4
    .venv/bin/python infer.py video.mp4 --ckpt weights/vsr_trlrs2lrs3vox2avsp_base.pth --save-crop crop.mp4
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from datamodule.transforms import VideoTransform  # noqa: E402
from lightning import ModelModule  # noqa: E402
from preparation.detectors.mediapipe.detector import LandmarksDetector  # noqa: E402
from preparation.detectors.mediapipe.video_process import VideoProcess  # noqa: E402

DEFAULT_CKPT = os.path.join(ROOT, "weights", "vsr_trlrs2lrs3vox2avsp_base.pth")


def load_video_25fps(path):
    """Re-encode to 25 fps (the model's training rate) and return RGB frames (T, H, W, 3)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "v25.mp4")
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-an", "-r", "25",
             "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", out],
            check=True,
        )
        cap = cv2.VideoCapture(out)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {path}")
    return np.stack(frames)


def save_crop(video, path):
    t, h, w, _ = video.shape
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for f in video:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--save-crop", help="Write the 88x88 mouth crop video here (for debugging)")
    a = p.parse_args()

    if not os.path.isfile(a.ckpt):
        sys.exit(f"Checkpoint not found: {a.ckpt}\nDownload it (see Model zoo in README.md) into weights/.")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found. Install it first (macOS: brew install ffmpeg).")

    t0 = time.time()
    args = argparse.Namespace(modality="video")
    model = ModelModule(args)
    model.model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    print(f"[model loaded in {time.time() - t0:.1f}s]", file=sys.stderr)

    t0 = time.time()
    video = load_video_25fps(a.video)
    landmarks = LandmarksDetector()(video)
    mouth = VideoProcess(convert_gray=False)(video, landmarks)
    if mouth is None:
        sys.exit("Mouth crop failed: no face found in the video.")
    if a.save_crop:
        save_crop(mouth, a.save_crop)
    x = torch.tensor(mouth).permute(0, 3, 1, 2)
    x = VideoTransform(subset="test")(x)
    print(f"[{len(video)} frames ({len(video) / 25:.1f}s) preprocessed in {time.time() - t0:.1f}s]",
          file=sys.stderr)

    t0 = time.time()
    with torch.no_grad():
        text = model(x)
    print(f"[decoded in {time.time() - t0:.1f}s]", file=sys.stderr)
    print(text)


if __name__ == "__main__":
    main()
