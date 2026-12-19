"""Lip-read a video file with Auto-AVSR (video-only VSR).

Usage (with the virtual environment activated):
    python infer.py path/to/video.mp4
    python infer.py video.mp4 --ckpt weights/vsr_trlrs2lrs3vox2avsp_base.pth --save-crop crop.mp4

For videos longer than about 15 seconds use demo.py, which splits them first.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import threading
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
# The value the model was evaluated with. About 10 is much faster on a CPU and usually gives almost the same text.
DEFAULT_BEAM_SIZE = 40
BEAM_SIZE_HELP = f"number of sentences the decoder keeps while it searches (default {DEFAULT_BEAM_SIZE}); fewer is faster"
DEVICES = ["auto", "cpu", "cuda", "mps"]
DEVICE_HELP = "where the model runs; auto uses an NVIDIA GPU (cuda) if there is one, otherwise the CPU"


class LipReadError(Exception):
    """A problem the user can act on (missing file, no face in the video, ...)."""


def run_ffmpeg(args):
    """Run ffmpeg from PATH, or the copy bundled with the imageio-ffmpeg package."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
        except ImportError:
            raise LipReadError("ffmpeg not found. Install it, or run: pip install imageio-ffmpeg") from None
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run([exe, "-nostdin", "-loglevel", "error", "-y", *args],
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise LipReadError(f"ffmpeg failed: {result.stderr.strip()}")


def load_video_25fps(path):
    """Re-encode to 25 fps (the model's training rate) and return RGB frames (T, H, W, 3)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "v25.mp4")
        run_ffmpeg(["-i", path, "-an", "-r", "25", "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", out])
        cap = cv2.VideoCapture(out)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    if not frames:
        raise LipReadError(f"No frames could be read from {path}")
    return np.stack(frames)


def save_crop(video, path):
    t, h, w, _ = video.shape
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for f in video:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def pick_device(name="auto"):
    """Return the torch device for name. "auto" uses CUDA if it is available, otherwise the CPU.

    "auto" does not choose Apple's MPS: on an M-series Mac the beam search, which does many
    small steps, decoded about 2 times slower on MPS than on the CPU.
    """
    available = {"cpu": True, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if name == "auto":
        return torch.device("cuda" if available["cuda"] else "cpu")
    if name not in available:
        raise LipReadError(f"Unknown device: {name}. Use one of: {', '.join(DEVICES)}")
    if not available[name]:
        raise LipReadError(f"The device '{name}' is not available on this computer. Use --device cpu")
    return torch.device(name)


class LipReader:
    """Loads the model once; call transcribe() for as many videos as needed."""

    def __init__(self, ckpt=DEFAULT_CKPT, beam_size=DEFAULT_BEAM_SIZE, device="auto"):
        if not os.path.isfile(ckpt):
            raise LipReadError(f"Model weights not found: {ckpt}\nDownload them with: python download_weights.py")
        if beam_size < 1:
            raise LipReadError(f"The beam size must be 1 or more, not {beam_size}")
        self.device = pick_device(device)
        t0 = time.time()
        self.model = ModelModule(argparse.Namespace(modality="video", beam_size=beam_size))
        self.model.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.model.to(self.device).eval()
        self.detector = LandmarksDetector()
        self.video_process = VideoProcess(convert_gray=False)
        self.transform = VideoTransform(subset="test")
        self.lock = threading.Lock()  # the model and the detector can only read one video at a time
        print(f"[model loaded on {self.device} in {time.time() - t0:.1f}s]", file=sys.stderr)

    def crop_mouth(self, video):
        try:
            mouth = self.video_process(video, self.detector(video))
        except AssertionError as e:  # raised by the detector when no frame has a face
            raise LipReadError("No face was found in this part of the video") from e
        except OverflowError as e:  # raised by cut_patch
            raise LipReadError(f"The mouth could not be cropped reliably ({e})") from e
        if mouth is None:
            raise LipReadError("No face was found in this part of the video")
        return mouth

    def transcribe(self, path, crop_path=None):
        with self.lock:
            return self._transcribe(path, crop_path)

    def _transcribe(self, path, crop_path):
        if not os.path.isfile(path):
            raise LipReadError(f"Video not found: {path}")
        t0 = time.time()
        video = load_video_25fps(path)
        mouth = self.crop_mouth(video)
        if crop_path:
            save_crop(mouth, crop_path)
        x = self.transform(torch.tensor(mouth).permute(0, 3, 1, 2)).to(self.device)
        print(f"[{len(video)} frames ({len(video) / 25:.1f}s) preprocessed in {time.time() - t0:.1f}s]",
              file=sys.stderr)

        t0 = time.time()
        with torch.no_grad():
            text = self.model(x)
        print(f"[decoded in {time.time() - t0:.1f}s]", file=sys.stderr)
        return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--save-crop", help="Write the 96x96 mouth crop video here (for debugging)")
    p.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE, help=BEAM_SIZE_HELP)
    p.add_argument("--device", choices=DEVICES, default="auto", help=DEVICE_HELP)
    a = p.parse_args()

    try:
        if not os.path.isfile(a.video):
            raise LipReadError(f"Video not found: {a.video}")
        print(LipReader(a.ckpt, a.beam_size, a.device).transcribe(a.video, a.save_crop))
    except LipReadError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
