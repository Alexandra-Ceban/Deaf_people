"""Lip-read a long video: split it into short parts and transcribe each one.

Usage (with the virtual environment activated):
    python demo.py video.mp4
    python demo.py video.mp4 --chunk-seconds 10
"""
import argparse
import glob
import os
import sys
import tempfile
from dataclasses import dataclass

import cv2

from infer import BEAM_SIZE_HELP, DEFAULT_BEAM_SIZE, DEFAULT_CKPT, DEVICE_HELP, DEVICES, LipReader, LipReadError, run_ffmpeg


def split_video(path, out_dir, seconds):
    run_ffmpeg(["-i", path, "-c:v", "libx264", "-preset", "veryfast", "-an",
                "-force_key_frames", f"expr:gte(t,n_forced*{seconds})",
                # The delta allows for rounding. Without it ffmpeg can miss a cut and make a part twice as long.
                "-f", "segment", "-segment_time", str(seconds), "-segment_time_delta", "0.1",
                "-reset_timestamps", "1",
                os.path.join(out_dir, "part_%03d.mp4")])
    return sorted(glob.glob(os.path.join(glob.escape(out_dir), "part_*.mp4")))


@dataclass
class Part:
    """Result for one part of the video. Either text or error is set."""
    number: int
    total: int
    start: float  # seconds from the beginning of the video
    end: float
    text: str | None = None
    error: str | None = None
    crop_path: str | None = None

    @property
    def line(self):
        return self.text if self.error is None else f"[part {self.number} could not be read]"


def video_seconds(path):
    cap = cv2.VideoCapture(path)
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return frames / fps if fps else 0.0


def transcribe_parts(reader, video, seconds, work_dir, save_crops=False):
    """Split the video into parts inside work_dir and yield a Part as each one is read."""
    paths = split_video(video, work_dir, seconds)
    start = 0.0
    for number, path in enumerate(paths, 1):
        part = Part(number, len(paths), start, start + video_seconds(path))
        crop_path = os.path.join(work_dir, f"crop_{number:03d}.mp4") if save_crops else None
        try:
            part.text = reader.transcribe(path, crop_path)
            part.crop_path = crop_path
        except LipReadError as e:
            part.error = str(e)
        start = part.end
        yield part


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


def main():
    p = argparse.ArgumentParser(description="Lip-read a video of any length.")
    p.add_argument("video")
    p.add_argument("--chunk-seconds", type=positive_int, default=12)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--beam-size", type=positive_int, default=DEFAULT_BEAM_SIZE, help=BEAM_SIZE_HELP)
    p.add_argument("--device", choices=DEVICES, default="auto", help=DEVICE_HELP)
    a = p.parse_args()

    if not os.path.isfile(a.video):
        raise LipReadError(f"Video not found: {a.video}")
    out_file = os.path.splitext(os.path.basename(a.video))[0] + "_transcript.txt"

    reader = LipReader(a.ckpt, a.beam_size, a.device)
    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        print(f"Splitting '{a.video}' into {a.chunk_seconds}-second parts...", flush=True)
        for part in transcribe_parts(reader, a.video, a.chunk_seconds, tmp):
            parts.append(part)
            if part.error is None:
                print(f"Part {part.number}/{part.total} -> {part.text}", flush=True)
            else:
                print(f"Part {part.number}/{part.total} failed: {part.error}", file=sys.stderr, flush=True)
            # Save as we go, but never replace an old transcript with nothing.
            if any(p.error is None for p in parts):
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write("\n".join(p.line for p in parts) + "\n")

    failed = sum(p.error is not None for p in parts)
    if failed == len(parts):
        raise LipReadError("No part of the video could be read, so no transcript was saved.")
    print("\nFULL TRANSCRIPT:\n" + " ".join(p.line for p in parts))
    print(f"\nSaved to: {out_file}")
    if failed:
        sys.exit(f"Warning: {failed} of {len(parts)} parts could not be read.")


if __name__ == "__main__":
    try:
        main()
    except LipReadError as e:
        sys.exit(f"Error: {e}")
