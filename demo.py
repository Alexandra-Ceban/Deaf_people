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

from infer import DEFAULT_CKPT, LipReader, LipReadError, run_ffmpeg


def split_video(path, out_dir, seconds):
    run_ffmpeg(["-i", path, "-c:v", "libx264", "-preset", "veryfast", "-an",
                "-force_key_frames", f"expr:gte(t,n_forced*{seconds})",
                "-f", "segment", "-segment_time", str(seconds), "-reset_timestamps", "1",
                os.path.join(out_dir, "part_%03d.mp4")])
    return sorted(glob.glob(os.path.join(glob.escape(out_dir), "part_*.mp4")))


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
    a = p.parse_args()

    if not os.path.isfile(a.video):
        raise LipReadError(f"Video not found: {a.video}")
    out_file = os.path.splitext(os.path.basename(a.video))[0] + "_transcript.txt"

    reader = LipReader(a.ckpt)
    lines, texts, failed = [], [], 0
    with tempfile.TemporaryDirectory() as tmp:
        print(f"Splitting '{a.video}' into {a.chunk_seconds}-second parts...", flush=True)
        parts = split_video(a.video, tmp, a.chunk_seconds)
        for i, part in enumerate(parts, 1):
            print(f"Part {i}/{len(parts)}...", flush=True)
            try:
                text = reader.transcribe(part)
                texts.append(text)
                lines.append(text)
                print(f"-> {text}", flush=True)
            except LipReadError as e:
                failed += 1
                lines.append(f"[part {i} could not be read]")
                print(f"Part {i} failed: {e}", file=sys.stderr, flush=True)
            # Save as we go, but never replace an old transcript with nothing.
            if texts:
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")

    if not texts:
        raise LipReadError("No part of the video could be read, so no transcript was saved.")
    print("\nFULL TRANSCRIPT:\n" + " ".join(lines))
    print(f"\nSaved to: {out_file}")
    if failed:
        sys.exit(f"Warning: {failed} of {len(parts)} parts could not be read.")


if __name__ == "__main__":
    try:
        main()
    except LipReadError as e:
        sys.exit(f"Error: {e}")
