from pathlib import Path
import re


def expected_chunk_dir(video_path: str, prefix: str = "demo_chunks_") -> str:
    stem = Path(video_path).stem
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return f"{prefix}{safe_stem}"


def compute_split_windows(duration_sec: float, chunk_sec: float) -> list[tuple[float, float]]:
    if duration_sec <= 0 or chunk_sec <= 0:
        raise ValueError("duration_sec and chunk_sec must be positive")
    windows: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_sec:
        end = min(start + chunk_sec, duration_sec)
        windows.append((round(start, 3), round(end, 3)))
        start += chunk_sec
    return windows


def test_expected_chunk_dir_matches_repo_naming():
    assert expected_chunk_dir("Traffic Anchor Melts Down.mp4") == "demo_chunks_Traffic_Anchor_Melts_Down"
    assert expected_chunk_dir("obama1.mp4", prefix="chunks_") == "chunks_obama1"


def test_compute_split_windows_covers_full_duration_without_overshoot():
    windows = compute_split_windows(duration_sec=25.0, chunk_sec=10.0)
    assert windows == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]
    assert windows[-1][1] == 25.0


def test_compute_split_windows_rejects_non_positive():
    for bad_duration, bad_chunk in [(0.0, 10.0), (10.0, 0.0), (-5.0, 10.0)]:
        try:
            compute_split_windows(bad_duration, bad_chunk)
            assert False, "Expected ValueError"
        except ValueError:
            pass


def test_sample_transcript_files_exist_if_present():
    root = Path(__file__).resolve().parent.parent
    for name in ("Another4_transcript.txt", "obama1_transcript.txt", "Trump2_transcript.txt"):
        path = root / name
        if path.exists():
            assert path.stat().st_size > 0