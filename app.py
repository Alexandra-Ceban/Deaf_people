"""Web interface for the lip reader. Runs only on this computer.

Usage (with the virtual environment activated):
    python app.py
"""
import argparse
import os
import sys
import tempfile
import time

# Must be set before gradio is imported: no usage statistics are sent.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr  # noqa: E402

from demo import transcribe_parts  # noqa: E402
from infer import BEAM_SIZE_HELP, DEFAULT_BEAM_SIZE, DEFAULT_CKPT, DEVICE_HELP, DEVICES, LipReader, LipReadError, run_ffmpeg  # noqa: E402

PART_SECONDS = 12
WORDS_PER_CAPTION = 8

CSS = """
#transcript textarea { font-size: 1.75rem; line-height: 1.5; font-weight: 500; }
#status { font-size: 1.15rem; }
"""


def make_captions(parts):
    """Break each part's text into short captions: [(start, end, text), ...].

    The model gives no word timings, so a part's words are spread evenly over its duration.
    """
    captions = []
    for part in parts:
        words = (part.text or "").split()
        if not words:
            continue
        seconds_per_word = (part.end - part.start) / len(words)
        for i in range(0, len(words), WORDS_PER_CAPTION):
            chunk = words[i:i + WORDS_PER_CAPTION]
            start = part.start + i * seconds_per_word
            captions.append((start, start + len(chunk) * seconds_per_word, " ".join(chunk)))
    return captions


def srt_time(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def to_srt(captions):
    return "\n".join(f"{n}\n{srt_time(start)} --> {srt_time(end)}\n{text}\n"
                     for n, (start, end, text) in enumerate(captions, 1))


def to_browser_mp4(source, target, size):
    """Convert to H.264 so that every browser can play it."""
    run_ffmpeg(["-i", source, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-vf", f"scale={size}", "-c:a", "aac", "-movflags", "+faststart", target])
    return target


def progress_text(number, total, elapsed):
    """Status after a part is done. The time left assumes the other parts take as long on average."""
    if number == total:
        return f"Part {number} of {total} done. Preparing the captioned video..."
    minutes = round(elapsed / number * (total - number) / 60)
    left = "less than a minute" if minutes < 1 else f"about {minutes} minute{'s' if minutes > 1 else ''}"
    return f"Part {number} of {total} done. Reading part {number + 1}... {left} left."


def write_file(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def build_app(reader):
    def read_lips(video):
        if not video:
            yield {status: "**Upload or record a video first.**"}
            return
        parts = []
        started = time.monotonic()
        # Gradio copies the files it shows, so the work folder can be deleted at the end.
        with tempfile.TemporaryDirectory() as tmp:
            yield {status: "Preparing the video and reading the first part...", transcript: "",
                   crop: None, captioned: None, files: None}
            try:
                for part in transcribe_parts(reader, video, PART_SECONDS, tmp, save_crops=True):
                    parts.append(part)
                    update = {transcript: "\n".join(p.line for p in parts),
                              status: progress_text(part.number, part.total, time.monotonic() - started)}
                    if part.crop_path:
                        update[crop] = to_browser_mp4(
                            part.crop_path, os.path.join(tmp, f"mouth_{part.number:03d}.mp4"), "288:288")
                    yield update

                failed = [p for p in parts if p.error is not None]
                if len(failed) == len(parts):
                    raise LipReadError(failed[0].error if failed else "The video is empty.")

                captions = make_captions(parts)
                text_file = write_file(os.path.join(tmp, "transcript.txt"), "\n".join(p.line for p in parts) + "\n")
                srt_file = write_file(os.path.join(tmp, "subtitles.srt"), to_srt(captions))
                playable = to_browser_mp4(video, os.path.join(tmp, "captioned.mp4"), "-2:'trunc(min(720,ih)/2)*2'")
            except LipReadError as e:
                yield {status: f"**The video could not be read.** {e}", transcript: ""}
                return

            done = "Done."
            if failed:
                done += f" {len(failed)} of {len(parts)} parts could not be read: {failed[0].error}"
            yield {
                status: done,
                captioned: gr.Video(value=playable, subtitles=[
                    {"text": text, "timestamp": [start, end]} for start, end, text in captions]),
                files: [text_file, srt_file],
            }

    # delete_cache: remove uploaded videos and results older than an hour, and on exit.
    with gr.Blocks(title="Lip Readers", delete_cache=(600, 3600)) as app:
        gr.Markdown("# Lip Readers\nTurns lip movements in a video into text. It does not use the sound.")
        with gr.Row():
            with gr.Column():
                # include_audio=True and mirror=False keep Gradio from needing a system-wide ffmpeg.
                source = gr.Video(label="Your video", sources=["upload", "webcam"], include_audio=True,
                                  webcam_options=gr.WebcamOptions(mirror=False))
                gr.Markdown("Best results: English speech, one person facing the camera, good light.")
                with gr.Row():
                    start = gr.Button("Read lips", variant="primary", size="lg")
                    stop = gr.Button("Stop", size="lg")
                status = gr.Markdown("Ready.", elem_id="status")
            with gr.Column():
                transcript = gr.Textbox(label="What was said", lines=8, max_lines=16, interactive=False,
                                        buttons=["copy"], elem_id="transcript")
                gr.Markdown("**This text can contain mistakes, even when it sounds right.** "
                            "Check anything important with the speaker.")
                files = gr.File(label="Download transcript and subtitles", file_count="multiple", interactive=False)
        with gr.Row():
            captioned = gr.Video(label="Video with captions (timing is approximate)", interactive=False, scale=3)
            crop = gr.Video(label="What the AI sees (latest part)", interactive=False, autoplay=True, loop=True,
                            scale=1)

        job = start.click(read_lips, source, [status, transcript, crop, captioned, files], show_progress="minimal")
        stop.click(lambda: "Stopped. Wait a few seconds before starting again, while the current part finishes.",
                   None, status, cancels=job, queue=False)
    return app


def main():
    p = argparse.ArgumentParser(description="Open the lip reader in a web browser.")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE, help=BEAM_SIZE_HELP)
    p.add_argument("--device", choices=DEVICES, default="auto", help=DEVICE_HELP)
    p.add_argument("--port", type=int, help="default: the first free port from 7860")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    a = p.parse_args()

    print("Loading the model...", flush=True)
    try:
        reader = LipReader(a.ckpt, a.beam_size, a.device)
    except LipReadError as e:
        sys.exit(f"Error: {e}")

    # System fonts, so the page also works without an internet connection.
    theme = gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["monospace"])
    build_app(reader).launch(server_name="127.0.0.1", server_port=a.port, share=False,
                             inbrowser=not a.no_browser, theme=theme, css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
