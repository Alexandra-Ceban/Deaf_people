"""Captions, subtitles and progress messages for the web interface.

These functions do not need gradio or the model, so they can be tested on their own.
"""

WORDS_PER_CAPTION = 8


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


def progress_text(number, total, elapsed):
    """Status after a part is done. The time left assumes the other parts take as long on average."""
    if number == total:
        return f"Part {number} of {total} done. Preparing the captioned video..."
    minutes = round(elapsed / number * (total - number) / 60)
    left = "less than a minute" if minutes < 1 else f"about {minutes} minute{'s' if minutes > 1 else ''}"
    return f"Part {number} of {total} done. Reading part {number + 1}... {left} left."
