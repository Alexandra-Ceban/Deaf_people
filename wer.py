"""Word error rate (WER): how far the lip reader's text is from what was really said.

    WER = (wrong words + missed words + extra words) / words in the reference

The two texts are lined up with the edit-distance algorithm (dynamic programming), which finds the
smallest number of word changes that turns one text into the other. This module does not need gradio
or the model, so it can be tested on its own.

Usage (compare two text files, for example a true transcript and one made by demo.py):
    python wer.py truth.txt Another4_transcript.txt
    python wer.py truth.txt Another4_transcript.txt --show-errors
"""
import argparse
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher

# demo.py writes this line for a part of the video that could not be read. It is not speech, so it is
# dropped, and the words of that part then count as missed.
FAILED_PART = re.compile(r"\[part \d+ could not be read\]", re.IGNORECASE)
# Two different words count as "alike" (a likely wrong word, not a missed plus an extra) from this ratio.
ALIKE = 0.5
# Stops two very long texts from using gigabytes of memory: the table has one cell per pair of words.
MAX_CELLS = 25_000_000

EQUAL, WRONG, MISSED, EXTRA = "equal", "wrong", "missed", "extra"
# Names shown to the person for each kind of mistake.
LABELS = {WRONG: "wrong word", MISSED: "missed", EXTRA: "extra"}


def normalize(text):
    """Split text into lowercase words. Capital letters and punctuation do not count as mistakes."""
    text = FAILED_PART.sub(" ", text).lower().replace("\u2019", "'")
    text = re.sub(r"[^\w'\s]", " ", text)  # also turns "well-known" into two words
    return [word for word in (w.strip("'") for w in text.split()) if word]


def alike(a, b):
    """True if two words are spelled similarly enough to be a mix-up of the same word."""
    return SequenceMatcher(None, a, b).ratio() >= ALIKE


def align(reference, transcript):
    """Line up two lists of words with the fewest possible mistakes.

    Returns [(kind, said, read), ...] in order. kind is EQUAL, WRONG, MISSED or EXTRA. said is the word
    from the reference (None for an extra word) and read is the word from the transcript (None for a
    missed word).
    """
    n, m = len(reference), len(transcript)
    if (n + 1) * (m + 1) > MAX_CELLS:
        raise ValueError(f"The texts are too long to compare ({n} and {m} words).")

    # cost[i][j] = fewest changes that turn the first i reference words into the first j words read.
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i  # every word so far was missed
    for j in range(1, m + 1):
        cost[0][j] = j  # every word so far is extra
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference[i - 1] == transcript[j - 1]
            cost[i][j] = min(cost[i - 1][j - 1] + (not same),  # same word, or a wrong one
                             cost[i - 1][j] + 1,               # a word was missed
                             cost[i][j - 1] + 1)               # an extra word appeared

    # Walk back from the last cell to the first to find which change was made at each step. Often several
    # routes have the same number of mistakes; a pair of words is only called "wrong word" on such a tie
    # when the words look alike ("find" for "fine"), so the result reads naturally.
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == transcript[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            ops.append((EQUAL, reference[i - 1], transcript[j - 1]))
            i, j = i - 1, j - 1
            continue
        can_wrong = i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + 1
        can_miss = i > 0 and cost[i][j] == cost[i - 1][j] + 1
        can_extra = j > 0 and cost[i][j] == cost[i][j - 1] + 1
        if can_wrong and (not (can_miss or can_extra) or alike(reference[i - 1], transcript[j - 1])):
            ops.append((WRONG, reference[i - 1], transcript[j - 1]))
            i, j = i - 1, j - 1
        elif can_miss:
            ops.append((MISSED, reference[i - 1], None))
            i -= 1
        else:
            ops.append((EXTRA, None, transcript[j - 1]))
            j -= 1
    ops.reverse()
    return ops


@dataclass
class WerResult:
    """The outcome of comparing two texts. ops is the list returned by align()."""
    ops: list

    def count(self, kind):
        return sum(op[0] == kind for op in self.ops)

    @property
    def correct(self):
        return self.count(EQUAL)

    @property
    def wrong(self):
        return self.count(WRONG)

    @property
    def missed(self):
        return self.count(MISSED)

    @property
    def extra(self):
        return self.count(EXTRA)

    @property
    def reference_words(self):
        """Number of words that were really said."""
        return self.correct + self.wrong + self.missed

    @property
    def errors(self):
        return self.wrong + self.missed + self.extra

    @property
    def wer(self):
        """Word error rate. 0 is perfect. It can go above 1 when there are many extra words."""
        return self.errors / self.reference_words

    @property
    def accuracy(self):
        """Share of the spoken words that were read correctly (always between 0 and 1)."""
        return self.correct / self.reference_words

    def table(self):
        """Rows of (what, number of words) in plain English, for a screen or a printout."""
        return [["Words really said", self.reference_words],
                ["Read correctly", self.correct],
                ["Wrong words", self.wrong],
                ["Missed words", self.missed],
                ["Extra words", self.extra]]


def compare(said_text, transcript_text):
    """Compare what was really said with the lip reader's text. Raises ValueError if nothing was said."""
    reference, transcript = normalize(said_text), normalize(transcript_text)
    if not reference:
        raise ValueError("The text of what was really said has no words.")
    return WerResult(align(reference, transcript))


def diff_tokens(ops):
    """Turn the result of align() into [(text, label or None), ...] for a highlighted-text display."""
    tokens = []
    for kind, said, read in ops:
        if kind == EQUAL:
            tokens.append((f"{said} ", None))
        elif kind == WRONG:
            tokens.append((f"{read} (said: {said}) ", LABELS[WRONG]))
        elif kind == MISSED:
            tokens.append((f"{said} ", LABELS[MISSED]))
        else:
            tokens.append((f"{read} ", LABELS[EXTRA]))
    return tokens


def read_text_file(path):
    # utf-8-sig also accepts files saved with a byte order mark (Notepad does this).
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read()
    except OSError as e:
        sys.exit(f"Error: cannot read {path}: {e.strerror}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Word error rate between what was said and a lip-read transcript.")
    p.add_argument("said", help="text file with what was really said")
    p.add_argument("transcript", help="text file made by the lip reader, e.g. Another4_transcript.txt")
    p.add_argument("--show-errors", action="store_true", help="also list every mistake")
    a = p.parse_args(argv)

    try:
        result = compare(read_text_file(a.said), read_text_file(a.transcript))
    except ValueError as e:
        sys.exit(f"Error: {e}")

    for name, number in result.table():
        print(f"{name:<20}{number:>6}")
    print(f"\nRead correctly: {result.accuracy:.1%}")
    print(f"Word error rate: {result.wer:.1%} (lower is better)")

    if a.show_errors:
        print("\nMistakes:")
        for kind, said, read in result.ops:
            if kind == WRONG:
                print(f"  wrong word: said '{said}', read '{read}'")
            elif kind == MISSED:
                print(f"  missed:     '{said}'")
            elif kind == EXTRA:
                print(f"  extra:      '{read}'")


if __name__ == "__main__":
    main()
