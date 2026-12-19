import unittest
from types import SimpleNamespace

from captions import WORDS_PER_CAPTION, make_captions, progress_text, srt_time, to_srt


def part(start, end, text):
    return SimpleNamespace(start=start, end=end, text=text)


class MakeCaptionsTest(unittest.TestCase):
    def test_spreads_words_evenly_over_the_part(self):
        captions = make_captions([part(0.0, 4.0, "one two three four")])
        self.assertEqual(captions, [(0.0, 4.0, "one two three four")])

    def test_splits_long_text_into_short_captions(self):
        words = [f"w{i}" for i in range(WORDS_PER_CAPTION + 2)]
        captions = make_captions([part(10.0, 10.0 + len(words), " ".join(words))])
        self.assertEqual(len(captions), 2)
        self.assertEqual(captions[0], (10.0, 10.0 + WORDS_PER_CAPTION, " ".join(words[:WORDS_PER_CAPTION])))
        self.assertEqual(captions[1], (10.0 + WORDS_PER_CAPTION, 10.0 + len(words), "w8 w9"))

    def test_skips_parts_without_text(self):
        parts = [part(0.0, 5.0, None), part(5.0, 10.0, ""), part(10.0, 12.0, "hello there")]
        self.assertEqual(make_captions(parts), [(10.0, 12.0, "hello there")])


class SrtTest(unittest.TestCase):
    def test_srt_time(self):
        self.assertEqual(srt_time(0), "00:00:00,000")
        self.assertEqual(srt_time(1.5), "00:00:01,500")
        self.assertEqual(srt_time(3723.004), "01:02:03,004")

    def test_srt_time_rounds_to_milliseconds(self):
        self.assertEqual(srt_time(59.9996), "00:01:00,000")

    def test_to_srt(self):
        srt = to_srt([(0.0, 1.0, "hello"), (1.0, 2.25, "world")])
        self.assertEqual(srt, "1\n00:00:00,000 --> 00:00:01,000\nhello\n\n"
                              "2\n00:00:01,000 --> 00:00:02,250\nworld\n")

    def test_to_srt_empty(self):
        self.assertEqual(to_srt([]), "")


class ProgressTextTest(unittest.TestCase):
    def test_last_part(self):
        self.assertEqual(progress_text(3, 3, 100.0), "Part 3 of 3 done. Preparing the captioned video...")

    def test_less_than_a_minute_left(self):
        self.assertIn("less than a minute left", progress_text(1, 2, 20.0))

    def test_one_minute_left(self):
        self.assertIn("about 1 minute left", progress_text(1, 2, 60.0))

    def test_minutes_left_from_the_average_part(self):
        # 2 parts took 4 minutes, so the 3 other parts take about 6 minutes.
        self.assertEqual(progress_text(2, 5, 240.0),
                         "Part 2 of 5 done. Reading part 3... about 6 minutes left.")


if __name__ == "__main__":
    unittest.main()
