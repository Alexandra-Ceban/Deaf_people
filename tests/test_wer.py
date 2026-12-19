import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

import wer
from wer import EQUAL, EXTRA, MISSED, WRONG, align, compare, diff_tokens, normalize


def kinds(ops):
    return [op[0] for op in ops]


class NormalizeTest(unittest.TestCase):
    def test_lowercase_and_no_punctuation(self):
        self.assertEqual(normalize("Hello, WORLD! It's fine."), ["hello", "world", "it's", "fine"])

    def test_curly_apostrophe_counts_as_a_normal_one(self):
        self.assertEqual(normalize("LET\u2019S GO"), ["let's", "go"])

    def test_hyphen_splits_a_word(self):
        self.assertEqual(normalize("a well-known fact"), ["a", "well", "known", "fact"])

    def test_quotes_around_a_word_are_dropped(self):
        self.assertEqual(normalize("he said 'yes'"), ["he", "said", "yes"])

    def test_failed_part_marker_is_not_speech(self):
        self.assertEqual(normalize("ONE TWO\n[part 2 could not be read]\nTHREE"), ["one", "two", "three"])

    def test_empty_text(self):
        self.assertEqual(normalize("  \n ... "), [])


class AlignTest(unittest.TestCase):
    def test_identical_texts(self):
        self.assertEqual(kinds(align(["a", "b"], ["a", "b"])), [EQUAL, EQUAL])

    def test_wrong_word(self):
        self.assertEqual(align(["the", "cat"], ["the", "hat"]), [(EQUAL, "the", "the"), (WRONG, "cat", "hat")])

    def test_missed_word(self):
        self.assertEqual(align(["a", "b", "c"], ["a", "c"]),
                         [(EQUAL, "a", "a"), (MISSED, "b", None), (EQUAL, "c", "c")])

    def test_extra_word(self):
        self.assertEqual(align(["a", "c"], ["a", "b", "c"]),
                         [(EQUAL, "a", "a"), (EXTRA, None, "b"), (EQUAL, "c", "c")])

    def test_nothing_read(self):
        self.assertEqual(kinds(align(["a", "b"], [])), [MISSED, MISSED])

    def test_nothing_said(self):
        self.assertEqual(kinds(align([], ["a", "b"])), [EXTRA, EXTRA])

    def test_uses_the_fewest_mistakes(self):
        # Matching "b" and "c" and missing "a" costs 1; a naive left-to-right match would cost 3.
        ops = align(["a", "b", "c"], ["b", "c"])
        self.assertEqual(sum(kind != EQUAL for kind in kinds(ops)), 1)

    def test_every_word_is_used_exactly_once(self):
        said = "the quick brown fox jumps over the lazy dog".split()
        read = "a quick brown box jumped over lazy dogs today".split()
        ops = align(said, read)
        self.assertEqual([op[1] for op in ops if op[1] is not None], said)
        self.assertEqual([op[2] for op in ops if op[2] is not None], read)

    def test_pairs_the_wrong_word_with_the_one_that_looks_like_it(self):
        # "find" and "fine" are one wrong word; "at" and "all" are extra. Pairing "all" with "fine" would
        # give the same number of mistakes but a confusing result.
        ops = align("looks fine".split(), "looks find at all".split())
        self.assertEqual(ops, [(EQUAL, "looks", "looks"), (WRONG, "fine", "find"),
                               (EXTRA, None, "at"), (EXTRA, None, "all")])

    def test_unlike_words_are_a_missed_and_an_extra_word_when_it_costs_the_same(self):
        ops = align(["a", "cat", "sat"], ["a", "sat", "down"])
        self.assertEqual(sum(kind != EQUAL for kind in kinds(ops)), 2)
        self.assertEqual(kinds(ops), [EQUAL, MISSED, EQUAL, EXTRA])

    def test_refuses_texts_that_are_too_long(self):
        with mock.patch.object(wer, "MAX_CELLS", 10):
            with self.assertRaisesRegex(ValueError, "too long"):
                align(["a"] * 5, ["a"] * 5)


class CompareTest(unittest.TestCase):
    SAID = "the weather is nice today and the traffic looks fine"
    READ = "THE WEATHER IS NICE TODAY THE TRAFFIC LOOKS FIND AT ALL"

    def test_counts(self):
        result = compare(self.SAID, self.READ)
        self.assertEqual((result.reference_words, result.correct), (10, 8))
        self.assertEqual((result.wrong, result.missed, result.extra), (1, 1, 2))

    def test_rates(self):
        result = compare(self.SAID, self.READ)
        self.assertAlmostEqual(result.wer, 0.4)
        self.assertAlmostEqual(result.accuracy, 0.8)

    def test_perfect_reading(self):
        result = compare("Hello there.", "HELLO THERE")
        self.assertEqual(result.wer, 0.0)
        self.assertEqual(result.accuracy, 1.0)

    def test_wer_can_be_above_one(self):
        self.assertAlmostEqual(compare("hi", "oh hi there you").wer, 3.0)

    def test_nothing_read_is_100_percent(self):
        self.assertEqual(compare("one two three", "").wer, 1.0)

    def test_failed_part_counts_as_missed_words(self):
        result = compare("one two three four", "one two\n[part 2 could not be read]")
        self.assertEqual((result.correct, result.missed), (2, 2))

    def test_refuses_an_empty_reference(self):
        with self.assertRaisesRegex(ValueError, "no words"):
            compare("  ...  ", "hello")

    def test_table_adds_up(self):
        rows = dict(compare(self.SAID, self.READ).table())
        self.assertEqual(rows["Words really said"], rows["Read correctly"] + rows["Wrong words"] + rows["Missed words"])


class DiffTokensTest(unittest.TestCase):
    def test_marks_each_kind_of_mistake(self):
        tokens = diff_tokens(compare("the cat sat down", "the hat sat down now please").ops)
        self.assertEqual(tokens[0], ("the ", None))
        self.assertEqual(tokens[1], ("hat (said: cat) ", "wrong word"))
        self.assertEqual(tokens[-2:], [("now ", "extra"), ("please ", "extra")])

    def test_missed_word_shows_what_was_said(self):
        tokens = diff_tokens(compare("one two three", "one three").ops)
        self.assertIn(("two ", "missed"), tokens)


class CommandLineTest(unittest.TestCase):
    def run_main(self, said, read, *options):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, text in (("said.txt", said), ("read.txt", read)):
                paths.append(os.path.join(tmp, name))
                with open(paths[-1], "w", encoding="utf-8") as f:
                    f.write(text)
            out = StringIO()
            with redirect_stdout(out):
                wer.main([*paths, *options])
        return out.getvalue()

    def test_prints_the_summary(self):
        out = self.run_main("the cat sat", "THE HAT SAT")
        self.assertIn("Word error rate: 33.3%", out)
        self.assertIn("Read correctly: 66.7%", out)

    def test_show_errors_lists_the_mistakes(self):
        out = self.run_main("the cat sat", "THE HAT SAT", "--show-errors")
        self.assertIn("wrong word: said 'cat', read 'hat'", out)

    def test_missing_file(self):
        with self.assertRaises(SystemExit) as cm:
            wer.main(["no_such_said.txt", "no_such_read.txt"])
        self.assertIn("cannot read", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
