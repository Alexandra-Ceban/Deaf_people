import argparse
import unittest

from demo import Part, positive_int


class PositiveIntTest(unittest.TestCase):
    def test_accepts_numbers_above_zero(self):
        self.assertEqual(positive_int("12"), 12)

    def test_refuses_zero_and_negative_numbers(self):
        for value in ("0", "-3"):
            with self.assertRaises(argparse.ArgumentTypeError):
                positive_int(value)

    def test_refuses_text(self):
        with self.assertRaises(ValueError):
            positive_int("twelve")


class PartTest(unittest.TestCase):
    def test_line_is_the_text(self):
        self.assertEqual(Part(1, 2, 0.0, 12.0, text="HELLO").line, "HELLO")

    def test_line_marks_a_part_that_could_not_be_read(self):
        self.assertEqual(Part(2, 2, 12.0, 20.0, error="No face").line, "[part 2 could not be read]")


if __name__ == "__main__":
    unittest.main()
