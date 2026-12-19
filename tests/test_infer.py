import os
import unittest
from unittest import mock

import torch

from infer import DEFAULT_CKPT, ROOT, LipReader, LipReadError, pick_device

SAMPLE = os.path.join(ROOT, "biden_10s.mp4")


class PickDeviceTest(unittest.TestCase):
    def test_cpu(self):
        self.assertEqual(pick_device("cpu"), torch.device("cpu"))

    def test_auto_uses_cuda_when_available(self):
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(pick_device("auto"), torch.device("cuda"))

    def test_auto_uses_the_cpu_without_cuda_even_with_mps(self):
        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(pick_device("auto"), torch.device("cpu"))

    def test_refuses_a_device_that_is_not_available(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(LipReadError, "not available"):
                pick_device("cuda")

    def test_refuses_an_unknown_device(self):
        with self.assertRaisesRegex(LipReadError, "Unknown device"):
            pick_device("tpu")


class LipReaderArgumentsTest(unittest.TestCase):
    def test_missing_weights(self):
        with self.assertRaisesRegex(LipReadError, "download_weights.py"):
            LipReader(os.path.join(ROOT, "no_such_file.pth"))

    def test_refuses_a_beam_size_below_one(self):
        # Any existing file passes the first check; the beam size is checked before the file is loaded.
        with self.assertRaisesRegex(LipReadError, "beam size"):
            LipReader(__file__, beam_size=0)


@unittest.skipUnless(os.path.isfile(DEFAULT_CKPT) and os.path.isfile(SAMPLE),
                     "needs the model weights (python download_weights.py) and biden_10s.mp4")
class LipReaderModelTest(unittest.TestCase):
    """Runs the real model on a 10-second clip. Takes about 15 seconds on a CPU."""

    @classmethod
    def setUpClass(cls):
        cls.reader = LipReader(beam_size=5, device="cpu")

    def test_reads_the_same_text_each_time(self):
        first = self.reader.transcribe(SAMPLE)
        self.assertIn("NEW YORK HARBOR", first)
        self.assertEqual(self.reader.transcribe(SAMPLE), first)

    def test_missing_video(self):
        with self.assertRaisesRegex(LipReadError, "Video not found"):
            self.reader.transcribe(os.path.join(ROOT, "no_such_video.mp4"))


if __name__ == "__main__":
    unittest.main()
