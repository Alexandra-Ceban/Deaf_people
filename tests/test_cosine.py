import math
import unittest

import torch

from cosine import WarmupCosineScheduler


def make(warmup_epochs=2, total_epochs=4, steps_per_epoch=5, **kwargs):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    return optimizer, WarmupCosineScheduler(optimizer, warmup_epochs, total_epochs, steps_per_epoch, **kwargs)


def learning_rates(optimizer, scheduler, steps):
    rates = []
    for _ in range(steps):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return rates


class WarmupCosineSchedulerTest(unittest.TestCase):
    def test_can_be_made_with_the_installed_pytorch(self):
        make()
        make(verbose=False)  # still accepted for old callers

    def test_warms_up_linearly(self):
        optimizer, scheduler = make()
        rates = learning_rates(optimizer, scheduler, 10)
        for step, rate in enumerate(rates[:10], 1):
            self.assertAlmostEqual(rate, step / 10)

    def test_decays_with_a_cosine_after_the_warmup(self):
        optimizer, scheduler = make()
        rates = learning_rates(optimizer, scheduler, 20)
        self.assertAlmostEqual(rates[10], 0.5 * (1 + math.cos(math.pi * 1 / 10)))
        self.assertAlmostEqual(rates[14], 0.5)
        self.assertTrue(all(a >= b for a, b in zip(rates[10:], rates[11:])))


if __name__ == "__main__":
    unittest.main()
