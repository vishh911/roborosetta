import unittest

import numpy as np

from roborosetta.checks import validate
from roborosetta.faults import EXPECTED, FAULTS
from roborosetta.simlog import rollout
from roborosetta.sources import SOURCES, harmonise, resample, subsample, to_source


def episode(source, seed, fault=None):
    rng = np.random.default_rng(seed)
    truth = rollout(SOURCES[source]["robot"], seed, seconds=3.0)
    frames = subsample(truth, SOURCES[source]["fps"], rng)
    data, meta = to_source(source, frames)
    if fault:
        data, meta = FAULTS[fault](data, meta, rng)
    return harmonise(data, meta), frames


class TestRoundTrip(unittest.TestCase):
    def test_harmonise_recovers_truth(self):
        for source in SOURCES:
            ep, frames = episode(source, 1)
            np.testing.assert_allclose(ep["q"], frames["q"], atol=1e-9)
            np.testing.assert_allclose(ep["ee_pos"], frames["ee_pos"], atol=1e-3)
            np.testing.assert_allclose(np.abs(np.sum(ep["ee_quat"] * frames["ee_quat"], 1)), 1, atol=1e-9)

    def test_clean_episode_passes(self):
        for source in SOURCES:
            self.assertTrue(validate(episode(source, 2)[0])["passed"])


class TestFaults(unittest.TestCase):
    def test_every_fault_caught_by_expected_check(self):
        for source in SOURCES:
            for fault, expected in EXPECTED.items():
                rep = validate(episode(source, 3, fault)[0])
                self.assertFalse(rep["passed"], (source, fault))
                self.assertTrue(set(rep["failed"]) & expected, (source, fault, rep["failed"]))


class TestResample(unittest.TestCase):
    def test_slerp_keeps_unit_quaternions(self):
        ep, _ = episode("lab_b", 4)
        r = resample(ep, 20.0)
        np.testing.assert_allclose(np.linalg.norm(r["ee_quat"], axis=1), 1, atol=1e-9)
        self.assertAlmostEqual(np.median(np.diff(r["t"])), 0.05, places=6)


if __name__ == "__main__":
    unittest.main()
