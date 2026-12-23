import unittest

import numpy as np

if __package__:
    from .ncbr_flip import group_horizons
    from .replay import matched_length, measure
else:
    from ncbr_flip import group_horizons
    from replay import matched_length, measure


class TestHorizons(unittest.TestCase):
    def test_examples(self):
        lengths = [[900, 3017, 5700, 7500], [2048, 3200, 8192, 1],
                   [3000, 4900, 8192, 7100], [1000, 2048, 20, 10]]
        short = [[1, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 1, 0, 1]]
        final = [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 0], [0, 1, 0, 1]]
        horizons = group_horizons(lengths, short, final)
        np.testing.assert_array_equal(horizons, [5700, 2048, 8192, 2048])
        active = np.minimum(lengths, horizons[:, None])
        np.testing.assert_array_equal(active[0], [900, 3017, 5700, 5700])
        np.testing.assert_array_equal(active[-1], lengths[-1])

    def test_boundary_and_singleton(self):
        self.assertEqual(group_horizons([[2049]], [[0]], [[1]])[0], 2049)
        self.assertEqual(group_horizons([[8192]], [[1]], [[0]])[0], 8192)
        self.assertEqual(group_horizons([[5]], [[0]], [[0]], h=5, l=5)[0], 5)

    def test_bad_inputs(self):
        for t, b, y in [([[2048]], [[1]], [[0]]), ([[8193]], [[0]], [[0]]),
                        ([[0]], [[1]], [[1]]), ([[2]], [[1]], [[None]]),
                        ([[4000]], [[-1]], [[1]]), ([[5, 6]], [[1]], [[1]]),
                        ([[5]], [[np.nan]], [[0]]), ([3000], [1], [1]),
                        ([[4.1]], [[1]], [[1]]), ([[]], [[]], [[]])]:
            with self.assertRaises(ValueError):
                group_horizons(t, b, y)
        with self.assertRaises(ValueError):
            group_horizons([[1]], [[1]], [[1]], h=4096, l=2048)

    def test_minimum_against_exhaustive_search(self):
        rng = np.random.default_rng(20261224)
        t = rng.integers(1, 33, (1000, 8))
        b = rng.integers(0, 2, t.shape)
        y = np.where(t <= 8, b, rng.integers(0, 2, t.shape))
        got = group_horizons(t, b, y, h=8, l=32)
        want = [next(k for k in range(8, 33) if np.all((length <= k) | (x == z)))
                for length, x, z in zip(t, b, y)]
        np.testing.assert_array_equal(got, want)
        perm = rng.permutation(8)
        np.testing.assert_array_equal(
            group_horizons(t[:, perm], b[:, perm], y[:, perm], h=8, l=32), got)

    def test_replay_counts(self):
        group = [dict(length=t, **{"2048": b}, acc=y, adv=a, active=min(t, 2048))
                 for t, b, y, a in [(3000, 0, 1, 1.), (4500, 1, 0, -1.),
                                     (7500, 0, 0, -1.), (100, 1, 1, 1.)]]
        table = dict(measure([group]))
        row = table["group_flip"]
        self.assertEqual(row["actor"], 12100)
        self.assertEqual(row["covered_groups"], 1)
        self.assertEqual(row["neg_kept"], 2 * (4500 - 2048))
        self.assertEqual(table["row_flip"]["neg_kept"], 4500 - 2048)
        self.assertEqual(table["group_correct"]["down_kept"], 0)

    def test_matched_budget(self):
        t = np.array([[2049, 2058, 2060, 2048], [2040, 2070, 2054, 2050]])
        for target in range(int(np.minimum(t, 2048).sum()), int(t.sum()) + 1):
            want = min(range(2048, int(t.max()) + 1),
                       key=lambda k: abs(int(np.minimum(t, k).sum()) - target))
            self.assertEqual(matched_length(t, target), want)


if __name__ == "__main__":
    unittest.main()
