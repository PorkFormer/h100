"""One length decision per existing prompt group. No generator or loss changes."""

import numpy as np


def group_horizons(lengths, short_correct, final_correct, *, h=2048, l=8192):
    """Return one shared actor horizon per row of [group, response] inputs.

    Use the same binary verifier on original IDs at h and at natural end or l.
    T includes a real EOS if present. Exclude prompt and padding. Never pass
    shaped rewards, group-normalized advantages or missing scores as labels.
    """
    t, short, final = map(np.asarray, (lengths, short_correct, final_correct))
    if type(h) is not int or type(l) is not int or not 1 <= h <= l:
        raise ValueError("expected integer horizons 1 <= h <= l")
    if t.ndim != 2 or not t.size or t.dtype.kind not in "iu" or np.any((t < 1) | (t > l)):
        raise ValueError("invalid response lengths")
    for labels in (short, final):
        if (labels.shape != t.shape or labels.dtype.kind not in "biuf"
                or not np.isin(labels, (0, 1)).all()):
            raise ValueError("expected aligned binary verifier outputs")
    flip = short != final
    if np.any((t <= h) & flip):
        raise ValueError("identical response IDs received different scores")
    return np.maximum(h, np.where(flip, t, 0).max(axis=1))
