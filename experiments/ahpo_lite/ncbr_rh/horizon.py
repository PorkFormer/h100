"""NCBR with one bit of delayed-success history per training prompt.
CPU reference. Side-effect free. No generation, no loss/reward changes.
"""
from typing import NamedTuple
import numpy as np

B, M, L, G = 2048, 4096, 8192, 8


class Evidence(NamedTuple):
    easy: np.ndarray
    delayed: np.ndarray
    protect: np.ndarray


def _bits(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in 'biuf' or not np.isin(x, (0, 1)).all():
        raise ValueError('expected aligned binary flags')
    return x.astype(bool, copy=False)


def observe(lengths, r2, r8, eos, history):
    """Use on all candidates before dynamic filtering. Return group and row flags.

    history is [groups], looked up from the previous step. Other arrays are
    [groups,8]. eos must exclude timeout, length cap, abort and appended EOS.
    """
    t = np.asarray(lengths)
    if t.ndim != 2 or not t.size or t.shape[1] != G or t.dtype.kind not in 'iu':
        raise ValueError('expected nonempty integer [groups,8]')
    if np.any((t < 1) | (t > L)):
        raise ValueError('length outside 1..8192')
    b, y, stop = (_bits(x, t.shape) for x in (r2, r8, eos))
    prev = _bits(history, (len(t),))
    if ((t <= B) & (b != y)).any():
        raise ValueError('inconsistent short labels')
    easy = (stop & (t <= B) & y).sum(axis=1) >= 6
    delayed = stop & (t > B) & ~b & y
    protect = ~easy & (prev | delayed.any(axis=1))
    return Evidence(easy, delayed, protect)


def update_memory(saved, keys, evidence):
    """Return a fresh set of protected IDs. Same-step duplicate: easy wins.
    All groups read the same old snapshot. Merge all candidates and rounds once.
    """
    if len(keys) != len(evidence.easy):
        raise ValueError('inconsistent metadata')
    add, clear = set(), set()
    for key, easy, seen in zip(keys, evidence.easy, evidence.delayed.any(axis=1)):
        if not isinstance(key, str) or not key:
            raise ValueError('stable prompt key required')
        if easy:
            clear.add(key)
        if seen:
            add.add(key)
    return (set(saved) | add) - clear


def allocate(lengths, r2, r8, eos, advantages, history):
    """Use only on retained rows. Reuse the PRE-step bits, not updated memory."""
    t = np.asarray(lengths)
    flags = observe(t, r2, r8, eos, history)
    y, stop = (_bits(x, t.shape) for x in (r8, eos))
    a = np.asarray(advantages)
    if a.shape != t.shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError('bad signed scalar advantages')
    good = flags.delayed & (a > 0)
    wrong_stop = stop & ~y & (a < 0) & (t > B) & (t <= M)
    full = flags.protect[:, None] & (good | wrong_stop)
    return np.minimum(t, np.where(full, L, B))
