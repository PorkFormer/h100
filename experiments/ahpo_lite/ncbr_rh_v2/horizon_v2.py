"""NCBR-RH v2. Pure CPU planner, no state, generation, reward or loss changes.
Inputs have shape [retained_groups, 8] before any actor cropping or packing.
"""
import numpy as np

B, M, L = 2048, 4096, 8192


def allocate(lengths, r2, r8, eos, advantages, *, easy_count=6):
    """Return effective actor lengths, not padded lengths.

    Use true EOS only. Raw verifier labels and the native signed scalar
    advantages serve distinct purposes. A group need not have a late success.
    """
    t, b, y, stop, a = map(np.asarray, (lengths, r2, r8, eos, advantages))
    if t.ndim != 2 or not t.size or t.shape[1] != 8 or t.dtype.kind not in 'iu':
        raise ValueError('expected nonempty integer [groups,8] lengths')
    if (t < 1).any() or (t > L).any():
        raise ValueError('invalid length')
    if type(easy_count) is not int or not 1 <= easy_count <= 8:
        raise ValueError('invalid threshold')
    for v in (b, y, stop):
        if v.shape != t.shape or v.dtype.kind not in 'ibuf' or not np.isin(v,[0,1]).all():
            raise ValueError('expected aligned binary inputs')
    if a.shape != t.shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError('invalid advantages')
    if ((t <= B) & (b != y)).any():
        raise ValueError('short answer labels must agree')
    b, y, stop = (v.astype(bool) for v in (b, y, stop))
    short_wins = (stop & (t <= B) & y).sum(axis=1, keepdims=True)
    mixed = y.any(axis=1, keepdims=True) & (~y).any(axis=1, keepdims=True)
    eligible = (short_wins < easy_count) & mixed
    late_win = stop & (t > B) & ~b & y & (a > 0)
    wrong_end = stop & (t > B) & (t <= M) & ~y & (a < 0)
    return np.where(eligible & (late_win | wrong_end), t, np.minimum(t, B))
