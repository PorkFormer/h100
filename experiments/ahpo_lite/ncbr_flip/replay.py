"""Read the old B64 AHPO-Lite archive. No model call or parameter update."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np

if __package__:
    from .ncbr_flip import group_horizons
else:
    from ncbr_flip import group_horizons

H, L = 2048, 8192


def batches(path):
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist()
                 if name.split("/")[-2:] == ["formal", "trajectories.jsonl"]]
        if len(names) != 1:
            raise ValueError("expected exactly one formal/trajectories.jsonl")
        previous = None
        with archive.open(names[0]) as stream:
            for line in stream:
                obj = json.loads(line)
                step = obj["step"]
                if previous is not None and step != previous + 1:
                    raise ValueError(f"nonconsecutive steps {previous}, {step}")
                previous = step
                groups = defaultdict(list)
                seen = set()
                for r in obj["rows"]:
                    if r.get("h") is None:
                        continue
                    key = r["trajectory_id"]
                    if key in seen or r["active"] != min(r["length"], r["h"]):
                        raise ValueError(f"step {step}: duplicate ID or inconsistent active length")
                    seen.add(key)
                    for field in ("acc", "2048"):
                        if r[field] not in (0, 1):
                            raise ValueError(f"step {step}: invalid binary field {field}")
                    groups[r["uid"]].append(r)
                if len(groups) != 64 or any(
                    len(g) != 8 or len({r["h"] for r in g}) != 1 for g in groups.values()
                ):
                    raise ValueError(f"step {step}: expected 64 groups of 8 with shared horizons")
                yield step, list(groups.values())
        if previous is None:
            raise ValueError("no logged steps")


def matched_length(t, target):
    """Closest common cutoff at this step's actor budget, ties to shorter."""
    lo, hi = H, L
    while lo < hi:
        mid = (lo + hi) // 2
        if np.minimum(t, mid).sum() < target:
            lo = mid + 1
        else:
            hi = mid
    return min((max(H, lo - 1), lo), key=lambda h: abs(int(np.minimum(t, h).sum()) - target))


def measure(groups, floor=None):
    def field(name):
        return np.asarray([[r[name] for r in group] for group in groups])

    t, b, y, a = map(field, ("length", "2048", "acc", "adv"))
    chosen = np.minimum(t, group_horizons(t, b, y)[:, None])
    if not np.isfinite(a).all():
        raise ValueError("invalid advantage")
    delayed = (b == 0) & (y == 1)
    revoked = (b == 1) & (y == 0)
    tail = np.maximum(0, t - H)
    short = np.minimum(t, H)
    correct_only = np.where(y == 1, t, short)
    correct_group = np.maximum(H, np.where(y == 1, t, 0).max(axis=1))
    by_correct = np.minimum(t, correct_group[:, None])
    policies = {
        "full": t, "2k": short, "4k": np.minimum(t, 4096),
        "lite_logged": field("active"),
        "matched": np.minimum(t, matched_length(t, int(chosen.sum()))),
        "row_correct": correct_only, "row_flip": np.where(b != y, t, short),
        "group_correct": by_correct, "group_flip": chosen,
    }
    if floor is not None:
        plan = floor(t, a, rho=.90, final_correct=y, prefix_correct=b, easy_count=6)
        policies["floor6_replay"] = np.minimum(t, np.asarray(plan["horizons"])[:, None])
        if policies["floor6_replay"].sum() != plan["actor_tokens"]:
            raise ValueError("invalid Floor6 allocation")
    affected = np.any(delayed | revoked, axis=1)
    for mode, lengths in policies.items():
        complete = np.all((lengths == t) | (b == y), axis=1)
        if np.any((lengths < short) | (lengths > t)):
            raise ValueError("invalid active length")
        yield mode, Counter(
            steps=1, rows=t.size, affected_groups=int(affected.sum()),
            covered_groups=int((affected & complete).sum()),
            full=int(t.sum()), actor=int(lengths.sum()),
            flips_up=int(delayed.sum()), flips_down=int(revoked.sum()),
            up_kept=int((delayed & (lengths == t)).sum()),
            down_kept=int((revoked & (lengths == t)).sum()),
            pos_tail=int(tail[a > 0].sum()), pos_kept=int((lengths - short)[a > 0].sum()),
            neg_tail=int(tail[a < 0].sum()), neg_kept=int((lengths - short)[a < 0].sum()),
            different_from_correct_only=int((lengths != correct_only).sum()),
            different_from_group_correct=int(np.any(lengths != by_correct, axis=1).sum()),
            diff_tokens_from_group_correct=int(np.abs(lengths - by_correct).sum()),
            groups_changed_vs_flip=int(np.any(lengths != chosen, axis=1).sum()),
            diff_tokens_vs_flip=int(np.abs(lengths - chosen).sum()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="AHPO-Lite B64 ZIP with formal/trajectories.jsonl")
    parser.add_argument("--floor6", action="store_true",
                        help="also use the trusted ahpo_floor.py installed on PYTHONPATH")
    args = parser.parse_args()
    allocate = None
    if args.floor6:
        from ahpo_floor import allocate
    windows = defaultdict(Counter)
    for step, groups in batches(args.archive):
        for mode, counts in measure(groups, allocate):
            windows[(step - 1) // 100, mode].update(counts)
    writer = None
    for (block, mode), c in sorted(windows.items()):
        row = dict(step_block=block + 1, mode=mode, **c)
        for k, num, den in (("actor_fraction", "actor", "full"),
                            ("group_coverage", "covered_groups", "affected_groups"),
                            ("up_coverage", "up_kept", "flips_up"),
                            ("down_coverage", "down_kept", "flips_down"),
                            ("pos_coverage", "pos_kept", "pos_tail"),
                            ("neg_coverage", "neg_kept", "neg_tail")):
            row[k] = c[num] / c[den] if c[den] else None
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
