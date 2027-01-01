"""Offline edit check against one aligned chart. No reference is used by the proposal CLI."""
import argparse
import json
from pathlib import Path

import numpy as np

import h13_export as export
import h13_io as io
import h13_surface as mesh

RADIUS = 6


def affected(changed):
    """All indexes whose closed square lookup could include a moved vertex."""
    result = changed.copy()
    for axis in (0, 1):
        source = np.swapaxes(result, 0, axis)
        expanded = source.copy()
        for offset in range(1, RADIUS + 1):
            expanded[offset:] |= source[:-offset]
            expanded[:-offset] |= source[offset:]
        result = np.swapaxes(expanded, axis, 0)
    return result


def classify(chart, ref, scope):
    valid = np.isfinite(chart).all(axis=2)
    known = np.isfinite(ref).all(axis=2)
    take = scope & valid & known
    strict = take[scope]
    scores = []
    for flip in (False, True):
        forward, clip_f = mesh.distance(chart, ref, known, take, radius=RADIUS, flip=flip)
        reverse, clip_r = mesh.distance(ref, chart, valid, take, radius=RADIUS, flip=flip)
        farthest = np.maximum(forward[scope], reverse[scope])
        strict &= np.isfinite(farthest) & ~clip_f[scope] & ~clip_r[scope]
        scores.append(farthest)
    scores = np.stack(scores)
    return (strict, strict & (scores <= 2).all(0),
            strict & (scores > 2).all(0), strict & (scores > 4).all(0))


def count(mask):
    return int(np.count_nonzero(mask))


def compare(before, after, reference):
    if before.shape != after.shape or before.shape != reference.shape:
        raise ValueError("Charts must be on the same indexed grid with equal shape")
    original, valid = export.grid(before)
    edited, current = export.grid(after)
    ref, _ = export.grid(reference)
    if not np.array_equal(valid, current):
        raise ValueError("An edit must preserve the exact set of valid knots")
    changed = valid & (original != edited).any(axis=2)
    scope = affected(changed) & valid
    old_ok, old_hit, old_miss, _ = classify(original, ref, scope)
    new_ok, new_hit, new_miss, new_far = classify(edited, ref, scope)
    gains, losses = count(old_miss & new_hit), count(old_hit & new_miss)
    return dict(original_knots=count(valid), moved=count(changed), affected=count(scope),
                reliable_in_both=count(old_ok & new_ok),
                recovered=gains, lost=losses, net=gains-losses,
                severe_subset=count(old_hit & new_far),
                was_good_now_unsupported=count(old_hit & ~new_ok),
                was_good_now_split=count(old_hit & new_ok & ~new_hit & ~new_miss),
                change_in_good_count=count(new_hit)-count(old_hit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "reference"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = compare(*(io.planes(path)[1] for path in (args.before, args.after, args.reference)))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, ArithmeticError, IndexError, KeyError) as exc:
        raise SystemExit("Stopped. " + str(exc)) from exc
