"""Deterministic tie handling for the archived 100-task baseline pools."""
import numpy as np


def top_five(q, a, workers):
    """Bitonic compare/exchange by descending q*a, with no equal-key swaps.

    np.argpartition does not specify which tied indices make the cut. Many
    workers have fewer than five positive affinities. Use a fixed 128-slot
    sorting network, then apply the original within-shortlist ordering.
    """
    if q.shape != a.shape or q.shape != (len(workers), 100):
        raise ValueError('Expected 100 tasks per worker')
    keys = np.pad(-q*a, ((0, 0), (0, 28)), constant_values=np.inf)
    ids = np.tile(np.arange(128), (len(q), 1))

    def compare(i, j):
        mask = keys[:, i] > keys[:, j]
        for arr in (keys, ids):
            left, right = arr[:, i], arr[:, j]
            arr[:, i] = np.where(mask, right, left)
            arr[:, j] = np.where(mask, left, right)

    for width in (2, 4, 8, 16, 32, 64, 128):
        groups = np.arange(128).reshape(-1, width)
        compare(groups[:, :width//2].ravel(), groups[:, width//2:][:, ::-1].ravel())
        stride = width//4
        while stride:
            left = np.arange(128).reshape(-1, 2*stride)[:, :stride].ravel()
            compare(left, left+stride)
            stride //= 2
    selected = ids[:, :5]
    scores = q*a
    if not np.array_equal(np.take_along_axis(scores, selected, axis=1),
                          np.sort(scores, axis=1)[:, -5:][:, ::-1]):
        raise ValueError('Top-five scores do not match')
    return [(int(workers[i]), int(t)) for i, tasks in enumerate(selected)
            for t in sorted(tasks, key=lambda j: (-scores[i,j], -q[i,j], j))]
