"""Unsigned point-to-surface distance on two co-indexed XYZ grids (NumPy only)."""

from operator import index

import numpy as np


_BATCH_CELLS = 65_536
_EPS = 64 * np.finfo(np.float64).eps
_EDGE_TOL = 1e-10  # Fraction of a grid edge, for adjacency tests only.


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _plane(ab, ac):
    normal = np.cross(ab, ac)
    area2 = _dot(normal, normal)
    scale = np.maximum(_dot(ab, ab), _dot(ac, ac))
    return normal, area2, area2 > (_EPS * scale) ** 2


def _segment(a, b):
    """Squared distance from the origin and segment parameter (including endpoints)."""
    edge = b - a
    length2 = _dot(edge, edge)
    t = np.divide(-_dot(a, edge), length2, out=np.zeros_like(length2), where=length2 > 0)
    np.clip(t, 0, 1, out=t)
    foot = a + t[:, None] * edge
    return _dot(foot, foot), t


def _triangle(a, b, c):
    """Closest point a + u*(b-a) + v*(c-a) to the origin, one triangle per row."""
    ab, ac = b - a, c - a
    normal, area2, valid = _plane(ab, ac)
    denom = np.where(valid, area2, 1.0)
    u = _dot(np.cross(ac, a), normal) / denom
    v = _dot(np.cross(a, ab), normal) / denom
    inside = valid & (u >= 0) & (v >= 0) & (u + v <= 1)
    d2 = np.where(inside, _dot(a, normal) ** 2 / denom, np.inf)

    # Outside the face, the closest point must lie on a closed edge.
    # Degenerate faces retain their edge distance only for the uncertainty flag.
    for start, end, edge in ((a, b, "ab"), (a, c, "ac"), (b, c, "bc")):
        dist2, t = _segment(start, end)
        use = dist2 < d2
        d2[use] = dist2[use]
        u[use] = 0 if edge == "ac" else (1 - t[use] if edge == "bc" else t[use])
        v[use] = 0 if edge == "ab" else t[use]
    return d2, u, v, valid


def _candidates(a, b, c, d, owner, size):
    """Prune only cells provably farther away than a witnessed surface point."""
    # b is on the common diagonal. If its closest instance lacks a supporting
    # triangle, do the full search for that query instead of assuming an upper bound.
    vertex2 = _dot(b, b)
    upper = np.full(size, np.inf)
    np.minimum.at(upper, owner, vertex2)
    nearest = np.flatnonzero(vertex2 == upper[owner])
    p, q, r, s = (xyz[nearest] for xyz in (a, b, c, d))
    supported = _plane(q - p, r - p)[2] | _plane(r - s, q - s)[2]
    upper[owner[nearest[~supported]]] = np.inf

    # The axis-aligned box of all four vertices contains both triangles.
    lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
    hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
    gap = np.maximum(np.maximum(lo, -hi), 0)
    return _dot(gap, gap) <= upper[owner] * (1 + _EPS) + _EPS**2


def _neighbor(t):
    return (t >= 1 - _EDGE_TOL).astype(np.intp) - (t <= _EDGE_TOL)


def _measure(query, ref, cells, rows, cols, radius, flip, offsets, best, suspect):
    """Accumulate minima for a batch of queries and a tile of cell offsets."""
    dy, dx = offsets
    i = rows[:, None] + dy
    j = cols[:, None] + dx
    within = (i >= 0) & (j >= 0) & (i < ref.shape[0] - 1) & (j < ref.shape[1] - 1)
    owner, k = np.nonzero(within)
    i, j = i[owner, k], j[owner, k]
    complete = cells[i + 1, j + 1]
    owner, i, j = owner[complete], i[complete], j[complete]
    if not owner.size:
        return

    # a and d are opposite corners. b and c form the common diagonal.
    origin = query[rows[owner], cols[owner]]
    a, b = ref[i, j + 1] - origin, ref[i, j] - origin
    c, d = ref[i + 1, j + 1] - origin, ref[i + 1, j] - origin
    if flip:
        a, b, c, d = b, a, d, c
    keep = _candidates(a, b, c, d, owner, len(rows))
    owner, i, j, a, b, c, d = (arr[keep] for arr in (owner, i, j, a, b, c, d))

    for first, horizontal, vertical, sign in ((a, b, c, 1), (d, c, b, -1)):
        d2, u, v, valid = _triangle(first, horizontal, vertical)
        np.minimum.at(best, owner, np.where(valid, d2, np.inf))
        # At a side or vertex require every incident cell. Padding marks grid
        # edges and holes. The shared diagonal lies entirely within one cell.
        di, dj = sign * _neighbor(v), (sign if flip else -sign) * _neighbor(u)
        outside = ((i + di < rows[owner] - radius) | (i + di >= rows[owner] + radius)
                   | (j + dj < cols[owner] - radius) | (j + dj >= cols[owner] + radius))
        supported = (cells[i + 1 + di, j + 1] & cells[i + 1, j + 1 + dj]
                     & cells[i + 1 + di, j + 1 + dj])
        np.minimum.at(suspect, owner, np.where(outside | ~supported | ~valid, d2, np.inf))


def distance(query_xyz, reference_xyz, reference_valid, select, *, radius=6, flip=False):
    """Return (dist, clipped) on the original H x W grid.

    For each selected finite query, search reference vertices within +/- radius
    indices on each axis. Only cells with four finite, valid vertices contribute.
    The default diagonal runs top left to bottom right. flip=True reverses it.
    Distances are unsigned Euclidean lengths in XYZ units, stored as float64.

    Unselected points return (NaN, False). Nonfinite selected queries and those
    with no nondegenerate face return (NaN, True). A finite result is flagged if
    a closest point touches the search window, mesh outline or hole, or if a
    degenerate triangle is at least as close. Ties are flagged conservatively.
    The search gives no guarantee about disconnected sheets beyond the window.
    """
    query = np.asarray(query_xyz, dtype=np.float64)
    ref = np.asarray(reference_xyz, dtype=np.float64)
    valid, select = np.asarray(reference_valid), np.asarray(select)
    if query.ndim != 3 or query.shape[-1] != 3 or query.shape != ref.shape:
        raise ValueError("query_xyz and reference_xyz must share shape (H, W, 3)")
    if valid.shape != query.shape[:2] or select.shape != valid.shape:
        raise ValueError("reference_valid and select must have shape (H, W)")
    if valid.dtype != np.bool_ or select.dtype != np.bool_:
        raise TypeError("reference_valid and select must be boolean")
    if isinstance(radius, (bool, np.bool_)) or index(radius) < 1:
        raise ValueError("radius must be a positive integer")
    h, w = valid.shape
    radius = min(index(radius), max(h, w))
    dist = np.full((h, w), np.nan)
    clipped = select.copy()
    if h < 2 or w < 2 or not select.any():
        return dist, clipped

    valid = valid & np.isfinite(ref).all(axis=-1)
    complete = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    cells = np.pad(complete, 1, constant_values=False)
    rows, cols = np.nonzero(select & np.isfinite(query).all(axis=-1))
    ry, rx = min(radius, h - 1), min(radius, w - 1)
    count = 4 * ry * rx
    batch = max(1, _BATCH_CELLS // count)
    for start in range(0, len(rows), batch):
        y, x = rows[start:start + batch], cols[start:start + batch]
        best = np.full(len(y), np.inf)
        suspect = np.full_like(best, np.inf)
        for offset in range(0, count, _BATCH_CELLS):
            ids = np.arange(offset, min(offset + _BATCH_CELLS, count))
            offsets = ids // (2 * rx) - ry, ids % (2 * rx) - rx
            _measure(query, ref, cells, y, x, radius, flip, offsets, best, suspect)
        dist[y, x] = np.where(np.isfinite(best), np.sqrt(best), np.nan)
        clipped[y, x] = suspect <= best * (1 + _EPS) + _EPS**2
    return dist, clipped
