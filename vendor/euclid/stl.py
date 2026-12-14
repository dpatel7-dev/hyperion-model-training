"""Reading an STL file (what OpenSCAD exports) and measuring it: how big it is, how much plastic it takes, and
whether it would print: one closed, watertight body, or holes and loose pieces.

Only numpy. Works on both kinds of STL: text ("solid ... facet normal ...") and binary (an 80-byte header, a
count, then 50 bytes a triangle).
"""
import struct

import numpy as np


def parse(data):
    """The triangles in an STL file's bytes, as an (N, 3, 3) array of millimetres."""
    if not data:
        return np.zeros((0, 3, 3))
    head = data[:512].lstrip().lower()
    if head.startswith(b'solid') and b'facet' in data[:4096].lower():
        nums = []
        for line in data.decode('ascii', 'replace').splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0].lower() == 'vertex':
                nums.append([float(x) for x in parts[1:]])
        v = np.array(nums, dtype=np.float64)
        return v[: len(v) // 3 * 3].reshape(-1, 3, 3)
    if len(data) < 84:
        raise ValueError('that isn\'t an STL file (it\'s too short)')
    (n,) = struct.unpack('<I', data[80:84])
    if len(data) < 84 + 50 * n:
        raise ValueError('that STL file is cut short: it says %d triangles but has room for %d' % (n, (len(data) - 84) // 50))
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')]))
    return rec['v'].astype(np.float64)


def _vertex_ids(tris, decimals=5):
    """The same corner, shared by several triangles, gets the same number (corners are rounded to 0.00001 mm)."""
    flat = np.round(tris.reshape(-1, 3), decimals)
    _, ids = np.unique(flat, axis=0, return_inverse=True)
    return ids.reshape(-1, 3)


def _bodies(ids):
    """How many separate pieces: triangles that share a corner belong to the same piece."""
    n = int(ids.max()) + 1 if ids.size else 0
    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in ids:
        ra, rb, rc = root(a), root(b), root(c)
        parent[rb] = ra
        parent[root(rc)] = ra
    return len({root(v) for v in set(ids.ravel().tolist())})


def measure(tris):
    """Everything worth knowing about a printed part, in millimetres:
    size (x, y, z), lowest and highest corner, volume (mm³), surface area (mm²), triangles, pieces (separate
    bodies), and watertight: every edge shared by exactly two triangles (no holes, nothing pinched)."""
    tris = np.asarray(tris, dtype=np.float64)
    if len(tris) == 0:
        return {'triangles': 0, 'size': [0, 0, 0], 'min': [0, 0, 0], 'max': [0, 0, 0], 'volume': 0.0, 'area': 0.0,
                'pieces': 0, 'watertight': False, 'open_edges': 0, 'pinched_edges': 0, 'empty': True}
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1).sum()
    volume = abs(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)
    ids = _vertex_ids(tris)
    edges = np.sort(np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    open_edges, pinched = int((counts == 1).sum()), int((counts > 2).sum())
    r = lambda v: [round(float(x), 3) for x in v]      # noqa: E731
    return {'triangles': int(len(tris)), 'size': r(hi - lo), 'min': r(lo), 'max': r(hi), 'volume': round(float(volume), 2),
            'area': round(float(area), 2), 'pieces': _bodies(ids), 'watertight': open_edges == 0 and pinched == 0,
            'open_edges': open_edges, 'pinched_edges': pinched, 'empty': False}


def measure_file(path):
    with open(path, 'rb') as f:
        return measure(parse(f.read()))


def describe(m):
    """A measurement in a sentence, for the model to read."""
    if m.get('empty'):
        return 'The model is empty: nothing was made (check that the top-level object isn\'t hidden or zero-sized).'
    x, y, z = m['size']
    words = ['%g × %g × %g mm (x × y × z)' % (x, y, z), 'volume %g mm³ (%.1f cm³)' % (m['volume'], m['volume'] / 1000),
             '%d triangles' % m['triangles'], '%d separate piece%s' % (m['pieces'], '' if m['pieces'] == 1 else 's')]
    words.append('watertight' if m['watertight'] else 'NOT watertight (%d open edges, %d pinched)' % (m['open_edges'], m['pinched_edges']))
    if abs(m['min'][2]) > 0.01:
        words.append('its lowest point is at z = %g, not on the bed (z = 0)' % m['min'][2])
    return '; '.join(words) + '.'


def cube(size=(20, 20, 20), at=(0, 0, 0)):
    """A box's 12 triangles (for tests and examples)."""
    x, y, z = size
    o = np.array(at, dtype=np.float64)
    p = [o + np.array(v, dtype=np.float64) for v in
         [(0, 0, 0), (x, 0, 0), (x, y, 0), (0, y, 0), (0, 0, z), (x, 0, z), (x, y, z), (0, y, z)]]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return np.array([[p[i], p[j], p[k]] for i, j, k in faces])


def to_binary(tris):
    """Triangles -> binary STL bytes."""
    tris = np.asarray(tris, dtype=np.float32)
    out = bytearray(b'Euclid'.ljust(80, b' ') + struct.pack('<I', len(tris)))
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n = n / (np.linalg.norm(n) or 1)
        out += struct.pack('<12fH', *n, *t.ravel(), 0)
    return bytes(out)
