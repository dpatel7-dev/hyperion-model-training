"""Euclid's practice tasks: everyday printable things, each with a check that can be measured (Euclid's own check:
size, one piece or several, watertight, flat on the bed). The teacher makes each one in Euclid's workspace; the
runs whose model passes its check are what Euclid-Lambda learns from.

    python3 train_lambda/euclid_tasks.py --count 600 > tasks.jsonl

The request is written the way a person would ask; the check is never shown to the student (only the teacher sees
it while practising, so it knows what "right" means). Each task also has a reference model ('ref', OpenSCAD) that
passes its own check: the tests render them, so a check that can't be met never reaches the teacher.
"""
import argparse
import json
import math
import random


def _r(rng, lo, hi, step=1):
    return round(rng.randrange(int(lo / step), int(hi / step) + 1) * step, 2)


def cube(rng):
    a = _r(rng, 8, 60)
    return rng.choice(['A %g mm cube.' % a, 'Make a cube, %g mm on each side.' % a, 'I need a solid %g mm calibration cube.' % a]), \
        {'size': [a, a, a], 'pieces': 1, 'on_bed': True}, 'cube(%g);' % a


def box(rng):
    w, d, h = _r(rng, 10, 120), _r(rng, 10, 90), _r(rng, 3, 40)
    return rng.choice(['A solid block %g × %g × %g mm (width, depth, height).' % (w, d, h),
                       'Make a rectangular block: %g mm wide, %g mm deep, %g mm tall.' % (w, d, h)]), \
        {'size': [w, d, h], 'pieces': 1, 'on_bed': True}, 'cube([%g, %g, %g]);' % (w, d, h)


def cylinder(rng):
    dd, h = _r(rng, 8, 90), _r(rng, 3, 60)
    return rng.choice(['A cylinder %g mm across and %g mm tall, flat side down.' % (dd, h),
                       'A round puck, %g mm in diameter and %g mm thick.' % (dd, h)]), \
        {'size': [dd, dd, h], 'tolerance': 0.8, 'pieces': 1, 'on_bed': True}, '$fn = 64; cylinder(d = %g, h = %g);' % (dd, h)


def washer(rng):
    D = _r(rng, 12, 60)
    hole = _r(rng, 3, D * 0.6)
    t = _r(rng, 1.5, 6, 0.5)
    return rng.choice(['A washer: %g mm across, a %g mm hole, %g mm thick.' % (D, hole, t),
                       'A flat spacer ring, outside diameter %g mm, inside %g mm, %g mm thick.' % (D, hole, t)]), \
        {'size': [D, D, t], 'tolerance': 0.8, 'pieces': 1, 'on_bed': True,
         'volume_max': round(math.pi / 4 * (D * D - hole * hole) * t * 1.08, 1)}, \
        '$fn = 64; difference() { cylinder(d = %g, h = %g); translate([0, 0, -1]) cylinder(d = %g, h = %g); }' % (D, t, hole, t + 2)


def open_box(rng):
    w, d, h = _r(rng, 30, 120), _r(rng, 30, 100), _r(rng, 15, 60)
    wall = rng.choice([1.6, 2, 2.4, 3])
    return rng.choice(['An open-top box, %g × %g mm outside and %g mm tall, with %g mm walls and floor.' % (w, d, h, wall),
                       'A small storage tray, %g mm by %g mm, %g mm deep (outside), walls %g mm thick, open on top.' % (w, d, h, wall)]), \
        {'size': [w, d, h], 'pieces': 1, 'on_bed': True, 'volume_max': round(w * d * h * 0.75, 1)}, \
        'difference() { cube([%g, %g, %g]); translate([%g, %g, %g]) cube([%g, %g, %g]); }' % (
            w, d, h, wall, wall, wall, w - 2 * wall, d - 2 * wall, h)


def plate_holes(rng):
    w, d = _r(rng, 40, 140), _r(rng, 30, 100)
    t = rng.choice([3, 4, 5, 6])
    k = rng.choice([3, 3.4, 4.5, 5.5])
    return rng.choice(['A mounting plate %g × %g mm, %g mm thick, with a %g mm hole near each corner.' % (w, d, t, k),
                       'A flat plate, %g by %g mm and %g mm thick, with four %g mm screw holes in the corners.' % (w, d, t, k)]), \
        {'size': [w, d, t], 'pieces': 1, 'on_bed': True, 'volume_max': round(w * d * t * 0.999, 1)}, \
        '$fn = 32; difference() { cube([%g, %g, %g]); for (x = [6, %g], y = [6, %g]) translate([x, y, -1]) cylinder(d = %g, h = %g); }' % (
            w, d, t, w - 6, d - 6, k, t + 2)


def cup(rng):
    D, H = _r(rng, 40, 90), _r(rng, 50, 120)
    wall = rng.choice([1.6, 2, 2.4])
    return rng.choice(['A pencil holder: a cylinder %g mm across and %g mm tall, %g mm walls, closed at the bottom.' % (D, H, wall),
                       'A round cup, %g mm wide and %g mm tall, walls %g mm, with a floor.' % (D, H, wall)]), \
        {'size': [D, D, H], 'tolerance': 0.8, 'pieces': 1, 'on_bed': True, 'volume_max': round(math.pi / 4 * D * D * H * 0.5, 1)}, \
        '$fn = 64; difference() { cylinder(d = %g, h = %g); translate([0, 0, %g]) cylinder(d = %g, h = %g); }' % (D, H, wall, D - 2 * wall, H)


def l_bracket(rng):
    a, b = _r(rng, 20, 80), _r(rng, 20, 80)
    w, t = _r(rng, 10, 40), rng.choice([3, 4, 5])
    return rng.choice(['An L-shaped bracket: one leg %g mm, the other %g mm, both %g mm wide and %g mm thick.' % (a, b, w, t),
                       'A right-angle bracket with legs of %g mm and %g mm, %g mm wide, %g mm thick.' % (a, b, w, t)]), \
        {'size': [a, b, w], 'tolerance': 0.8, 'pieces': 1, 'on_bed': True, 'volume_max': round((a + b) * w * t * 1.02, 1)}, \
        'union() { cube([%g, %g, %g]); cube([%g, %g, %g]); }' % (a, w, t, t, w, b)


def hex_nut(rng):
    F = _r(rng, 8, 30)
    t = _r(rng, 3, 15)
    hole = round(F * rng.uniform(0.4, 0.6), 1)
    return rng.choice(['A hexagonal nut shape: %g mm across the flats, %g mm thick, with a %g mm hole through the middle.' % (F, t, hole),
                       'A hex prism %g mm across flats and %g mm tall with a %g mm round hole.' % (F, t, hole)]), \
        {'size': [F, round(F / math.cos(math.pi / 6), 2), t], 'tolerance': 1.0, 'pieces': 1, 'on_bed': True}, \
        'difference() { cylinder(d = %g, h = %g, $fn = 6); translate([0, 0, -1]) cylinder(d = %g, h = %g, $fn = 48); }' % (
            F / math.cos(math.pi / 6), t, hole, t + 2)


def dome(rng):
    D = _r(rng, 20, 80)
    return rng.choice(['A solid half-sphere (a dome) %g mm across, flat side down.' % D,
                       'A hemisphere with a %g mm diameter, sitting on its flat face.' % D]), \
        {'size': [D, D, D / 2], 'tolerance': 1.0, 'pieces': 1, 'on_bed': True}, \
        '$fn = 64; intersection() { sphere(d = %g); translate([-%g, -%g, 0]) cube([%g, %g, %g]); }' % (D, D, D, 2 * D, 2 * D, D)


def stacked(rng):
    w, d, h1 = _r(rng, 30, 80), _r(rng, 30, 80), _r(rng, 5, 20)
    w2, d2, h2 = round(w * rng.uniform(0.3, 0.7), 1), round(d * rng.uniform(0.3, 0.7), 1), _r(rng, 5, 30)
    return ('A stepped block: a base %g × %g × %g mm, with a %g × %g × %g mm block centred on top of it.' % (w, d, h1, w2, d2, h2),
            {'size': [w, d, h1 + h2], 'pieces': 1, 'on_bed': True},
            'cube([%g, %g, %g]); translate([%g, %g, %g]) cube([%g, %g, %g]);' % (w, d, h1, (w - w2) / 2, (d - d2) / 2, h1 - 0.01, w2, d2, h2 + 0.01))


def two_cubes(rng):
    a, gap = _r(rng, 8, 25), _r(rng, 3, 15)
    return ('Two %g mm cubes side by side with a %g mm gap between them (two separate pieces).' % (a, gap),
            {'size': [2 * a + gap, a, a], 'pieces': 2, 'on_bed': True},
            'cube(%g); translate([%g, 0, 0]) cube(%g);' % (a, a + gap, a))


def ring(rng):
    D = _r(rng, 30, 90)
    t = _r(rng, 3, 10)
    w = _r(rng, 3, min(10, D / 4))
    return ('A flat ring %g mm across, %g mm tall, with a %g mm wide band.' % (D, t, w),
            {'size': [D, D, t], 'tolerance': 0.8, 'pieces': 1, 'on_bed': True,
             'volume_max': round(math.pi / 4 * (D * D - (D - 2 * w) ** 2) * t * 1.08, 1)},
            '$fn = 96; difference() { cylinder(d = %g, h = %g); translate([0, 0, -1]) cylinder(d = %g, h = %g); }' % (D, t, D - 2 * w, t + 2))


def divided_tray(rng):
    w, d, h = _r(rng, 60, 160), _r(rng, 40, 100), _r(rng, 15, 40)
    n = rng.choice([2, 3, 4])
    return ('A tray %g × %g mm and %g mm tall (outside) split into %d equal compartments, 2 mm walls and floor.' % (w, d, h, n),
            {'size': [w, d, h], 'pieces': 1, 'on_bed': True, 'volume_max': round(w * d * h * 0.7, 1)},
            'difference() { cube([%g, %g, %g]); for (i = [0 : %d]) translate([2 + i * (%g - 2) / %d, 2, 2]) cube([(%g - 2) / %d - 2, %g, %g]); }' % (
                w, d, h, n - 1, w, n, w, n, d - 4, h))


def peg_board(rng):
    n, m = rng.choice([2, 3, 4]), rng.choice([2, 3, 4])
    pitch, peg = rng.choice([10, 12, 15]), rng.choice([4, 5, 6])
    base_t, peg_h = 3, rng.choice([6, 8, 10])
    w, d = n * pitch, m * pitch
    return ('A %g × %g mm base, 3 mm thick, with a %d by %d grid of round pegs, %g mm across and %g mm tall, %g mm apart.'
            % (w, d, n, m, peg, peg_h, pitch), {'size': [w, d, base_t + peg_h], 'tolerance': 0.8, 'pieces': 1, 'on_bed': True},
            '$fn = 32; cube([%g, %g, %g]); for (i = [0 : %d], j = [0 : %d]) translate([%g + i * %g, %g + j * %g, %g]) cylinder(d = %g, h = %g);' % (
                w, d, base_t, n - 1, m - 1, pitch / 2, pitch, pitch / 2, pitch, base_t - 0.01, peg, peg_h + 0.01))


KINDS = [cube, box, cylinder, washer, open_box, plate_holes, cup, l_bracket, hex_nut, dome, stacked, two_cubes, ring,
         divided_tray, peg_board]


def make(count, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        kind = KINDS[i % len(KINDS)]
        task, expect, ref = kind(rng)
        out.append({'id': 'lambda-%04d-%s' % (i, kind.__name__), 'task': task, 'expect': expect, 'ref': ref})
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--count', type=int, default=600)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    for t in make(a.count, a.seed):
        print(json.dumps(t))
