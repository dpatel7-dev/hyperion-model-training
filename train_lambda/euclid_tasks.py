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


# ── Euclid's sub-models (common/submodels.py): Mechanism Maker, Brick Maker, Case Maker ──────────────────────────
def poly_area(r, n=64):
    """The area of OpenSCAD's circle of radius r with n sides."""
    return n / 2 * r * r * math.sin(2 * math.pi / n)


def gear_pair(rng):
    m = rng.choice([1, 1.5, 2])
    n1, n2 = rng.sample([12, 16, 20, 24, 28, 32], 2)          # (multiples of 4: a tooth's tip sits on each axis)
    t, hole = rng.choice([5, 6, 8]), rng.choice([3, 4, 5])
    ro1, ro2 = m * (n1 + 2) / 2, m * (n2 + 2) / 2
    big = max(ro1, ro2)
    disc = (math.pi * (ro1 ** 2 + ro2 ** 2) - 2 * poly_area(hole / 2, 32)) * t
    task = ('Two spur gears that mesh: module %g, one with %d teeth and one with %d, %g mm thick, each with a %g mm hole for '
            'its axle. Lay them flat, %d mm apart, ready to print.' % (m, n1, n2, t, hole, 5))
    expect = {'size': [round(2 * ro1 + 5 + 2 * ro2, 2), round(2 * big, 2), t], 'tolerance': 0.3, 'pieces': 2, 'on_bed': True,
              'volume_max': round(disc * 0.95, 1)}
    ref = ('module gear(N, m, t, hole) {\n'
           '  Ro = m * (N + 2) / 2; Rr = m * (N - 2.5) / 2;\n'
           '  linear_extrude(height = t) difference() {\n'
           '    polygon([for (i = [0 : 4 * N - 1]) let(a = i * 90 / N, r = (i %% 4 < 2) ? Ro : Rr) [r * cos(a), r * sin(a)]]);\n'
           '    circle(d = hole, $fn = 32);\n'
           '  }\n'
           '}\n'
           'translate([%g, %g, 0]) gear(%d, %g, %g, %g);\n'
           'translate([%g, %g, 0]) gear(%d, %g, %g, %g);\n' % (ro1, big, n1, m, t, hole, 2 * ro1 + 5 + ro2, big, n2, m, t, hole))
    return task, expect, ref


def peg_socket(rng):
    a, d, h = rng.choice([24, 30, 36]), rng.choice([6, 8, 10]), rng.choice([10, 15, 20])
    ro = (d + 0.4 + 6) / 2
    vol = a * a * 4 + poly_area(d / 2) * h + poly_area(ro) * (h + 3) - poly_area((d + 0.4) / 2) * (h + 1)
    task = ('A peg and a socket that fit together: a %g × %g mm base, 4 mm thick, with a round peg %g mm across and %g mm tall '
            'in its middle; and as a separate piece, 5 mm to its right, a round socket with 3 mm walls, %g mm tall, whose hole is '
            '0.4 mm wider than the peg and %g mm deep.' % (a, a, d, h, h + 3, h + 1))
    expect = {'size': [round(a + 5 + 2 * ro, 2), a, h + 4], 'tolerance': 0.3, 'pieces': 2, 'on_bed': True,
              'volume_min': round(vol * 0.96, 1), 'volume_max': round(vol * 1.04, 1)}
    ref = ('$fn = 64;\ncube([%g, %g, 4]);\ntranslate([%g, %g, 3.99]) cylinder(d = %g, h = %g);\n'
           'translate([%g, %g, 0]) difference() { cylinder(d = %g, h = %g); translate([0, 0, 2]) cylinder(d = %g, h = %g); }\n' % (
               a, a, a / 2, a / 2, d, h + 0.01, a + 5 + ro, a / 2, 2 * ro, h + 3, d + 0.4, h + 2))
    return task, expect, ref


def wheels_axle(rng):
    D, t, ax, L = rng.choice([20, 24, 30, 36, 40]), rng.choice([5, 6, 8]), rng.choice([3, 4, 5]), rng.choice([30, 40, 50, 60])
    task = ('Two wheels and an axle for a small cart: wheels %g mm across and %g mm thick, each with a hole 0.4 mm wider than '
            'the %g mm axle; the axle %g mm long. Three separate pieces in a row, 5 mm apart, the axle lying flat.' % (D, t, ax, L))
    expect = {'size': [2 * D + 10 + L, D, t], 'tolerance': 0.3, 'pieces': 3, 'on_bed': True}
    ref = ('$fn = 64;\nfor (c = [%g, %g]) translate([c, %g, 0]) difference() { cylinder(d = %g, h = %g); '
           'translate([0, 0, -1]) cylinder(d = %g, h = %g); }\n'
           'translate([%g, %g, %g]) rotate([0, 90, 0]) cylinder(d = %g, h = %g, $fn = 32);\n' % (
               D / 2, 1.5 * D + 5, D / 2, D, t, ax + 0.4, t + 2, 2 * D + 10, D / 2, ax / 2, ax, L))
    return task, expect, ref


def _bricklike(n, m, height, studs):
    """A piece that fits interlocking toy bricks: n × m on the 8 mm grid, 0.2 mm smaller; 1.2 mm walls and top; studs
    4.8 × 1.7 mm; tubes 6.51 mm (4.8 inside) between the studs underneath. (OpenSCAD, the size, the volume of the
    same block solid.)"""
    W, D = n * 8 - 0.2, m * 8 - 0.2
    lines_ = ['$fn = 48;',
              'difference() { cube([%g, %g, %g]); translate([1.2, 1.2, -1]) cube([%g, %g, %g]); }' % (
                  W, D, height, W - 2.4, D - 2.4, height - 1.2 + 1)]
    if studs:
        pts = [[round(3.9 + 8 * i, 2), round(3.9 + 8 * j, 2)] for i in range(n) for j in range(m)]
        lines_.append('for (p = %s) translate([p[0], p[1], %g]) cylinder(d = 4.8, h = 1.71);' % (json.dumps(pts), height - 0.01))
    tubes = [[round(7.9 + 8 * i, 2), round(7.9 + 8 * j, 2)] for i in range(n - 1) for j in range(m - 1)]
    if tubes:
        lines_.append('for (p = %s) translate([p[0], p[1], 0]) difference() { cylinder(d = 6.51, h = %g); '
                      'translate([0, 0, -1]) cylinder(d = 4.8, h = %g); }' % (json.dumps(tubes), height - 1.2 + 0.01, height + 2))
    solid = W * D * height + (n * m * math.pi * 2.4 ** 2 * 1.7 if studs else 0)
    return '\n'.join(lines_) + '\n', [W, D, round(height + (1.7 if studs else 0), 2)], solid


def brick(rng):
    n, m = rng.choice([(2, 4), (2, 2), (2, 3), (1, 4), (1, 2), (2, 6), (1, 6)])
    ref, size, solid = _bricklike(n, m, 9.6, True)
    task = rng.choice(['A %d×%d brick that fits LEGO bricks.' % (n, m), 'Make a %d by %d brick compatible with LEGO.' % (n, m)])
    return task, {'size': size, 'tolerance': 0.1, 'pieces': 1, 'on_bed': True, 'volume_max': round(solid * 0.7, 1)}, ref


def plate(rng):
    n, m = rng.choice([(1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (2, 6), (4, 4)])
    ref, size, solid = _bricklike(n, m, 3.2, True)
    task = rng.choice(['A %d×%d plate that fits LEGO bricks.' % (n, m), 'A %d by %d plate (a third of a brick tall), LEGO-compatible.' % (n, m)])
    return task, {'size': size, 'tolerance': 0.1, 'pieces': 1, 'on_bed': True, 'volume_max': round(solid * 0.8, 1)}, ref


def tile(rng):
    n, m = rng.choice([(1, 2), (1, 4), (2, 2), (2, 4), (1, 6)])
    ref, size, solid = _bricklike(n, m, 3.2, False)
    task = rng.choice(['A %d×%d tile (a smooth plate, no studs) that fits LEGO bricks.' % (n, m),
                       'A flat %d by %d tile with no studs on top, compatible with LEGO.' % (n, m)])
    return task, {'size': size, 'tolerance': 0.1, 'pieces': 1, 'on_bed': True, 'volume_max': round(solid * 0.8, 1)}, ref


BOARDS = [('Raspberry Pi 4', 85, 56), ('Raspberry Pi Zero', 65, 30), ('Arduino Uno', 68.6, 53.4), ('Arty A7', 109.2, 86.4),
          ('ESP32 dev board', 55, 28)]


def board_case(rng):
    name, W, D = rng.choice(BOARDS)
    H, w = rng.choice([15, 20, 25]), rng.choice([2, 2.5])
    Wo, Do, Hb = round(W + 1 + 2 * w, 2), round(D + 1 + 2 * w, 2), H + w
    task = ('A case for a %s (%g × %g mm): 0.5 mm clearance each side, %g mm walls and floor, %g mm of room inside for the '
            'parts on it, and a lid as its own piece (a %g mm plate with a 3 mm lip that drops inside), printed 5 mm to the right.'
            % (name, W, D, w, H, w))
    expect = {'size': [round(2 * Wo + 5, 2), Do, Hb], 'tolerance': 0.3, 'pieces': 2, 'on_bed': True,
              'volume_max': round(0.5 * Wo * Do * Hb + Wo * Do * (w + 3), 1)}
    lip_w, lip_d = Wo - 2 * w - 0.4, Do - 2 * w - 0.4
    ref = ('difference() { cube([%g, %g, %g]); translate([%g, %g, %g]) cube([%g, %g, %g]); }\n'
           'translate([%g, 0, 0]) { cube([%g, %g, %g]); translate([%g, %g, %g]) difference() { cube([%g, %g, 3.01]); '
           'translate([1.2, 1.2, -1]) cube([%g, %g, 5]); } }\n' % (
               Wo, Do, Hb, w, w, w, Wo - 2 * w, Do - 2 * w, Hb,
               Wo + 5, Wo, Do, w, w + 0.2, w + 0.2, w - 0.01, lip_w, lip_d, lip_w - 2.4, lip_d - 2.4))
    return task, expect, ref


def round_box(rng):
    Di, Hi, w = rng.choice([20, 25, 30, 40, 50]), rng.choice([15, 20, 30]), 2
    Do, H = Di + 2 * w, Hi + w
    task = ('A round pill box: %g mm across and %g mm deep inside, 2 mm walls and floor, and a lid as its own piece (a 2 mm '
            'disc with a 3 mm lip that fits inside, 0.2 mm smaller all round), printed 5 mm to the right.' % (Di, Hi))
    expect = {'size': [2 * Do + 5, Do, H], 'tolerance': 0.3, 'pieces': 2, 'on_bed': True,
              'volume_max': round(0.6 * math.pi / 4 * Do * Do * H + math.pi / 4 * Do * Do * (w + 3), 1)}
    ref = ('$fn = 64;\ndifference() { cylinder(d = %g, h = %g); translate([0, 0, %g]) cylinder(d = %g, h = %g); }\n'
           'translate([%g, 0, 0]) { cylinder(d = %g, h = %g); translate([0, 0, %g]) difference() { cylinder(d = %g, h = 3.01); '
           'translate([0, 0, -1]) cylinder(d = %g, h = 5); } }\n' % (
               Do, H, w, Di, H, Do + 5, Do, w, w - 0.01, Di - 0.4, Di - 2.8))
    return task, expect, ref


def battery_box(rng):
    k = rng.choice([2, 3, 4])
    W, D = round(k * 15.1 + (k + 1) * 2, 2), 19.1
    Wc, Dc = round(W + 4.8, 2), round(D + 4.8, 2)
    task = ('A holder for %d AA batteries standing up in a row: holes 15.1 mm across and 40 mm deep, 2 mm walls between and '
            'around them and a 2 mm floor; and a cap that fits over the top as its own piece (2 mm walls and top, 12 mm tall, '
            '0.4 mm clearance all round), printed 5 mm to the right.' % k)
    expect = {'size': [round(W + 5 + Wc, 2), Dc, 42], 'tolerance': 0.3, 'pieces': 2, 'on_bed': True,
              'volume_max': round(0.6 * W * D * 42 + 0.5 * Wc * Dc * 12, 1)}
    ref = ('$fn = 64;\ndifference() { cube([%g, %g, 42]); for (i = [0 : %d]) translate([%g + i * 17.1, %g, 2]) cylinder(d = 15.1, h = 41); }\n'
           'translate([%g, -2.4, 0]) difference() { cube([%g, %g, 12]); translate([2, 2, -1]) cube([%g, %g, 11]); }\n' % (
               W, D, k - 1, 2 + 7.55, 2 + 7.55, W + 5, Wc, Dc, Wc - 4, Dc - 4))
    return task, expect, ref


SUB_KINDS = {'euclid-mechanism': [gear_pair, peg_socket, wheels_axle], 'euclid-brick': [brick, plate, tile],
             'euclid-case': [board_case, round_box, battery_box]}


def make_subs(count, seed=0):
    """count tasks for Euclid's three sub-models, in turn: each with its sub-model, its check and a reference model."""
    rng = random.Random(seed * 7919 + 31)
    subs = list(SUB_KINDS)
    out = []
    for i in range(count):
        sub = subs[i % len(subs)]
        kind = SUB_KINDS[sub][(i // len(subs)) % len(SUB_KINDS[sub])]
        task, expect, ref = kind(rng)
        out.append({'id': 'sub-%04d-%s' % (i, kind.__name__), 'sub': sub, 'task': task, 'expect': expect, 'ref': ref})
    return out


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
