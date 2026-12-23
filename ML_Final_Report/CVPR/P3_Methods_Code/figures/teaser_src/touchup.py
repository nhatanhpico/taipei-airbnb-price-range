"""Touch up the teaser illustration without regenerating it (pure Python, zlib only).

1. Map: remove faint lines that run INSIDE one district. A grey line pixel is replaced by the
   district colour when the nearest non-line pixels on its left, right, top and bottom all have the
   same district colour; borders between districts (two colours) and the outer outline (white on one
   side) are kept.
2. Host: draw the eyebrows, eyes and mouth in black instead of grey (grey pixels in the face box).
Usage: python touchup.py IN.png OUT.png
"""
import struct, sys, zlib

def read_png(path):
    data = open(path, 'rb').read()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos, idat, w = 8, b'', None
    while pos < len(data):
        n, typ = struct.unpack('>I4s', data[pos:pos + 8]); body = data[pos + 8:pos + 8 + n]; pos += 12 + n
        if typ == b'IHDR':
            w, h, bd, ct = struct.unpack('>IIBB', body[:10]); assert bd == 8 and ct in (2, 6)
            bpp = 3 if ct == 2 else 4
        elif typ == b'IDAT':
            idat += body
    raw = zlib.decompress(idat); stride = w * bpp
    out = bytearray(h * stride); prev = bytearray(stride); i = 0
    for y in range(h):
        f = raw[i]; line = bytearray(raw[i + 1:i + 1 + stride]); i += 1 + stride
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0; b = prev[x]; c = prev[x - bpp] if x >= bpp else 0
            if f == 1: line[x] = (line[x] + a) & 255
            elif f == 2: line[x] = (line[x] + b) & 255
            elif f == 3: line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif f == 4:
                p = a + b - c; pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out[y * stride:(y + 1) * stride] = line; prev = line
    return w, h, bpp, out

def write_png(path, w, h, bpp, px):
    stride = w * bpp
    raw = b''.join(b'\x00' + bytes(px[y * stride:(y + 1) * stride]) for y in range(h))
    def chunk(t, b): return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b) & 0xffffffff)
    ct = 2 if bpp == 3 else 6
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, ct, 0, 0, 0))
                           + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))

w, h, bpp, px = read_png(sys.argv[1])
def get(x, y):
    i = (y * w + x) * bpp; return px[i], px[i + 1], px[i + 2]
def put(x, y, c):
    i = (y * w + x) * bpp; px[i], px[i + 1], px[i + 2] = c

# district fills, sampled from empty spots of each district (original pixels)
FILLS = [get(553, 369), get(516, 738), get(1045, 689)]   # Datong, Wanhua, Zhongzheng
print('fills', FILLS)
def dist(c, d): return sum(abs(p - q) for p, q in zip(c, d))
def fill_of(c):
    k = min(range(3), key=lambda i: dist(c, FILLS[i]))
    return k if dist(c, FILLS[k]) < 14 else None
def is_white(c): return min(c) > 246
def is_block(c):
    # house colours, the orange ring and dark outlines stop the search
    return (max(c) - min(c) > 45) or max(c) < 120

X0, X1, Y0, Y1 = 264, 1494, 25, 1334
changes = []
for y in range(Y0, Y1):
    for x in range(X0, X1):
        c = get(x, y)
        if fill_of(c) is not None or is_white(c) or is_block(c):
            continue
        found = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for k in range(1, 13):
                xx, yy = x + dx * k, y + dy * k
                if not (X0 <= xx < X1 and Y0 <= yy < Y1):
                    found.append('edge'); break
                d = get(xx, yy)
                f = fill_of(d)
                if f is not None:
                    found.append(f); break
                if is_white(d) or is_block(d):
                    found.append('stop'); break
            else:
                found.append('far')
        # found = [right, left, down, up]; repaint when either axis has the same district on both sides
        hx, vy = found[0:2], found[2:4]
        done = False
        for pair in (hx, vy):
            if all(isinstance(f, int) for f in pair) and pair[0] == pair[1]:
                changes.append((x, y, FILLS[pair[0]])); done = True; break
        if not done:
            for pair in (hx, vy):
                if all(isinstance(f, int) for f in pair) and pair[0] != pair[1]:
                    changes.append((x, y, (118, 120, 128))); break   # transition between two districts: draw the border
for x, y, c in changes:
    put(x, y, c)
print('map pixels repainted:', len(changes))
# redraw a clean border wherever two different district colours now touch directly
BORDER = (118, 120, 128)
marks = set()
for y in range(Y0, Y1 - 1):
    for x in range(X0, X1 - 1):
        f = fill_of(get(x, y))
        if f is None:
            continue
        for xx, yy in ((x + 1, y), (x, y + 1)):
            g = fill_of(get(xx, yy))
            if g is not None and g != f:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        marks.add((x + dx, y + dy))
for x, y in marks:
    put(x, y, BORDER)
print('border pixels drawn:', len(marks))

# 2. face box (original pixels): grey features -> black, keeping the anti-aliasing
F0, F1, G0, G1 = 2050, 2235, 380, 560
n = 0
for y in range(G0, G1):
    for x in range(F0, F1):
        c = get(x, y)
        if max(c) - min(c) < 28 and max(c) < 200:
            put(x, y, tuple(int(v * 0.3) for v in c)); n += 1
print('face pixels darkened:', n)
# 3. furniture: paint-bucket fill from a seed inside each shape (bounded by the dark outlines and by a box),
#    then recolour the anti-aliased fringe so the edges stay smooth
K = 1.2298                       # displayed (2576 px wide) -> original pixels
BASE = (129, 147, 174)           # the blue-grey of the furniture (and of the clothes)
DARK = (50, 50, 50)
def near(c, d, tol): return sum(abs(p - q) for p, q in zip(c, d)) < tol
def mean(c): return sum(c) / 3
def bucket(seed, box, new):
    sx, sy = int(seed[0] * K), int(seed[1] * K)
    bx0, by0, bx1, by1 = (int(v * K) for v in box)
    assert near(get(sx, sy), BASE, 45), ('seed off', seed, get(sx, sy))
    seen, stack = {(sx, sy)}, [(sx, sy)]
    while stack:
        x, y = stack.pop()
        for xx, yy in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (xx, yy) in seen or not (bx0 <= xx < bx1 and by0 <= yy < by1):
                continue
            if near(get(xx, yy), BASE, 45):
                seen.add((xx, yy)); stack.append((xx, yy))
    fringe = set()
    for x, y in seen:
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                q = (x + dx, y + dy)
                if q not in seen and bx0 <= q[0] < bx1 and by0 <= q[1] < by1:
                    fringe.add(q)
    for x, y in seen:
        put(x, y, new)
    for x, y in fringe:
        c = get(x, y)
        if near(c, new, 6) or min(c) > 250 or max(c) < 60:
            continue
        m, mb = mean(c), mean(BASE)
        if m > mb:   # blend of furniture and white
            a = max(0.0, min(1.0, (255 - m) / (255 - mb)))
            put(x, y, tuple(int(a * n + (1 - a) * 255) for n in new))
        else:        # blend of furniture and the dark outline
            a = max(0.0, min(1.0, (m - mean(DARK)) / (mb - mean(DARK))))
            put(x, y, tuple(int(a * n + (1 - a) * d) for n, d in zip(new, DARK)))
    return len(seen)

WOOD = (176, 124, 78)       # table top
BLACK = (46, 46, 50)        # table pillar and base, chair legs
LIGHT = (214, 200, 176)     # chair back and seat: light, clearly darker than white
jobs = [
    ('table top',  (2100, 660), (1830, 640, 2240, 690), WOOD),
    ('pillar',     (2022, 850), (1995, 680, 2050, 1040), BLACK),
    ('base',       (2060, 1045), (1930, 1028, 2140, 1075), BLACK),
    ('chair back', (1525, 600), (1490, 500, 1572, 812), LIGHT),
    ('seat',       (1600, 825), (1515, 805, 1810, 856), LIGHT),
    ('rear leg',   (1557, 950), (1490, 852, 1600, 1075), BLACK),
    ('front leg',  (1753, 950), (1720, 852, 1800, 1075), BLACK),
]
for name, seed, box, col in jobs:
    print('bucket', name, bucket(seed, box, col))
write_png(sys.argv[2], w, h, bpp, px)
print('saved', sys.argv[2])
