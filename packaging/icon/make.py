"""Draws the icons: the three splinters of the mark on the night sky of the window, and for Icepick Dev in the color of the night on amber.

Run it after a change and commit the results: python3 packaging/icon/make.py (needs Pillow).
"""

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
SIZE, FINE = 1024, 4
# The grid of Apple: a rounded square of 824 in a picture of 1024.
EDGE, RADIUS = 100, 186
SKY = [(0.0, 0x0B1024), (0.45, 0x23246A), (1.0, 0x060C1A)]
AMBER = [(0.0, 0xFFC24A), (0.5, 0xFF9F1C), (1.0, 0xE8740C)]
# The same numbers as in crates/ui/src/icon.rs, 58 x 51.
MARK = [
    [(0, 36), (20, 7), (54, 1), (39, 14), (25, 14)],
    [(44, 14), (54, 5), (58, 19)],
    [(2, 41), (25, 17), (36, 17), (19, 51), (22, 28)],
    [(24, 48), (40, 17), (47, 17)],
]
ICE = [0xF4FBFF, 0xF4FBFF, 0x6CFCFF, 0xA282FF]
NIGHT = [0x101430, 0x101430, 0x101430, 0x3A2A7A]


def rgb(color):
    return tuple(color >> shift & 0xFF for shift in (16, 8, 0))


def shade(ground, part):
    for (low, a), (high, b) in zip(ground, ground[1:]):
        if part <= high:
            t = (part - low) / (high - low)
            return tuple(round(x + (y - x) * t) for x, y in zip(rgb(a), rgb(b)))


def icon(edge, radius, ground=SKY, colors=ICE):
    big = SIZE * FINE
    column = Image.new("RGB", (1, big))
    for y in range(big):
        column.putpixel((0, y), shade(ground, y / (big - 1)))
    picture = column.resize((big, big)).convert("RGBA")
    draw = ImageDraw.Draw(picture)
    unit = (SIZE - 2 * edge) * 0.7 / 58 * FINE
    left, top = (big - 58 * unit) / 2, (big - 51 * unit) / 2
    for color, corners in zip(colors, MARK):
        draw.polygon([(left + x * unit, top + y * unit) for x, y in corners], fill=rgb(color))
    shape = Image.new("L", (big, big))
    box = (edge * FINE, edge * FINE, big - edge * FINE - 1, big - edge * FINE - 1)
    ImageDraw.Draw(shape).rounded_rectangle(box, radius * FINE, fill=255)
    picture.putalpha(shape)
    return picture.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


icon(EDGE, RADIUS).save(HERE / "Icepick.icns")
# Only for a Mac: Icepick Dev has no other packages.
icon(EDGE, RADIUS, AMBER, NIGHT).save(HERE / "IcepickDev.icns")
# Other desktops want no empty edge.
other = icon(32, 210)
other.resize((256, 256), Image.Resampling.LANCZOS).save(HERE / "icepick.png", optimize=True)
other.save(HERE / "icepick.ico", sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
