"""Original procedural pixel art; run with Pillow to regenerate."""

import random
from pathlib import Path

from PIL import Image, ImageDraw

ASSET_DIR = Path(__file__).resolve().parents[1] / "frontend/public/assets"
CAR_COLORS = {
    "cyan": ("#39c7e3", "#137c9c"),
    "red": ("#f46b62", "#a1333d"),
    "lime": ("#9cdd64", "#4d8a3f"),
    "gold": ("#ffcf63", "#bd8235"),
    "purple": ("#ba96fb", "#7956b5"),
    "pink": ("#f58cbe", "#a94f85"),
    "white": ("#e5e9ee", "#83939f"),
    "orange": ("#ff9e59", "#b65b35"),
}
TILE_COLORS = [
    ("grass", "#28543e", ["#2d5d43", "#376a4a", "#214c38"]),
    ("asphalt", "#404951", ["#46515a", "#363f47", "#515a61"]),
    ("wet", "#37474f", ["#43555e", "#324047", "#53616a"]),
    ("ice", "#a5c8d0", ["#b5d7df", "#94b7c4", "#d0e6e8"]),
]
TREE_COLORS = [
    ("#367b4b", "#56a35d"),
    ("#478b50", "#66ac61"),
    ("#306f58", "#4d9670"),
]


def draw_car(light, dark):
    image = Image.new("RGBA", (30, 18))
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 3, 27, 14), fill="#11171c")
    draw.rectangle((5, 1, 10, 4), fill="#20272c")
    draw.rectangle((21, 1, 25, 4), fill="#20272c")
    draw.rectangle((5, 13, 10, 16), fill="#20272c")
    draw.rectangle((21, 13, 25, 16), fill="#20272c")
    draw.polygon(
        [(2, 5), (5, 3), (24, 3), (28, 6), (28, 11), (24, 14), (5, 14), (2, 12)],
        fill=dark,
    )
    draw.rectangle((4, 5, 26, 12), fill=light)
    draw.rectangle((5, 5, 8, 12), fill=dark)
    draw.rectangle((10, 4, 19, 13), fill="#283a47")
    draw.rectangle((11, 5, 17, 12), fill="#4d6b78")
    draw.rectangle((12, 6, 16, 11), fill=light)
    draw.line((18, 5, 18, 12), fill="#9cc2c6")
    draw.rectangle((20, 6, 25, 11), fill=light)
    draw.line((21, 8, 26, 8), fill="#f9e5b5")
    draw.line((21, 9, 26, 9), fill="#f9e5b5")
    draw.point((27, 5), fill="#fff5c8")
    draw.point((27, 12), fill="#fff5c8")
    draw.point((3, 5), fill="#f74143")
    draw.point((3, 12), fill="#f74143")
    draw.rectangle((2, 4, 3, 13), fill="#263238")
    return image


def draw_tile(name, base, details):
    rng = random.Random(name)
    image = Image.new("RGB", (32, 32), base)
    draw = ImageDraw.Draw(image)
    for _ in range(65):
        x, y = rng.randrange(32), rng.randrange(32)
        draw.rectangle(
            (x, y, min(31, x + rng.randrange(2)), y), fill=rng.choice(details)
        )
    return image


def draw_tree(shadow, leaves):
    image = Image.new("RGBA", (22, 25))
    draw = ImageDraw.Draw(image)
    draw.rectangle((9, 16, 12, 23), fill="#78533a")
    draw.ellipse((1, 12, 21, 24), fill="#183e30")
    draw.polygon(
        [
            (11, 0),
            (2, 8),
            (4, 9),
            (0, 16),
            (3, 19),
            (18, 19),
            (21, 16),
            (17, 9),
            (19, 8),
        ],
        fill=shadow,
    )
    draw.polygon(
        [(11, 2), (4, 11), (11, 10), (7, 16), (16, 15), (13, 8)],
        fill=leaves,
    )
    draw.line((11, 3, 11, 10), fill="#75b86a")
    return image


ASSET_DIR.mkdir(parents=True, exist_ok=True)
for name, (light, dark) in CAR_COLORS.items():
    draw_car(light, dark).save(ASSET_DIR / f"car-{name}.png")
for name, base, details in TILE_COLORS:
    draw_tile(name, base, details).save(ASSET_DIR / f"{name}.png")
for kind, (shadow, leaves) in enumerate(TREE_COLORS):
    draw_tree(shadow, leaves).save(ASSET_DIR / f"tree-{kind}.png")
