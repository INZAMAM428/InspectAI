"""Spatial texture modeling for fixed-camera inspection."""
import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, uniform_filter, label, find_objects

SIZE = 256
GRID = 32


def read_image(source):
    with Image.open(source, formats=["JPEG", "PNG", "WEBP", "BMP"]) as im:
        if im.width * im.height > 16_000_000 or min(im.size) < 32:
            raise ValueError("Use images at least 32 px per side and up to 16 MP.")
        return ImageOps.exif_transpose(im).convert("RGB").resize((SIZE, SIZE))


def encode(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def features(image):
    rgb = np.asarray(image, dtype=np.float32) / 255
    gray = rgb.mean(2)
    dy, dx = np.gradient(gaussian_filter(gray, .8))
    channels = []
    for width in (9, 23):
        def pool(x):
            return uniform_filter(x, width)[4::8, 4::8]
        mean = pool(gray)
        std = np.sqrt(np.maximum(pool(gray ** 2) - mean ** 2, 0))
        channels.extend([mean, std, pool(abs(dx)), pool(abs(dy)),
                         pool(rgb[..., 0] - gray), pool(rgb[..., 2] - gray)])
    return np.stack(channels, axis=-1)


@dataclass
class Model:
    center: np.ndarray
    scale: np.ndarray
    threshold: float
    training: int
    calibration: int

    def score(self, x):
        residual = (x - self.center) / self.scale
        heat = gaussian_filter(np.sqrt(np.mean(residual ** 2, axis=-1)), .65)
        return float(heat.max()), heat

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f["center"], f["scale"], float(f["threshold"]),
                       int(f["training"]), int(f["calibration"]))


def fit(train, validation):
    if len(train) < 4 or len(validation) < 2:
        raise ValueError("Need at least four training and two calibration images.")
    x = np.stack(train)
    center = np.median(x, axis=0)
    floor = np.array([.012, .006, .003, .003, .01, .01] * 2)
    scale = np.maximum(1.4826 * np.median(abs(x - center), axis=0), floor)
    model = Model(center, scale, 0., len(x), len(validation))
    scores = [model.score(f)[0] for f in validation]
    model.threshold = max(.01, float(np.quantile(scores, .95)))
    return model


def inspect(model, image, name, factor=1.):
    score, heat = model.score(features(image))
    limit = model.threshold * factor
    regions, count = label(heat > limit)
    boxes = []
    for y, x in find_objects(regions):
        boxes.append([x.start * 8, y.start * 8, x.stop * 8, y.stop * 8])
    strength = np.asarray(Image.fromarray((heat / limit).astype("f")).resize(image.size))
    alpha = np.clip((strength - .45) / 1.3, 0, .85)[..., None]
    color = np.stack([np.full_like(strength, 255), np.clip(300 - 150 * strength, 40, 220),
                      np.full_like(strength, 18)], axis=-1)
    overlay = Image.fromarray(((1 - alpha) * np.asarray(image) + alpha * color).astype("uint8"))
    return dict(name=name, score=score, threshold=limit, review=score > limit,
                regions=int(count), boxes=boxes, original=encode(image), overlay=encode(overlay))


def sample(seed, kind="normal"):
    """Procedural steel washer under directional light, with known defect mask."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((SIZE, SIZE)) - 127.5
    x = x + rng.normal(0, .6)
    y = y + rng.normal(0, .6)
    r = np.hypot(x, y)
    angle = np.arctan2(y, x) + rng.normal(0, .04)
    metal = (r < 106) & (r > 46)
    grain = rng.normal(0, 4, r.shape)
    light = 145 + 44 * np.cos(2 * angle + .7) + 17 * np.cos(5 * angle)
    light += 6 * np.sin(3.4 * r) + grain + 4 * np.cos(r * .55)
    bevel = np.exp(-((r - 102) / 2)**2) - np.exp(-((r - 49) / 2)**2)
    light += 88 * bevel * np.sin(angle - .8)
    surface = np.where(metal, light, 30 + grain * .55)
    surface += rng.normal(0, 3)
    a = rng.uniform(0, 2 * np.pi)
    u = x * np.cos(a) + y * np.sin(a) - 77
    v = y * np.cos(a) - x * np.sin(a)
    mask = np.zeros_like(metal)
    if kind == "scratch":
        mask = (abs(u) < 24) & (abs(v - .45 * u - np.sin(u * .4)) < rng.uniform(1, 2.7))
    elif kind == "pit":
        mask = np.hypot(u, v) < rng.uniform(4, 10)
    elif kind == "stain":
        mask = (u / 12)**2 + (v / 16)**2 < 1
    elif kind != "normal":
        raise ValueError("Unknown sample type")
    surface[mask] -= rng.uniform(20, 48) if kind == "stain" else rng.uniform(66, 114)
    rgb = surface[..., None] * np.array([.93, .98, 1.04])
    return Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")), mask


def demo_model():
    normal = [features(sample(i)[0]) for i in range(48)]
    return fit(normal[:32], normal[32:])
