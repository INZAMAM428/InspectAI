"""InspectAI local HTTP interface."""
import os
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image
from engine import Model, demo_model, features, fit, inspect, read_image, sample

app = FastAPI(title="InspectAI", version="1.0.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
base = Path(__file__).parent
demo = demo_model()
custom = Model.load(os.environ["INSPECT_MODEL"]) if os.getenv("INSPECT_MODEL") else None
models = OrderedDict()
lock = Lock()


@app.middleware("http")
async def local_only(request, call_next):
    if request.method == "POST" and request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "Use the local dashboard."}, 403)
    return await call_next(request)


@app.get("/")
def dashboard():
    return FileResponse(base / "index.html")


@app.get("/benchmark")
def benchmark():
    return FileResponse(base / "benchmark.json")


def get_model(key):
    if key == "demo":
        return demo
    if key == "saved" and custom:
        return custom
    with lock:
        if key in models:
            return models[key]
    raise HTTPException(404, "Model expired. Train again.")


def info(key, model):
    return dict(key=key, training=model.training, calibration=model.calibration,
                threshold=model.threshold)


@app.get("/model")
def active():
    return info("saved", custom) if custom else info("demo", demo)


def decode(files, low, high):
    if not low <= len(files) <= high or sum(f.size or 0 for f in files) > 80_000_000:
        raise HTTPException(400, f"Choose {low}–{high} images, up to 80 MB total.")
    for f in files:
        try:
            yield read_image(f.file)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "Invalid image. Use PNG, JPEG, WebP or BMP, 32 px minimum, 16 MP maximum.") from exc


@app.post("/train")
def train(files: list[UploadFile] = File(...)):
    images = list(decode(files, 6, 100))
    if len({im.tobytes() for im in images}) < len(images):
        raise HTTPException(400, "Remove duplicate images before training.")
    xs = [features(im) for im in images]
    np.random.default_rng(42).shuffle(xs)
    cut = len(xs) - max(2, len(xs) // 3)
    model = fit(xs[:cut], xs[cut:])
    key = token_urlsafe(18)
    with lock:
        models[key] = model
        if len(models) > 8:
            models.popitem(last=False)
    return info(key, model)


@app.get("/examples")
def examples(factor: float = 1):
    check(factor)
    return [inspect(demo, sample(i, kind)[0], f"Washer-{i}.png", factor)
            for i, kind in [(212, "scratch"), (206, "normal"), (210, "pit"),
                            (205, "normal"), (215, "stain"), (209, "normal")]]


def check(factor):
    if not .5 <= factor <= 2:
        raise HTTPException(400, "Threshold multiplier must be 0.5–2.")


@app.post("/inspect")
def batch(files: list[UploadFile] = File(...), key: str = Form("demo"), factor: float = Form(1)):
    check(factor)
    model = get_model(key)
    return [inspect(model, im, f.filename, factor) for f, im in zip(files, decode(files, 1, 24))]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
