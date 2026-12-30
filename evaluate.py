"""Evaluate against held-out synthetic images or an MVTec-style directory."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from engine import read_image, sample, features, fit, SIZE


def files(folder):
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def dataset(root):
    paths = files(root / "train" / "good")
    np.random.default_rng(42).shuffle(paths)
    normal = [features(read_image(p)) for p in paths]
    def stream():
        for directory in sorted((root / "test").iterdir()):
            for path in files(directory):
                mask = np.zeros((SIZE, SIZE), bool)
                if directory.name != "good":
                    m = root / "ground_truth" / directory.name / (path.stem + "_mask.png")
                    mask = None
                    if m.exists():
                        with Image.open(m) as im:
                            mask = np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
                yield read_image(path), directory.name != "good", mask
    return normal, stream()


def synthetic():
    normal = [features(sample(i)[0]) for i in range(48)]
    def stream():
        for i in range(100, 196):
            kind = ("normal", "normal", "normal", "scratch", "pit", "stain")[i % 6]
            image, mask = sample(i, kind)
            yield image, kind != "normal", mask
    return normal, stream()


class Autoencoder:
    """Bottleneck network reconstructing normal patch descriptors."""
    def __init__(self, train):
        patches = np.vstack([x.reshape(-1, 12) for x in train])
        rng = np.random.default_rng(42)
        rows = rng.choice(len(patches), min(len(patches), 12000), replace=False)
        self.scaler = StandardScaler()
        x = self.scaler.fit_transform(patches[rows])
        self.net = MLPRegressor(hidden_layer_sizes=(24, 4, 24), random_state=42,
                                max_iter=120, early_stopping=True, batch_size=256)
        with threadpool_limits(limits=1):
            self.net.fit(x, x)

    def score(self, features):
        x = self.scaler.transform(features.reshape(-1, 12))
        error = np.mean((self.net.predict(x) - x)**2, axis=1)
        return float(np.max(error))


def evaluate(root=None):
    normal, test = dataset(root) if root else synthetic()
    cut = len(normal) - max(2, len(normal) // 3)
    model = fit(normal[:cut], normal[cut:])
    neural = Autoencoder(normal[:cut])
    neural_scores = []
    labels, scores, baseline, masks, maps = [], [], [], [], []
    for image, defect, mask in test:
        x = features(image)
        score, heat = model.score(x)
        neural_scores.append(neural.score(x))
        labels.append(defect)
        scores.append(score)
        baseline.append(float(np.mean(abs(x - model.center))))
        if mask is not None:
            masks.append(mask.reshape(32, 8, 32, 8).any(axis=(1, 3)).ravel())
            maps.append(heat.ravel())
    if len(set(labels)) != 2:
        raise ValueError("Test data needs both normal and defective images.")
    y = np.array(labels)
    pred = np.array(scores) > model.threshold
    result = dict(dataset=root.name if root else "Synthetic washers, seed 0-47 and 100-195",
                  train=cut, calibration=model.calibration, test=len(y), defects=int(y.sum()),
                  threshold=model.threshold, image_auroc=float(roc_auc_score(y, scores)),
                  average_precision=float(average_precision_score(y, scores)),
                  autoencoder_auroc=float(roc_auc_score(y, neural_scores)),
                  mean_residual_auroc=float(roc_auc_score(y, baseline)),
                  true_positive=int(sum(pred & y)), false_positive=int(sum(pred & ~y)),
                  true_negative=int(sum(~pred & ~y)), false_negative=int(sum(~pred & y)))
    if len(masks) == len(y) and np.any(masks):
        result["patch_auroc"] = float(roc_auc_score(np.concatenate(masks), np.concatenate(maps)))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--category", type=Path)
    cli.add_argument("--save-model", type=Path)
    args = cli.parse_args()
    if args.save_model:
        normal, _ = dataset(args.category) if args.category else synthetic()
        cut = len(normal) - max(2, len(normal) // 3)
        fit(normal[:cut], normal[cut:]).save(args.save_model)
    print(json.dumps(evaluate(args.category), indent=2))
