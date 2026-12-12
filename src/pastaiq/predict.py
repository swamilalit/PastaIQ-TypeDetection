"""Framework-free inference: ONNX Runtime + PIL, no fastai, no pickle.

    python -m pastaiq.predict path/to/image.jpg

Preprocessing reproduces fastai's validation pipeline exactly (squash to 256x256, centre-crop
224, ImageNet normalisation); `scripts/check_parity.py` verifies predictions match the original
fastai model image by image.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

LABELS = [
    "bucatini",
    "cannelloni",
    "cavatappi",
    "conchiglie",
    "farfalle",
    "fettuccine",
    "fusilli",
    "gemelli",
    "lasagna",
    "linguine",
    "macaroni",
    "orecchiette",
    "orzo",
    "penne",
    "ravioli",
    "rigatoni",
    "rotini",
    "spaghetti",
    "tagliatelle",
    "tortellini",
]
MODEL_URL = (
    "https://github.com/swamilalit/PastaIQ-TypeDetection/releases/download/v2.0.0/"
    "pastaiq-resnet34.onnx"
)
DEFAULT_MODEL = Path(os.environ.get("PASTAIQ_MODEL", Path.home() / ".cache" / "pastaiq.onnx"))
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img: Image.Image, size: int = 224, squash: int = 256) -> np.ndarray:
    img = img.convert("RGB").resize((squash, squash), Image.BILINEAR)
    off = (squash - size) // 2
    img = img.crop((off, off, off + size, off + size))
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)  # CHW


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class PastaClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL):
        import onnxruntime as ort

        if not model_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, model_path)
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def predict_proba(self, images: list[Image.Image]) -> np.ndarray:
        batch = np.stack([preprocess(im) for im in images])
        (logits,) = self.session.run(None, {"image": batch})
        return softmax(logits)

    def predict(self, image: Image.Image, top: int = 5) -> dict[str, float]:
        p = self.predict_proba([image])[0]
        idx = np.argsort(-p)[:top]
        return {LABELS[i]: float(p[i]) for i in idx}


if __name__ == "__main__":
    clf = PastaClassifier()
    for path in sys.argv[1:]:
        print(path, clf.predict(Image.open(path), top=3))
