"""Check the ONNX model + NumPy preprocessing against the original fastai predictions.

python scripts/check_parity.py valid_split.json fastai_valid_probs.npy model.onnx
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from pastaiq.predict import LABELS, PastaClassifier

split = json.loads(Path(sys.argv[1]).read_text())
ref = np.load(sys.argv[2])
clf = PastaClassifier(Path(sys.argv[3]))
assert split["vocab"] == LABELS
probs = np.concatenate(
    [
        clf.predict_proba([Image.open(p) for p in split["items"][i : i + 64]])
        for i in range(0, len(split["items"]), 64)
    ]
)
y = np.array([LABELS.index(label) for label in split["labels"]])
report = {
    "n": len(y),
    "onnx_accuracy": round(float((probs.argmax(1) == y).mean()), 4),
    "fastai_accuracy": round(float((ref.argmax(1) == y).mean()), 4),
    "top1_agreement": round(float((probs.argmax(1) == ref.argmax(1)).mean()), 4),
    "max_abs_prob_diff": round(float(np.abs(probs - ref).max()), 5),
    "onnx_top3_accuracy": round(
        float(np.mean([y[i] in np.argsort(-probs[i])[:3] for i in range(len(y))])), 4
    ),
}
print(json.dumps(report, indent=2))
