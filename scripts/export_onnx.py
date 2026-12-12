"""Convert the original fastai learner (v2 .pkl) to ONNX, and save reference predictions.

The .pkl was exported with fastai 2.7 on Windows and can't be loaded by fastai >= 2.8, so this
runs once in a pinned legacy environment:

    uv venv legacy && uv pip install --python legacy/bin/python "fastai<2.8" "torch<2.6" \\
        "torchvision<0.21" "fastcore<1.8" onnx
    legacy/bin/python scripts/export_onnx.py pasta_shape_recognizer_v2.pkl \\
        pasta_shape_dataloader_v2.pkl out/

Writes out/pastaiq-resnet34.onnx, out/valid_split.json (the original 727-image validation
split) and out/fastai_valid_probs.npy. Then `scripts/check_parity.py` confirms the ONNX model
with NumPy preprocessing reproduces fastai's predictions.
"""

import json
import pathlib
import sys

import numpy as np
import torch
from fastai.vision.all import load_learner


def main(model_pkl: str, dataloader_pkl: str, out_dir: str) -> None:
    pathlib.WindowsPath = pathlib.PosixPath  # the learner was pickled on Windows
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    learn = load_learner(model_pkl, cpu=True)
    dls = torch.load(dataloader_pkl, map_location="cpu", weights_only=False)
    items = [pathlib.Path("notebooks") / p for p in dls.valid_ds.items]  # relative to notebooks/
    labels = [p.parent.name for p in items]
    vocab = list(learn.dls.vocab)

    probs, _ = learn.get_preds(dl=learn.dls.test_dl(items, bs=64))
    p = probs.numpy()
    y = np.array([vocab.index(label) for label in labels])
    print("fastai validation accuracy:", round(float((p.argmax(1) == y).mean()), 4))
    np.save(out / "fastai_valid_probs.npy", p)
    (out / "valid_split.json").write_text(
        json.dumps({"items": [str(i) for i in items], "labels": labels, "vocab": vocab})
    )

    torch.onnx.export(
        learn.model.eval(),
        torch.randn(1, 3, 224, 224),
        out / "pastaiq-resnet34.onnx",
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )


if __name__ == "__main__":
    main(*sys.argv[1:4])
