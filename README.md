# PastaIQ-TypeDetection

**Identify 20 types of pasta from a photo.** ResNet34 fine-tuned with fastai on 7.3k web images, cleaned with model-assisted relabelling, then converted to ONNX and verified to give the same predictions as the original model, image for image. It's served as a Gradio app on CPU (33 ms per image).

[![CI](https://github.com/swamilalit/PastaIQ-TypeDetection/actions/workflows/ci.yml/badge.svg)](https://github.com/swamilalit/PastaIQ-TypeDetection/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-005CED)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Results

Measured on the original held-out validation split (727 images, 10%), with the released ONNX model ([`reports/`](reports/)):

| Metric | Value |
|---|---|
| Top-1 accuracy | **85.6%** |
| Top-3 accuracy | **97.3%** |
| Agreement with the original fastai model | 727 / 727 top-1 predictions identical (max probability difference 0.00002) |
| CPU latency (ONNX Runtime, Apple M1) | 33 ms per image |

Where it goes wrong is informative. The errors concentrate on shapes that are nearly identical:

| True type | Predicted as | Count | Why |
|---|---|---|---|
| rotini | fusilli | 14 | Often the same product, sold under either name |
| spaghetti | linguine | 10 | Round vs slightly flat strand; hard to see in a photo |
| fettuccine | tagliatelle | 9 | Ribbon width differs by a few millimetres |
| spaghetti | bucatini | 5 | Bucatini's hollow centre is rarely visible |

Farfalle (100%), gemelli, orzo and ravioli (97% each) are almost never confused. Full per-class numbers: [`reports/per_class.json`](reports/per_class.json).

<div align="center">
<img alt="Confusion matrix" src="notebooks/confusion_matrix.png" width="520">
<p>Confusion matrix of the final ResNet34 model</p>
</div>

## From idea to a running app

```mermaid
flowchart LR
    A[Search & download<br/>20 types × ~370 images] --> B[Verify + augment<br/>RandomResizedCrop 224, flips, lighting]
    B --> C[Fine-tune ResNet34<br/>5 epochs: ~75%]
    C --> D[Model-assisted cleaning<br/>ImageClassifierCleaner: relabel / drop]
    D --> E[Fine-tune 2 + 2 epochs<br/>79.5% → 85.6%]
    E --> F[Export to ONNX<br/>parity check on 727 images]
    F --> G[Gradio app + Docker<br/>ONNX Runtime on CPU]
```

1. **Data** ([`notebooks/data_prep.ipynb`](notebooks/data_prep.ipynb)): image search per pasta type, failed downloads removed, 7.3k images across 20 classes.
2. **Training** ([`notebooks/training_and_data_cleaning.ipynb`](notebooks/training_and_data_cleaning.ipynb)): ResNet34, 90/10 split, fine-tuned 5 epochs (~75%). The model's most confident mistakes were then reviewed with `ImageClassifierCleaner` (wrong labels moved, junk images dropped), followed by 2 more epochs (79.5%) and 2 more (85.6%).
3. **Model selection** ([extended notebook](notebooks/training_and_data_cleaning_[extended].ipynb)): ResNet50, EfficientNet-B0 and MobileNetV3-Large (timm) were also fine-tuned; ResNet34 scored best.
4. **Productionising (v2.0)**: the original fastai `.pkl` no longer loads with fastai ≥ 2.8 and is an executable pickle. It was converted once to ONNX ([`scripts/export_onnx.py`](scripts/export_onnx.py)), fastai's validation preprocessing was re-implemented in NumPy, and [`scripts/check_parity.py`](scripts/check_parity.py) confirmed identical predictions. Serving now needs only `onnxruntime`, `numpy` and `pillow`.

## Quickstart

```bash
git clone https://github.com/swamilalit/PastaIQ-TypeDetection.git && cd PastaIQ-TypeDetection
uv venv && uv pip install -e ".[app]"

python -m pastaiq.predict examples/01.png   # downloads the 87 MB ONNX model on first use
python app.py                               # http://localhost:7860
```

```python
from PIL import Image
from pastaiq.predict import PastaClassifier

PastaClassifier().predict(Image.open("examples/03.png"), top=3)
# {'fusilli': 0.89, 'rotini': 0.11, ...}
```

Docker: `docker build -t pastaiq . && docker run -p 7860:7860 pastaiq` (the model is baked into the image). CI lints, tests, checks the released model on the bundled examples, builds the image, smoke-tests the app and publishes it to GHCR.

## Repository

```
src/pastaiq/predict.py   ONNX inference + fastai-equivalent preprocessing
app.py                   Gradio app
scripts/                 export_onnx.py (one-off conversion), check_parity.py
notebooks/               data collection, training, cleaning, model comparison
reports/                 parity and per-class results
examples/                sample photos used by the app
```

The training images and fastai pickles were removed from the working tree in v2.0 (they made every clone ~1.8 GB); they remain in git history before that commit. The images came from a web image search and belong to their owners; they are not redistributed as a dataset.

## License

Code MIT. Built by [Lalit Swami](https://swamilalit.github.io) · [LinkedIn](https://www.linkedin.com/in/lalit-swami/)
