import numpy as np
import pytest
from PIL import Image

from pastaiq.predict import LABELS, MEAN, STD, PastaClassifier, preprocess, softmax


def test_preprocess_shape_and_normalisation():
    img = Image.new("RGB", (640, 480), color=(124, 116, 104))  # ~ImageNet mean colour
    x = preprocess(img)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert np.allclose(
        x.mean(axis=(1, 2)), ((np.array([124, 116, 104]) / 255) - MEAN) / STD, atol=1e-5
    )


def test_preprocess_handles_grayscale_and_alpha():
    assert preprocess(Image.new("L", (100, 300))).shape == (3, 224, 224)
    assert preprocess(Image.new("RGBA", (300, 100))).shape == (3, 224, 224)


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0]]))
    assert np.allclose(p.sum(1), 1) and p[1, 0] == pytest.approx(1.0)


def test_labels_match_training_vocab():
    assert len(LABELS) == 20 and sorted(LABELS) == LABELS


class FakeSession:
    def run(self, _, feeds):
        batch = feeds["image"]
        logits = np.zeros((len(batch), 20), dtype=np.float32)
        logits[:, LABELS.index("penne")] = 5.0
        return [logits]


def test_classifier_returns_top_k_sorted():
    clf = PastaClassifier.__new__(PastaClassifier)
    clf.session = FakeSession()
    out = clf.predict(Image.new("RGB", (50, 50)), top=3)
    assert list(out)[0] == "penne" and len(out) == 3
    assert list(out.values()) == sorted(out.values(), reverse=True)
