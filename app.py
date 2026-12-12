"""Gradio web app: upload a photo, get the top-5 pasta types.

python app.py            # http://localhost:7860
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from pastaiq.predict import PastaClassifier

EXAMPLES = sorted(str(p) for p in Path(__file__).parent.glob("examples/*.png"))
classifier = PastaClassifier()


def classify(image):
    return classifier.predict(image, top=5) if image is not None else {}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Pasta photo"),
    outputs=gr.Label(num_top_classes=5, label="Pasta type"),
    examples=EXAMPLES,
    title="PastaIQ: which pasta is this?",
    description="ResNet34 fine-tuned on 7.3k images of 20 pasta types (85.6% top-1, 97.3% "
    "top-3 on held-out images). Runs on CPU with ONNX Runtime.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
