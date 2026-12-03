"""Compare the deployed encoder with vectors from the index-building encoder."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from vectorstore.onnx_encoder import OnnxSentenceEncoder


def test_deployment_encoder_matches_committed_reference_vectors():
    model_dir = os.environ.get("SHL_ONNX_MODEL_DIR")
    if not model_dir:
        pytest.skip("Run with the packaged ONNX model to verify encoder parity.")

    vectorstore = Path(__file__).resolve().parents[1] / "vectorstore"
    documents = json.loads((vectorstore / "retrieval_documents.json").read_text(encoding="utf-8"))
    texts = [document["retrieval_text"] for document in documents]
    longest = max(range(len(texts)), key=lambda position: len(texts[position]))
    positions = sorted({0, len(texts) // 2, len(texts) - 1, longest})
    reference = np.load(vectorstore / "embeddings.npy", allow_pickle=False)[positions]
    vectors = OnnxSentenceEncoder(Path(model_dir)).encode([texts[position] for position in positions])

    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, reference, atol=2e-4, rtol=0)
