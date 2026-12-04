"""
A toy encoder for testing an installation, without a model, a framework or a
network connection. It is installed in the container image as
/app/examples/toy_encoder.py and is used by the integration test of the EUCAIM
submission:

    pathreliability audit --adapter /app/examples/toy_encoder.py:Colour --cdm DATASET ...

Its features are the mean and standard deviation of each colour channel and the
mean absolute difference between neighbouring pixels. It says nothing about real
models.
"""
import numpy as np

from pathreliability.adapter import Encoder


class Colour(Encoder):
    name = "toy colour encoder"
    input_size = 64
    normalisation = ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])

    def load(self):
        pass

    def embed(self, batch):
        edges = np.abs(np.diff(batch, axis=2))
        return np.concatenate([batch.mean((1, 2)), batch.std((1, 2)), edges.mean((1, 2))],
                              axis=1).astype(np.float32)
