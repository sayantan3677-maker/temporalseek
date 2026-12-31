"""Clipstral wrapper, with a tiny stand-in for the model: frame preprocessing may run in the index build's workers or in the
encoder, and a frame shared by overlapping windows is encoded once."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from temporalseek.models.clipstral import ClipstralEncoder, _to_pixels


def processor(frames):
    return {"pixel_values": [torch.from_numpy(np.asarray(f).copy()).float().div(255).permute(2, 0, 1) for f in frames]}


def encoder():
    e = ClipstralEncoder.__new__(ClipstralEncoder)  # no weights needed
    e.device, e.dtype, e.batch_size, e.encoded = "cpu", torch.float32, 2, 0

    def encode_patches(x):  # one token per frame: its mean colour
        e.encoded += len(x)
        return x.mean(dim=(2, 3))[:, None, :], 1, 1

    e.model = SimpleNamespace(
        vision_model=SimpleNamespace(encode_patches=encode_patches, contrastive_pre_norm=lambda x: x, visual_projection=lambda x: x),
        temporal_encoder=lambda x, h, w: x.reshape(-1, x.shape[-1]).cumsum(0))
    e.preprocess = partial(_to_pixels, processor)
    return e


def windows(frames):
    return [frames[0:3], frames[1:4]]


def test_prepared_frames_give_the_same_vectors_and_are_encoded_once():
    rng = np.random.default_rng(0)
    frames = [Image.fromarray(rng.integers(0, 255, (28, 56, 3), dtype=np.uint8)) for _ in range(4)]
    a, b = encoder(), encoder()
    from_images = a.encode_clips(windows(frames))
    from_tensors = b.encode_clips(windows(b.preprocess(frames)))
    assert np.array_equal(from_images, from_tensors)
    assert a.encoded == b.encoded == 4  # two windows of three frames, four different frames
    assert np.allclose(np.linalg.norm(from_images, axis=1), 1)
