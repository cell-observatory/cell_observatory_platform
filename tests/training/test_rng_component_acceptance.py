"""Actual preprocessing components continue after random-state restoration."""

import json

import torch

from cell_observatory_platform.data.data_shapes import MULTICHANNEL_HYPERCUBE
from cell_observatory_platform.data.masking.mask_generator import MaskGenerator, MaskModes
from cell_observatory_platform.data.transforms.noise import MixedPoissonGaussianNoise
from cell_observatory_platform.training.rng_state import capture_rng_state, restore_rng_state


def _masker():
    return MaskGenerator(
        layout=MULTICHANNEL_HYPERCUBE.TZYXC,
        input_format="TZYXC",
        input_shape=(1, 8, 8, 8, 1),
        patch_shape=(1, 2, 2, 2),
        lateral_mask_scale=(0.25, 0.5),
        axial_mask_scale=(0.25, 0.5),
        temporal_mask_scale=(1.0, 1.0),
        aspect_ratio_scale_hw=(0.5, 1.0),
        num_blocks=1,
        mask_mode=MaskModes.BLOCKED,
        device=torch.device("cpu"),
    )


def test_blocked_masks_continue_the_real_counter_and_next_mask():
    original = _masker()
    for _ in range(4):
        original(batch_size=2)
    saved = json.loads(json.dumps(capture_rng_state({"mask_generator": original})))
    expected = original(batch_size=2)

    resumed = _masker()
    restore_rng_state(saved, {"mask_generator": resumed})
    actual = resumed(batch_size=2)
    assert resumed._itr_counter.value == original._itr_counter.value
    for key in expected:
        if isinstance(expected[key], torch.Tensor):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        else:
            assert actual[key] == expected[key]


def _noise():
    return MixedPoissonGaussianNoise(
        quantum_efficiency=1.0,
        electrons_per_count=1.0,
        sigma_background_noise=1.0,
        mean_background_offset=0.0,
        seed=42,
    )


def test_real_noise_transform_restores_its_lazily_created_device_generator():
    original = _noise()
    synthetic_photons = torch.full((2, 1, 4, 4, 4), 100.0)
    original(synthetic_photons)
    original(synthetic_photons)
    saved = json.loads(json.dumps(capture_rng_state({"noise": original})))
    expected = original(synthetic_photons)

    resumed = _noise()
    assert not resumed._generators
    restore_rng_state(saved, {"noise": resumed})
    assert torch.device("cpu") in resumed._generators
    torch.testing.assert_close(resumed(synthetic_photons), expected, rtol=0, atol=0)
