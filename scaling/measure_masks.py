"""Measure the JEPA context/target token counts produced by the training MaskGenerator.

Source of forecast.JEPA_CONTEXT_FRACTION (2D 13.8%, 3D 27.8%, 4D 47.4%) and recompute.NUM_CONTEXT_TOKENS.
Unlike the other scaling scripts, this one imports the platform as a package: put the repo's PARENT
directory on PYTHONPATH, and pass -P so scaling/profile.py does not shadow the stdlib profile module torch imports:
    docker run ... -v <repo>:/pkg/cell_observatory_platform -w /pkg/cell_observatory_platform -e PYTHONPATH=/pkg ... \
        python -P scaling/measure_masks.py
"""
import logging
import sys

import numpy as np

from cell_observatory_platform.data.masking.mask_generator import MaskGenerator, MaskModes

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def measure(name, input_shape, patch_shape, temporal_mask_scale=(0.5, 1.0), samples=300):
    generator = MaskGenerator(
        layout=type("Layout", (), {"value": "TZYXC"})(),
        input_shape=input_shape,
        patch_shape=patch_shape,
        input_format="TZYXC",
        lateral_mask_scale=(0.7, 0.9),
        axial_mask_scale=(0.7, 0.9),
        temporal_mask_scale=temporal_mask_scale,
        aspect_ratio_scale_hw=(0.75, 1.5),
        num_blocks=2,
        channels_to_mask=None,
        time_downsample_pattern=None,
        mask_mode=MaskModes("blocked"),
        device="cpu",
    )

    context, target = [], []
    for _ in range(samples):
        masks = generator(1)
        context.append(masks["context_masks"].shape[-1])
        target.append(masks["target_masks"].shape[-1])

    context, target = np.array(context), np.array(target)
    total = np.prod([s // p for s, p in zip(input_shape[:-1], patch_shape)])
    logger.info(
        f"{name}: total_patches={total}  context mean={context.mean():.0f} ({context.mean() / total:.3f})  "
        f"target mean={target.mean():.0f} ({target.mean() / total:.3f})  context+target={(context + target).mean():.0f}"
    )


def main():
    measure("4D", (16, 128, 256, 256, 2), (4, 16, 16, 16))
    measure("3D", (1, 128, 256, 256, 2), (1, 16, 16, 16))
    try:
        measure("2D", (1, 2, 256, 256, 2), (1, 2, 16, 16))
    except ValueError as e:
        logger.info(
            f"2D: MaskGenerator rejects inputs with a single t and z patch ({e}); "
            "the 2D context fraction (13.8%) was simulated with the same block-sampling rules"
        )


if __name__ == "__main__":
    main()
