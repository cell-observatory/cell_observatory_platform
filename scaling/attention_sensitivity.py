"""Arithmetic sensitivity of the MAE/JEPA training budgets to the attention (token-token) work.

For each retained fraction r of the attention work, sparse FLOPs = fixed + r * attention,
where fixed is everything but the token-token products (projections, MLPs, embeddings).
This is FLOP arithmetic only: no claim of measured sparse-kernel throughput or quality equivalence.

Run from scaling/: python attention_sensitivity.py --outdir ../scaling/data/attention_sensitivity
"""
import warnings

warnings.filterwarnings("ignore")

import logging
import profile
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cli
import pandas as pd

import recompute

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

DIMENSIONS = (3, 4)
MODELS = ("L", "H", "g")
METHODS = {
    "MAE": recompute.mae_training_flops,
    "JEPA": recompute.jepa_training_flops,
}
RETAINED = (0, 0.25, 0.5, 0.75, 1)


def parse_args(args):
    parser = cli.argparser()

    parser.add_argument(
        "--outdir", default="../scaling/data/attention_sensitivity", type=Path, help='path to save the table'
    )

    return parser.parse_known_args(args)[0]


@contextmanager
def retained_attention(fraction):
    """ Scale the token-token work of every profile.self_attention_flops call by `fraction` """
    dense_attention = profile.self_attention_flops

    def sparse_attention(num_tokens, input_dim, output_dim, causal_frac=1.0):
        return dense_attention(num_tokens, input_dim, output_dim, causal_frac=causal_frac * fraction)

    profile.self_attention_flops = sparse_attention
    try:
        yield
    finally:
        profile.self_attention_flops = dense_attention


def training_flops(method, model, dim, retained):
    """ Training FLOPs per volume when attention keeps a `retained` fraction of its token-token work """
    with retained_attention(retained):
        return METHODS[method](model, dim)


def sensitivity(method, model, dim):
    """ Table rows for one model: dense and attention-free budgets, then one row per retained fraction """
    dense = METHODS[method](model, dim)
    fixed = training_flops(method, model, dim, retained=0)
    attention = dense - fixed
    assert 0 < fixed < dense
    assert training_flops(method, model, dim, retained=1) == dense  # full attention reproduces the dense budget

    rows = []
    for retained in RETAINED:
        sparse = training_flops(method, model, dim, retained=retained)
        assert abs(sparse - (fixed + retained * attention)) < 1  # linear in the retained fraction

        rows.append({
            "dimension": f"{dim}D",
            "method": method,
            "model": model,
            "retained": retained,
            "dense_gflops": dense / 1e9,
            "fixed_gflops": fixed / 1e9,
            "attention_fraction": attention / dense,
            "speedup": dense / sparse,
        })

    return rows


def main(args=None):
    timeit = time.time()
    args = parse_args(args)
    logger.info(args)

    args.outdir.mkdir(parents=True, exist_ok=True)
    logging.getLogger("profile").setLevel(logging.WARNING)

    df = pd.DataFrame([
        row
        for dim in DIMENSIONS
        for model in MODELS
        for method in METHODS
        for row in sensitivity(method, model, dim)
    ])

    savepath = args.outdir / "attention_sensitivity.csv"
    df.to_csv(savepath, index=False)
    logger.info(f"\n{df[df['model'] == 'L'].to_string(index=False)}")
    logger.info(f"Saved {savepath}")

    logger.info(f"Total time elapsed: {time.time() - timeit:.2f} sec.")


if __name__ == "__main__":
    main()
