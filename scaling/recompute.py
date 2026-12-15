"""Reproduce the manuscript's compute-appendix numbers from the analytical cost model.

Asserts they match the shipped values and saves the LeJEPA/LeVJEPA reference tables.
GFLOPs/params tables are forward passes over all patches (no masking); training recipes follow forecast.py:
    MAE: 3 x (encoder over the 25% visible patches + decoder over all patches)
    JEPA: 3 x (context encoder + predictor) + target encoder forward, context sizes from measure_masks.py

Run from scaling/: python recompute.py --outdir ../scaling/data/recompute
"""
import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use('Agg')

import logging
import profile
import sys
import tempfile
import time
from pathlib import Path

import cli
import pandas as pd

import forecast

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

PEAK_BF16, PEAK_FP8 = 989e12, 1979e12

# ViT encoders (the JEPA encoders, plus 22B) and the default MAE decoder from forecast.py
ENCODERS = {v: c["encoder"] for v, c in forecast.JEPA_CONFIGS.items()}
ENCODERS["22B"] = {"layers": 48, "heads": 48, "embedding": 6144, "mlp": 24576}
MAE_DECODER = {"layers": 8, "heads": 16, "embedding": 512, "mlp": 2048}

# 256^2 / 128x256^2 / 16x128x256^2 volumes with (4,)16^3 patches, and the mean JEPA context tokens
NUM_TOKENS = {2: 256, 3: 2048, 4: 8192}
NUM_CONTEXT_TOKENS = {3: 549, 4: 3893}

MAE_ORDER = ["S", "B", "L", "H", "g", "G", "2B", "e", "6B", "22B"]
JEPA_ORDER = ["S", "B", "L", "H", "g", "G", "2B", "e", "6B"]

# shipped table values
MAE_GFLOPS = {
    2: [31, 65, 181, 352, 551, 983, 1002, 1993, 3353, 11230],
    3: [443, 783, 1933, 3549, 5366, 9167, 9051, 17548, 28881, 94320],
    4: [4400, 6696, 14424, 24209, 34587, 54552, 50376, 92220, 143753, 438690],
}
MAE_PARAMS_M = [55, 119, 336, 663, 1044, 1875, 1922, 3838, 6478, 21781]
JEPA_GFLOPS = {
    2: [14, 58, 173, 345, 554, 1087, 997, 2159, 3347],
    3: [196, 671, 1821, 3437, 5355, 10119, 8945, 19001, 28775],
    4: [1960, 5509, 13238, 23023, 34093, 60008, 49100, 99681, 142477],
}
JEPA_PARAMS_M = [24, 106, 324, 651, 1050, 2074, 1913, 4159, 6469]

# LeVJEPA table (B.4.3): 1 global + 4 local views, 95% token drop, two channels, full-view patch embedding
LEVJEPA_NUM_LOCAL_TOKENS = {2: 64, 3: 256, 4: 1024}  # half-size crop per spatial dim
LEVJEPA_FRAMES = {2: 1, 3: 1, 4: 4}  # t / pt
LEVJEPA_PATCH_ELEMENTS = {2: 16 ** 2 * 2, 3: 16 ** 3 * 2, 4: 4 * 16 ** 3 * 2}
LEVJEPA_GFLOPS = {
    2: [4, 14, 46, 96, 153, 278, 286, 573, 971],
    3: [59, 157, 386, 716, 1082, 1879, 2010, 3707, 6383],
    4: [703, 1562, 2795, 4435, 6063, 9568, 11160, 17030, 30510],
}

# empirical validation table (S9): label, model, dims, measured H200 GPU-hours per epoch over 1e6 cubes,
# PFLOPs per epoch, worst hours (BF16, MFU 0.1), best hours (FP8 + 2x sparse attention, MFU 0.6), effective MFU
EMPIRICAL_VALIDATION = [
    ("3D+C MAE-L/16", "MAE", 3, 3.00, 1841, 5.2, 0.22, 0.17),
    ("4D+C MAE-L/16", "MAE", 4, 29.28, 13365, 37.5, 1.56, 0.13),
    ("3D+C JEPA-L", "JEPA", 3, 2.76, 3238, 9.1, 0.38, 0.33),
    ("4D+C JEPA-L", "JEPA", 4, 25.44, 28044, 78.8, 3.28, 0.31),
]


def parse_args(args):
    parser = cli.argparser()

    parser.add_argument(
        "--outdir", default="../scaling/data/recompute", type=Path, help='path to save the manuscript reference tables'
    )

    return parser.parse_known_args(args)[0]


def decoder_flops(num_tokens, config):
    return profile.decoder_transformer_flops(
        num_tokens=num_tokens,
        layers=config["layers"],
        embed_dim=config["embedding"],
        heads=config["heads"],
        mlp_dim=config["mlp"]
    )


def decoder_params(config):
    return profile.decoder_transformer_params(
        layers=config["layers"],
        embed_dim=config["embedding"],
        mlp_dim=config["mlp"]
    )


def mae_params(v):
    return forecast.transformer_params(ENCODERS[v]) + decoder_params(MAE_DECODER)


def jepa_params(v, predictor=None):
    predictor = predictor or forecast.JEPA_CONFIGS[v]["predictor"]
    return forecast.transformer_params(ENCODERS[v]) + forecast.transformer_params(predictor)


def mae_training_flops(v, dim):
    num_tokens = NUM_TOKENS[dim]
    return 3 * (forecast.transformer_flops(round(num_tokens * 0.25), ENCODERS[v]) + decoder_flops(num_tokens, MAE_DECODER))


def jepa_training_flops(v, dim, predictor=None):
    num_tokens = NUM_TOKENS[dim]
    encoder, predictor = ENCODERS[v], predictor or forecast.JEPA_CONFIGS[v]["predictor"]
    return 3 * forecast.transformer_flops(NUM_CONTEXT_TOKENS[dim], encoder) \
        + 3 * forecast.transformer_flops(num_tokens, predictor) \
        + forecast.transformer_flops(num_tokens, encoder)


def levjepa_training_flops(v, dim):
    encoder = ENCODERS[v]
    num_global = round(NUM_TOKENS[dim] * (1 - forecast.LEVJEPA_DROP_RATIO))
    num_local = round(LEVJEPA_NUM_LOCAL_TOKENS[dim] * (1 - forecast.LEVJEPA_DROP_RATIO))
    frames = LEVJEPA_FRAMES[dim]
    causal_frac = (frames + 1) / (2 * frames) if frames > 1 else 1.0

    # forward + weight gradient of the patch projection over the full views
    embedding = 4 * LEVJEPA_PATCH_ELEMENTS[dim] * encoder["embedding"] * (
        forecast.LEVJEPA_GLOBAL_VIEWS * NUM_TOKENS[dim]
        + forecast.LEVJEPA_LOCAL_VIEWS * LEVJEPA_NUM_LOCAL_TOKENS[dim]
    )
    return 3 * (
        forecast.LEVJEPA_GLOBAL_VIEWS * forecast.transformer_flops(num_global, encoder, causal_frac=causal_frac)
        + forecast.LEVJEPA_LOCAL_VIEWS * forecast.transformer_flops(num_local, encoder, causal_frac=causal_frac)
    ) + embedding


def block_flops(n, layers, heads, embedding, mlp):
    """ Per-layer encoder FLOPs written out independently of profile.py (layer norms, attention, residuals, mlp) """
    d = embedding // heads
    attention = heads * (
        3 * n * (2 * embedding - 1) * d + n * (2 * d - 1) * n + n * n + n * (3 * n - 1) + n * (2 * n - 1) * d
    ) + n * (2 * embedding - 1) * embedding
    return layers * (
        2 * (6 * n * embedding - 2) + attention + 2 * n * embedding
        + n * (2 * embedding - 1) * mlp + n * mlp + n * (2 * mlp - 1) * embedding
    )


def check_config_tables():
    for dim in (2, 3, 4):
        n = NUM_TOKENS[dim]
        for i, v in enumerate(MAE_ORDER):
            gflops = round((forecast.transformer_flops(n, ENCODERS[v]) + decoder_flops(n, MAE_DECODER)) / 1e9)
            assert gflops == MAE_GFLOPS[dim][i], f"MAE {dim}D {v}: {gflops} != {MAE_GFLOPS[dim][i]}"
            if dim == 2:
                params = round(mae_params(v) / 1e6)
                assert params == MAE_PARAMS_M[i], f"MAE params {v}: {params} != {MAE_PARAMS_M[i]}"

        for i, v in enumerate(JEPA_ORDER):
            predictor = forecast.JEPA_CONFIGS[v]["predictor"]
            gflops = round((forecast.transformer_flops(n, ENCODERS[v]) + forecast.transformer_flops(n, predictor)) / 1e9)
            assert gflops == JEPA_GFLOPS[dim][i], f"JEPA {dim}D {v}: {gflops} != {JEPA_GFLOPS[dim][i]}"
            if dim == 2:
                params = round(jepa_params(v) / 1e6)
                assert params == JEPA_PARAMS_M[i], f"JEPA params {v}: {params} != {JEPA_PARAMS_M[i]}"

    logger.info("config tables: OK (MAE 2D/3D/4D, JEPA 2D/3D/4D, params)")


def check_levjepa_table(scratch):
    forecasts = forecast.scaling_levjepa(outdir=scratch, mfu=0.1)

    for dim in (2, 3, 4):
        for i, v in enumerate(JEPA_ORDER):
            flops = levjepa_training_flops(v, dim)
            assert round(flops / 1e9) == LEVJEPA_GFLOPS[dim][i], f"LeVJEPA {dim}D {v}: {round(flops / 1e9)} != {LEVJEPA_GFLOPS[dim][i]}"

            # forecast.py rounds to 3 decimals
            row = forecasts.loc[f"{dim}D(rgb) LeVJEPA {v}/16"]
            assert abs(row.training_gflops_per_volume - flops / 1e9) <= 0.00051, f"forecast LeVJEPA {dim}D {v}"

    logger.info("LeVJEPA table: OK (two channels, full-view embedding, 1 global + 4 local, matches forecast.py)")


def check_levjepa_forecasts(scratch, outdir):
    # a 32 -> 16 projection of 40 patches: 40,960 forward FLOPs, 81,920 with dW, 122,880 with dX
    assert profile.patch_embedding_flops(40, [32], 16) == 40960
    assert profile.patch_embedding_flops(40, [32], 16, training=True) == 81920
    assert profile.patch_embedding_flops(40, [32], 16, training=True, input_requires_grad=True) == 122880

    full = forecast.scaling_levjepa(outdir=scratch, mfu=0.1)
    no_drop = forecast.scaling_levjepa(outdir=scratch, mfu=0.1, drop=0)
    single = forecast.scaling_levjepa(outdir=scratch, mfu=0.1, vl=0)
    per_frame = forecast.scaling_levjepa(outdir=scratch, mfu=0.1, tpatch=1)
    assert len(full) == 108

    # embedding GFLOPs of two-channel ViT-L with one global + four N/8 crops
    for dim, expected in [(3, 103.079215104), (4, 1649.267441664)]:
        key = f"{dim}D(rgb) LeVJEPA L/16"
        row = full.loc[key]
        assert abs(row.training_patch_embedding_gflops - expected) < 1e-9
        assert abs(no_drop.loc[key].training_patch_embedding_gflops - expected) < 1e-9  # tokens drop after embedding
        assert abs(row.training_patch_embedding_gflops / single.loc[key].training_patch_embedding_gflops - 1.5) < 1e-12
        assert abs(full.loc[key.replace("(rgb)", "(g)")].training_patch_embedding_gflops * 2 - expected) < 1e-9
        assert abs(per_frame.loc[key].training_patch_embedding_gflops - expected) < 1e-9
        assert abs(row.training_gflops_per_volume - row.training_block_gflops - expected) <= 0.00051

    # the embedding is a large share of the 4D cost, so leaving it out would show here
    row = full.loc["4D(rgb) LeVJEPA L/16"]
    assert row.training_gflops_per_volume - row.training_block_gflops > 1600

    rows = []
    for mode, df in [("full", full), ("single", single), ("per_frame", per_frame)]:
        for _, row in df.iterrows():
            if row["data"] not in ("3D(rgb)", "4D(rgb)") or row["px"] != 16:
                continue
            rows.append({
                "mode": mode,
                "dimension": row["data"][:2],
                "model": row["class"].split("/")[0],
                "embedding_gflops": row.training_patch_embedding_gflops,
                "block_gflops": row.training_block_gflops,
                "gflops": row.training_patch_embedding_gflops + row.training_block_gflops,
                "bidirectional_gflops": row.training_gflops_bidirectional,
            })
    pd.DataFrame(rows).to_csv(outdir / "manuscript_encoder_subtotals.csv", index=False)

    logger.info("LeVJEPA forecasts: OK (views, channels, drop and temporal-patch invariance, embedding share)")


def check_lejepa_forecasts(scratch, outdir):
    rows = []
    for mode, kwargs in [
        ("shared", {}),
        ("paper", {"variant": "paper"}),
        ("local", {"variant": "local"}),
        ("single", {"vg": 1, "vl": 0}),
    ]:
        df = forecast.scaling_lejepa(outdir=scratch, **kwargs)
        assert len(df) == 108

        for _, row in df.iterrows():
            n, n_local = int(row.patches_per_volume), int(row.context_patches)
            config = [int(row[k]) for k in ("encoder_layers", "encoder_heads", "encoder_embedding", "encoder_mlp")]
            global_passes = (2 if mode == "paper" else 1) * int(row.global_views)
            local_views = int(row.local_views)
            patch_elements = int(row.pt * row.pz * row.py * row.px * row.pc)

            embedding = 4 * config[2] * patch_elements * (global_passes * n + local_views * n_local)
            blocks = 3 * (global_passes * block_flops(n, *config) + local_views * block_flops(n_local, *config))
            assert abs(row.training_patch_embedding_gflops - embedding / 1e9) < 1e-9
            assert abs(row.training_gflops_per_volume - (embedding + blocks) / 1e9) <= 0.00051

            if row["data"] in ("3D(rgb)", "4D(rgb)") and row.px == 16:
                rows.append({
                    "mode": mode,
                    "dimension": row["data"][:2],
                    "model": row["class"].split("/")[0],
                    "gflops": (embedding + blocks) / 1e9,
                    "embedding_gflops": embedding / 1e9,
                })

    reference = pd.DataFrame(rows)
    reference.to_csv(outdir / "manuscript_lejepa_subtotals.csv", index=False)

    # the paper variant encodes the global views twice, the local variant drops them
    for dim in ("3D", "4D"):
        gflops = reference[(reference.dimension == dim) & (reference.model == "L")].set_index("mode").gflops
        assert abs(gflops["paper"] - gflops["shared"] - 2 * gflops["single"]) < 1e-6
        assert abs(gflops["shared"] - gflops["local"] - 2 * gflops["single"]) < 1e-6

    logger.info("LeJEPA forecasts: OK (432 configurations against independent block/embedding formulas)")


def check_empirical_validation():
    for label, family, dim, hours, pflops, worst, best, effective_mfu in EMPIRICAL_VALIDATION:
        flops_per_epoch = 1e6 * (mae_training_flops("L", dim) if family == "MAE" else jepa_training_flops("L", dim))

        assert round(flops_per_epoch / 1e15) == pflops, f"{label} PFLOPs"
        assert round(flops_per_epoch / (PEAK_BF16 * 0.1) / 3600, 1) == worst, f"{label} worst hours"
        assert round(flops_per_epoch / 2 / (PEAK_FP8 * 0.6) / 3600, 2) == best, f"{label} best hours"
        assert round(flops_per_epoch / (hours * 3600 * PEAK_BF16), 2) == effective_mfu, f"{label} effective MFU"

    logger.info("empirical-validation table: OK (PFLOPs, worst/best hours, effective MFU)")


def milestone_days(h200_hours_per_epoch, epochs, multiplier, speedup):
    """ B200 milestone estimate: worst speedup=2 (B200 only), best speedup=8 (B200 + FP8 + sparse attention) """
    return h200_hours_per_epoch / speedup * epochs * multiplier / 24


def check_milestones():
    # 4D+C JEPA-L pretraining, 1,600 epochs, multiplier 10 (milestone-2 row)
    worst = milestone_days(25.44, 1600, 10, 2)
    best = milestone_days(25.44, 1600, 10, 8)
    assert abs(worst - 8478) / 8478 < 0.001, worst
    assert abs(best - 2119) / 2119 < 0.001, best
    logger.info(f"milestone recipe: OK ({best:,.0f}--{worst:,.0f} B200-days vs shipped 2,119--8,478)")


def main(args=None):
    timeit = time.time()
    args = parse_args(args)
    logger.info(args)

    args.outdir.mkdir(parents=True, exist_ok=True)
    logging.getLogger("profile").setLevel(logging.WARNING)
    logging.getLogger("forecast").setLevel(logging.WARNING)

    check_config_tables()
    with tempfile.TemporaryDirectory() as scratch:  # the forecast functions also save their own CSVs
        check_levjepa_table(Path(scratch))
        check_levjepa_forecasts(Path(scratch), args.outdir)
        check_lejepa_forecasts(Path(scratch), args.outdir)
    check_empirical_validation()
    check_milestones()

    logger.info(f"All checks passed; reference tables saved to {args.outdir}")
    logger.info(f"Total time elapsed: {time.time() - timeit:.2f} sec.")


if __name__ == "__main__":
    main()
