import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use('Agg')

import argparse
import logging
import profile
import sys
import time
from pathlib import Path

import cli
import numpy as np
import pandas as pd
import vis

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args(args):
    parser = cli.argparser()


    parser.add_argument(
        "--order", default='t-z-y-x-c', help='order of dimensions', type=str,
    )

    parser.add_argument(
        "--ishape", default='16-128-128-128-2', help='input shape', type=str,
    )

    parser.add_argument(
        "--ipatch", default='2-16-16-16-2', help='patch size', type=str,
    )

    parser.add_argument("--rgb", action="store_true")

    parser.add_argument(
        "--outdir", default="../scaling/data", type=Path, help='path to save trained models'
    )

    parser.add_argument(
        "--arch", type=str, default='published_models', 
        choices=["gpt_vit", "powerlaw", "published_models", "vit", "mae_ssl", "mae_ft", "transformer",
                 "jepa_ssl", "jepa_ft", "lejepa_paper", "lejepa_shared", "lejepa_local", "levjepa"],
        help='architecture to use'
    )

    parser.add_argument(
        "--mask_ratio", type=float, default=0.0,
        help='mask ratio for mae pretraining'
    )

    parser.add_argument(
        "--cost_h100_per_hr", type=float, default=49.24/8,
        help='https://www.coreweave.com/pricing'
    )

    parser.add_argument(
        "--dtype", type=str, default='float16', choices=["float8", "float16", "float32", "float64"],
        help='optional dtype to use'
    )

    parser.add_argument(
        "--batch_size", default=4096, type=int, help="number of volumes per batch"
    )
    
    parser.add_argument(
        "--gpu", type=str, default='H200', choices=["TPUv3", "A100", "H100", "H200", "B100", "B200"],
        help='GPU to use'
    )
    
    return parser.parse_known_args(args)[0]


def scaling_transformer(
    ishape={'t': 16, 'z': 128, 'y': 128, 'x': 128, 'c': 3},
    dtype='float16',
    outdir=Path("../scaling/data/transformers"),
    mfu=0.5,
    gpu="H200",
    tpatch=2,
):
    dimensions = {
        "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
        "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
        "3D(g)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
        "3D(rgb)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
        "4D(g)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
        "4D(rgb)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']}
    }
    configs = {
        "1b": {"layers": 1, "heads": 16, "embedding": 128, "mlp": 512},
        "2b": {"layers": 2, "heads": 16, "embedding": 256, "mlp": 1024},
        "4b": {"layers": 4, "heads": 16, "embedding": 512, "mlp": 2048},
        "8b": {"layers": 8, "heads": 16, "embedding": 768, "mlp": 3072},
        "T": {"layers": 12, "heads": 3, "embedding": 192, "mlp": 768},
        "S": {"layers": 12, "heads": 6, "embedding": 384, "mlp": 1536},
        "B": {"layers": 12, "heads": 12, "embedding": 768, "mlp": 3072},
        "L": {"layers": 24, "heads": 16, "embedding": 1024, "mlp": 4096},
        "H": {"layers": 32, "heads": 16, "embedding": 1280, "mlp": 5120},
        "g": {"layers": 40, "heads": 16, "embedding": 1408, "mlp": 6144},
        # "G": {"layers": 48, "heads": 16, "embedding": 1664, "mlp": 8192},
        "e": {"layers": 56, "heads": 16, "embedding": 1792, "mlp": 15360},
        "22B": {"layers": 48, "heads": 48, "embedding": 6144, "mlp": 24576},
    }

    transformer_configs, vit_configs = {}, {}
    for patch in [14, 16]:
        patches = {
            "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
            "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
            "3D(g)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": 1},
            "3D(rgb)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": ishape['c']},
            "4D(g)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": 1},
            "4D(rgb)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": ishape['c']}
        }

        for dims in dimensions.keys():

            volume_size = list(dimensions[dims].values())
            patch_size = list(patches[dims].values())
            num_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size)

            memory_per_volume = profile.data_memory_footprint(
                volume_size=volume_size,
                batch_size=1,
                dtype=dtype,
            )

            for transformer in ["En", "De", "AE"]:
                for c in configs:
                    print(f"{dims} {c}/{patch} {transformer}")
                    layers = configs[c]["layers"]
                    heads = configs[c]["heads"]
                    embedding = configs[c]["embedding"]
                    mlp = configs[c]["mlp"]

                    if transformer == "En":
                        params = profile.encoder_transformer_params(
                            layers=layers,
                            embed_dim=embedding,
                            mlp_dim=mlp
                        )
                        flops = profile.encoder_transformer_flops(
                            num_tokens=num_tokens,
                            layers=layers,
                            embed_dim=embedding,
                            heads=heads,
                            mlp_dim=mlp
                        )
                        flops_per_token = layers * profile.encoder_flops(1, embedding, heads, mlp)
                    elif transformer == "De":
                        params = profile.decoder_transformer_params(
                            layers=layers,
                            embed_dim=embedding,
                            mlp_dim=mlp
                        )
                        flops = profile.decoder_transformer_flops(
                            num_tokens=num_tokens,
                            layers=layers,
                            embed_dim=embedding,
                            heads=heads,
                            mlp_dim=mlp
                        )
                        flops_per_token = layers * profile.decoder_flops(1, embedding, heads, mlp)
                    else:
                        eparams = profile.encoder_transformer_params(
                            layers=layers,
                            embed_dim=embedding,
                            mlp_dim=mlp
                        )
                        dparams = profile.decoder_transformer_params(
                            layers=layers,
                            embed_dim=embedding,
                            mlp_dim=mlp
                        )
                        params = eparams + dparams

                        eflops = profile.encoder_transformer_flops(
                            num_tokens=num_tokens,
                            layers=layers,
                            embed_dim=embedding,
                            heads=heads,
                            mlp_dim=mlp
                        )
                        eflops_per_token = layers * profile.encoder_flops(1, embedding, heads, mlp)

                        dflops = profile.decoder_transformer_flops(
                            num_tokens=num_tokens,
                            layers=layers,
                            embed_dim=embedding,
                            heads=heads,
                            mlp_dim=mlp
                        )
                        dflops_per_token = layers * profile.decoder_flops(1, embedding, heads, mlp)

                        flops = eflops + dflops
                        flops_per_token = eflops_per_token + dflops_per_token

                    gflops = np.round(flops / 1e9, 3)
                    gflops_per_patch = np.round(flops_per_token / 1e9, 3)

                    model_inference_memory = profile.transformer_inference_memory_footprint(
                        params=params,
                        dtype=dtype
                    )

                    model_training_memory = profile.transformer_training_memory_footprint(
                        params=params,
                        dtype=dtype
                    )

                    inference_time_per_volume = profile.compute_time(flops=flops, gpu=gpu, unit="seconds", mfu=mfu)
                    training_time_per_volume = profile.compute_time(flops=3 * flops, gpu=gpu, unit="seconds", mfu=mfu)

                    patches_per_volume = np.prod([s // p for s, p in zip(volume_size, patch_size)])
                    pixels_per_patch = np.prod(patch_size)
                    volumes_per_h100 = 80 // memory_per_volume

                    transformer_configs[f"{dims} {c}/{patch} {transformer}"] = {
                        "data": dims,
                        "class": f"{c}/{patch}",
                        "transformer": transformer,
                        "layers": layers,
                        "heads": heads,
                        "mlp": mlp,
                        "embedding": embedding,
                        "t": dimensions[dims]["t"],
                        "x": dimensions[dims]["x"],
                        "y": dimensions[dims]["y"],
                        "z": dimensions[dims]["z"],
                        "c": dimensions[dims]["c"],
                        "pt": patches[dims]["t"],
                        "px": patches[dims]["x"],
                        "py": patches[dims]["y"],
                        "pz": patches[dims]["z"],
                        "pc": patches[dims]["c"],
                        "patches_per_volume": patches_per_volume,
                        "pixels_per_patch": pixels_per_patch,
                        "volumes_per_h100": volumes_per_h100,
                        "memory_per_volume": memory_per_volume,
                        "parameters": params,
                        "inference_gflops_per_volume": gflops,
                        "training_gflops_per_volume": 3 * gflops,
                        "gflops_per_patch": gflops_per_patch,
                        "model_inference_memory": model_inference_memory,
                        "model_training_memory": model_training_memory,
                        "inference_time_per_volume": inference_time_per_volume,
                        "training_time_per_volume": training_time_per_volume,
                        "mfu": mfu,
                    }

    transformer_scaling = pd.DataFrame.from_dict(transformer_configs, orient='index')
    transformer_scaling = transformer_scaling.sort_values(['px', 'parameters', 'layers', 'heads'],
                                                          ascending=[True, True, True, True])
    transformer_scaling.to_csv(outdir / f"transformers_{str(mfu).replace('.', 'p')}_mfu.csv")
    return transformer_scaling


def scaling_vit(
    ishape={'t': 16, 'z': 128, 'y': 128, 'x': 128, 'c': 3},
    dtype='float16',  # per channel
    outdir=Path("../scaling/data/vits"),
    only_2d=False,
    mfu=0.5,
    gpu="H200",
    tpatch=2,
):
    if only_2d:
        vit_dimensions = {
            "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
            "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
        }
    else:
        vit_dimensions = {
            "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
            "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
            "3D(g)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
            "3D(rgb)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
            "4D(g)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
            "4D(rgb)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']}
        }

    vits = {
        "S": {"layers": 12, "heads": 6, "embedding": 384, "mlp": 1536},
        "B": {"layers": 12, "heads": 12, "embedding": 768, "mlp": 3072},
        "L": {"layers": 24, "heads": 16, "embedding": 1024, "mlp": 4096},
        "H": {"layers": 32, "heads": 16, "embedding": 1280, "mlp": 5120},
        "g": {"layers": 40, "heads": 16, "embedding": 1408, "mlp": 6144},
        # "G": {"layers": 48, "heads": 16, "embedding": 1664, "mlp": 8192},
        "e": {"layers": 56, "heads": 16, "embedding": 1792, "mlp": 15360},
        "22B": {"layers": 48, "heads": 48, "embedding": 6144, "mlp": 24576},
    }

    vit_configs = {}
    for patch in [14, 16]:
        if only_2d:
            patches = {
                "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
                "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
            }
        else:
            patches = {
                "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
                "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
                "3D(g)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": 1},
                "3D(rgb)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": ishape['c']},
                "4D(g)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": 1},
                "4D(rgb)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": ishape['c']}
        }

        for dims in vit_dimensions.keys():

            volume_size = list(vit_dimensions[dims].values())
            patch_size = list(patches[dims].values())
            num_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size)

            memory_per_volume = profile.data_memory_footprint(
                volume_size=volume_size,
                batch_size=1,
                dtype=dtype,
            )

            for v in vits:
                logger.info(f"{dims} ViT {v}/{patch}")
                logger.info(f"patchify: {volume_size=}, {patch_size=} -> {num_tokens:,d} tokens")

                layers = vits[v]["layers"]
                heads = vits[v]["heads"]
                embedding = vits[v]["embedding"]
                mlp = vits[v]["mlp"]

                params = profile.encoder_transformer_params(
                    layers=layers,
                    embed_dim=embedding,
                    mlp_dim=mlp
                )
                flops = profile.encoder_transformer_flops(
                    num_tokens=num_tokens,
                    layers=layers,
                    embed_dim=embedding,
                    heads=heads,
                    mlp_dim=mlp
                )
                flops_per_patch = layers * profile.encoder_flops(1, embedding, heads, mlp)

                model_inference_memory = profile.transformer_inference_memory_footprint(
                    params=params,
                    dtype=dtype
                )

                model_training_memory = profile.transformer_training_memory_footprint(
                    params=params,
                    dtype=dtype
                )

                inference_time_per_volume = profile.compute_time(flops=flops, gpu=gpu, unit="seconds", mfu=mfu)
                training_time_per_volume = profile.compute_time(flops=3 * flops, gpu=gpu, unit="seconds", mfu=mfu)
                gflops = np.round(flops / 1e9, 3)
                gflops_per_patch = np.round(flops_per_patch / 1e9, 3)

                patches_per_volume = np.prod([s // p for s, p in zip(volume_size, patch_size)])
                pixels_per_patch = np.prod(patch_size)
                volumes_per_h100 = 80 // memory_per_volume

                """
                    ViT L/16: https://arxiv.org/pdf/2010.11929.pdf (table 6)
                    exaFLOPs = 783
                    epochs = 7
                    dataset = 303,000,000
                    TPUv3 peak FLOPS = 123 * 10**12

                    training_time_per_volume = (783 * 10^18) / 7 / 303,000,000 / (123 * 10**12)
                    training_time_per_volume = 0.00300134543
                """
                vit_configs[f"{dims} ViT {v}/{patch}"] = {
                    "data": dims,
                    "class": f"{v}/{patch}",
                    "transformer": "encoder",
                    "layers": layers,
                    "heads": heads,
                    "mlp": mlp,
                    "embedding": embedding,
                    "t": vit_dimensions[dims]["t"],
                    "x": vit_dimensions[dims]["x"],
                    "y": vit_dimensions[dims]["y"],
                    "z": vit_dimensions[dims]["z"],
                    "c": vit_dimensions[dims]["c"],
                    "pt": patches[dims]["t"],
                    "px": patches[dims]["x"],
                    "py": patches[dims]["y"],
                    "pz": patches[dims]["z"],
                    "pc": patches[dims]["c"],
                    "patches_per_volume": patches_per_volume,
                    "pixels_per_patch": pixels_per_patch,
                    "volumes_per_h100": volumes_per_h100,
                    "memory_per_volume": memory_per_volume,
                    "parameters": params,
                    "inference_gflops_per_volume": gflops,
                    "training_gflops_per_volume": 3 * gflops,
                    "gflops_per_patch": gflops_per_patch,
                    "model_inference_memory": model_inference_memory,
                    "model_training_memory": model_training_memory,
                    "inference_time_per_volume": inference_time_per_volume,
                    "training_time_per_volume": training_time_per_volume,
                    "mfu": mfu,
                }

    vit_scaling = pd.DataFrame.from_dict(vit_configs, orient='index')
    vit_scaling = vit_scaling.sort_values(['px', 'parameters', 'layers', 'heads'], ascending=[True, True, True, True])
    vit_scaling.to_csv(outdir / f"vits_{str(mfu).replace('.', 'p')}_mfu.csv")
    return vit_scaling


def scaling_mae_ssl(
    ishape={'t': 16, 'z': 128, 'y': 128, 'x': 128, 'c': 3},
    dtype='float16',  # per channel
    outdir=Path("../scaling/data/maes/ssl"),
    mask_ratio=0.75,
    only_2d=False,
    mfu=0.5,
    gpu="H200",
    tpatch=2,
):
    if only_2d:
        maes_dimensions = {
            "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
            "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
        }
    else:
        maes_dimensions = {
            "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
            "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
            "3D(g)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
            "3D(rgb)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
            "4D(g)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
            "4D(rgb)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']}
        }

    maes_encoders = {
        "S": {"layers": 12, "heads": 6, "embedding": 384, "mlp": 1536},
        "B": {"layers": 12, "heads": 12, "embedding": 768, "mlp": 3072},
        "L": {"layers": 24, "heads": 16, "embedding": 1024, "mlp": 4096},
        "H": {"layers": 32, "heads": 16, "embedding": 1280, "mlp": 5120},
        "2B": {"layers": 24, "heads": 32, "embedding": 2560, "mlp": 10240},
        "6B": {"layers": 32, "heads": 32, "embedding": 4096, "mlp": 16384},
        "g": {"layers": 40, "heads": 16, "embedding": 1408, "mlp": 6144},
        # "G": {"layers": 48, "heads": 16, "embedding": 1664, "mlp": 8192},
        "e": {"layers": 56, "heads": 16, "embedding": 1792, "mlp": 15360},
        "22B": {"layers": 48, "heads": 48, "embedding": 6144, "mlp": 24576},
    }
    maes_decoders = {
        "default": {"layers": 8, "heads": 16, "embedding": 512, "mlp": 2048},
    }

    mae_configs = {}
    for patch in [14, 16]:
        if only_2d:
            patches = {
                "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
                "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
            }
        else:
            patches = {
                "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
                "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
                "3D(g)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": 1},
                "3D(rgb)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": ishape['c']},
                "4D(g)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": 1},
                "4D(rgb)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": ishape['c']}
            }

        for dims in maes_dimensions.keys():

            volume_size = list(maes_dimensions[dims].values())
            patch_size = list(patches[dims].values())
            num_encoder_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size, mask_ratio=mask_ratio)
            num_decoder_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size, mask_ratio=0.0)
            
            memory_per_volume = profile.data_memory_footprint(
                volume_size=volume_size,
                batch_size=1,
                dtype=dtype,
            )

            for v in maes_encoders:
                logger.info(f"{dims} MAE {v}/{patch}")
                logger.info(f"patchify: {volume_size=}, {patch_size=} -> {num_encoder_tokens:,d} encoder tokens, {num_decoder_tokens:,d} decoder tokens")


                e_layers = maes_encoders[v]["layers"]
                e_heads = maes_encoders[v]["heads"]
                e_embedding = maes_encoders[v]["embedding"]
                e_mlp = maes_encoders[v]["mlp"]

                d_layers = maes_decoders["default"]["layers"]
                d_heads = maes_decoders["default"]["heads"]
                d_embedding = maes_decoders["default"]["embedding"]
                d_mlp = maes_decoders["default"]["mlp"]

                eparams = profile.encoder_transformer_params(
                    layers=e_layers,
                    embed_dim=e_embedding,
                    mlp_dim=e_mlp
                )
                dparams = profile.decoder_transformer_params(
                    layers=d_layers,
                    embed_dim=d_embedding,
                    mlp_dim=d_mlp
                )
                params = eparams + dparams

                eflops = profile.encoder_transformer_flops(
                    num_tokens=num_encoder_tokens,
                    layers=e_layers,
                    embed_dim=e_embedding,
                    heads=e_heads,
                    mlp_dim=e_mlp
                )
                eflops_per_token = e_layers * profile.encoder_flops(1, e_embedding, e_heads, e_mlp)

                dflops = profile.decoder_transformer_flops(
                    num_tokens=num_decoder_tokens,
                    layers=d_layers,
                    embed_dim=d_embedding,
                    heads=d_heads,
                    mlp_dim=d_mlp
                )
                dflops_per_token = d_layers * profile.decoder_flops(1, d_embedding, d_heads, d_mlp)

                flops = eflops + dflops
                flops_per_patch = eflops_per_token + dflops_per_token

                model_inference_memory = profile.transformer_inference_memory_footprint(
                    params=params,
                    dtype=dtype
                )

                model_training_memory = profile.transformer_training_memory_footprint(
                    params=params,
                    dtype=dtype
                )

                inference_time_per_volume = profile.compute_time(flops=flops, gpu=gpu, unit="seconds", mfu=mfu)
                training_time_per_volume = profile.compute_time(flops=3 * flops, gpu=gpu, unit="seconds", mfu=mfu)
                gflops = np.round(flops / 1e9, 3)
                gflops_per_patch = np.round(flops_per_patch / 1e9, 3)

                patches_per_volume = np.prod([s // p for s, p in zip(volume_size, patch_size)])
                pixels_per_patch = np.prod(patch_size)
                volumes_per_h100 = 80 // memory_per_volume

                mae_configs[f"{dims} MAE {v}/{patch}"] = {
                    "data": dims,
                    "class": f"{v}/{patch}",
                    "transformer": "autoencoder",
                    "encoder_layers": e_layers,
                    "encoder_heads": e_heads,
                    "encoder_mlp": e_mlp,
                    "encoder_embedding": e_embedding,
                    "decoder_layers": d_layers,
                    "decoder_heads": d_heads,
                    "decoder_mlp": d_mlp,
                    "decoder_embedding": d_embedding,
                    "t": maes_dimensions[dims]["t"],
                    "x": maes_dimensions[dims]["x"],
                    "y": maes_dimensions[dims]["y"],
                    "z": maes_dimensions[dims]["z"],
                    "c": maes_dimensions[dims]["c"],
                    "pt": patches[dims]["t"],
                    "px": patches[dims]["x"],
                    "py": patches[dims]["y"],
                    "pz": patches[dims]["z"],
                    "pc": patches[dims]["c"],
                    "patches_per_volume": patches_per_volume,
                    "pixels_per_patch": pixels_per_patch,
                    "volumes_per_h100": volumes_per_h100,
                    "memory_per_volume": memory_per_volume,
                    "parameters": params,
                    "inference_gflops_per_volume": gflops,
                    "training_gflops_per_volume": 3 * gflops,
                    "gflops_per_patch": gflops_per_patch,
                    "model_inference_memory": model_inference_memory,
                    "model_training_memory": model_training_memory,
                    "inference_time_per_volume": inference_time_per_volume,
                    "training_time_per_volume": training_time_per_volume,
                    "mfu": mfu,
                }

    mae_scaling = pd.DataFrame.from_dict(mae_configs, orient='index')
    mae_scaling = mae_scaling.sort_values(['px', 'parameters', 'encoder_layers', 'encoder_heads'], ascending=[True, True, True, True])
    mae_scaling.to_csv(outdir / f"maes_ssl_{str(mfu).replace('.', 'p')}_mfu.csv")
    return mae_scaling


def scaling_mae_ft(
    ishape={'t': 16, 'z': 128, 'y': 128, 'x': 128, 'c': 3},
    dtype='float16',  # per channel
    outdir=Path("../scaling/data/maes/ft"),
    mask_ratio=0.75,
    only_2d=False,
    mfu=0.5,
    gpu="H200",
    tpatch=2,
):
    if only_2d:
        maes_dimensions = {
            "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
            "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
        }
    else:
        maes_dimensions = {
            "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
            "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
            "3D(g)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
            "3D(rgb)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
            "4D(g)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
            "4D(rgb)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']}
        }
        
    maes_encoders = {
        "S": {"layers": 12, "heads": 6, "embedding": 384, "mlp": 1536},
        "B": {"layers": 12, "heads": 12, "embedding": 768, "mlp": 3072},
        "L": {"layers": 24, "heads": 16, "embedding": 1024, "mlp": 4096},
        "H": {"layers": 32, "heads": 16, "embedding": 1280, "mlp": 5120},
        "2B": {"layers": 24, "heads": 32, "embedding": 2560, "mlp": 10240},
        "6B": {"layers": 32, "heads": 32, "embedding": 4096, "mlp": 16384},
        "g": {"layers": 40, "heads": 16, "embedding": 1408, "mlp": 6144},
        # "G": {"layers": 48, "heads": 16, "embedding": 1664, "mlp": 8192},
        "e": {"layers": 56, "heads": 16, "embedding": 1792, "mlp": 15360},
        "22B": {"layers": 48, "heads": 48, "embedding": 6144, "mlp": 24576},
    }
    maes_decoders = {
        "default": {"layers": 8, "heads": 16, "embedding": 512, "mlp": 2048},
    }

    mae_configs = {}
    for patch in [14, 16]:
        if only_2d:
            patches = {
                "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
                "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
            }
        else:
            patches = {
                "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
                "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
                "3D(g)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": 1},
                "3D(rgb)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": ishape['c']},
                "4D(g)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": 1},
                "4D(rgb)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": ishape['c']}
            }

        for dims in maes_dimensions.keys():

            volume_size = list(maes_dimensions[dims].values())
            patch_size = list(patches[dims].values())
            num_encoder_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size, mask_ratio=mask_ratio)
            num_decoder_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size, mask_ratio=0.0)

            memory_per_volume = profile.data_memory_footprint(
                volume_size=volume_size,
                batch_size=1,
                dtype=dtype,
            )

            for v in maes_encoders:
                logger.info(f"{dims} MAE {v}/{patch}")
                logger.info(f"patchify: {volume_size=}, {patch_size=} -> {num_encoder_tokens:,d} encoder tokens, {num_decoder_tokens:,d} decoder tokens")
            

                e_layers = maes_encoders[v]["layers"]
                e_heads = maes_encoders[v]["heads"]
                e_embedding = maes_encoders[v]["embedding"]
                e_mlp = maes_encoders[v]["mlp"]

                d_layers = maes_decoders["default"]["layers"]
                d_heads = maes_decoders["default"]["heads"]
                d_embedding = maes_decoders["default"]["embedding"]
                d_mlp = maes_decoders["default"]["mlp"]

                eparams = profile.encoder_transformer_params(
                    layers=e_layers,
                    embed_dim=e_embedding,
                    mlp_dim=e_mlp
                )
                dparams = profile.decoder_transformer_params(
                    layers=d_layers,
                    embed_dim=d_embedding,
                    mlp_dim=d_mlp
                )

                eflops = profile.encoder_transformer_flops(
                    num_tokens=num_encoder_tokens,
                    layers=e_layers,
                    embed_dim=e_embedding,
                    heads=e_heads,
                    mlp_dim=e_mlp
                )
                eflops_per_token = e_layers * profile.encoder_flops(1, e_embedding, e_heads, e_mlp)

                dflops = profile.decoder_transformer_flops(
                    num_tokens=num_decoder_tokens,
                    layers=d_layers,
                    embed_dim=d_embedding,
                    heads=d_heads,
                    mlp_dim=d_mlp
                )
                dflops_per_token = d_layers * profile.decoder_flops(1, d_embedding, d_heads, d_mlp)

                params = eparams + dparams

                encoder_inference_memory = profile.transformer_inference_memory_footprint(
                    params=eparams,
                    dtype=dtype
                )

                decoder_inference_memory = profile.transformer_inference_memory_footprint(
                    params=dparams,
                    dtype=dtype
                )

                decoder_training_memory = profile.transformer_training_memory_footprint(
                    params=dparams,
                    dtype=dtype
                )

                model_inference_memory = encoder_inference_memory + decoder_inference_memory

                # encoder weights are frozen during training
                model_training_memory = encoder_inference_memory + decoder_training_memory

                encoder_inference_time_per_volume = profile.compute_time(
                    flops=eflops,
                    gpu=gpu,
                    unit="seconds",
                    mfu=mfu
                )

                decoder_inference_time_per_volume = profile.compute_time(
                    flops=dflops,
                    gpu=gpu,
                    unit="seconds",
                    mfu=mfu
                )

                inference_time_per_volume = encoder_inference_time_per_volume + decoder_inference_time_per_volume

                decoder_training_time_per_volume = profile.compute_time(
                    flops=3 * dflops,
                    gpu=gpu,
                    unit="seconds",
                    mfu=mfu
                )

                # encoder weights are frozen during training
                training_time_per_volume = encoder_inference_time_per_volume + decoder_training_time_per_volume

                inference_flops = eflops + dflops
                training_flops = eflops + (3 * dflops) # encoder weights are frozen during training

                inference_gflops = np.round(inference_flops / 1e9, 3)
                training_gflops = np.round(training_flops / 1e9, 3)

                flops_per_patch = eflops_per_token + dflops_per_token
                gflops_per_patch = np.round(flops_per_patch / 1e9, 3)

                patches_per_volume = np.prod([s // p for s, p in zip(volume_size, patch_size)])
                pixels_per_patch = np.prod(patch_size)
                volumes_per_h100 = 80 // memory_per_volume

                mae_configs[f"{dims} MAE {v}/{patch}"] = {
                    "data": dims,
                    "class": f"{v}/{patch}",
                    "transformer": "autoencoder",
                    "encoder_layers": e_layers,
                    "encoder_heads": e_heads,
                    "encoder_mlp": e_mlp,
                    "encoder_embedding": e_embedding,
                    "decoder_layers": d_layers,
                    "decoder_heads": d_heads,
                    "decoder_mlp": d_mlp,
                    "decoder_embedding": d_embedding,
                    "t": maes_dimensions[dims]["t"],
                    "x": maes_dimensions[dims]["x"],
                    "y": maes_dimensions[dims]["y"],
                    "z": maes_dimensions[dims]["z"],
                    "c": maes_dimensions[dims]["c"],
                    "pt": patches[dims]["t"],
                    "px": patches[dims]["x"],
                    "py": patches[dims]["y"],
                    "pz": patches[dims]["z"],
                    "pc": patches[dims]["c"],
                    "patches_per_volume": patches_per_volume,
                    "pixels_per_patch": pixels_per_patch,
                    "volumes_per_h100": volumes_per_h100,
                    "memory_per_volume": memory_per_volume,
                    "parameters": params,
                    "inference_gflops_per_volume": inference_gflops,
                    "training_gflops_per_volume": training_gflops,
                    "gflops_per_patch": gflops_per_patch,
                    "model_inference_memory": model_inference_memory,
                    "model_training_memory": model_training_memory,
                    "inference_time_per_volume": inference_time_per_volume,
                    "training_time_per_volume": training_time_per_volume,
                    "mfu": mfu,
                }

    mae_scaling = pd.DataFrame.from_dict(mae_configs, orient='index')
    mae_scaling = mae_scaling.sort_values(['px', 'parameters', 'encoder_layers', 'encoder_heads'], ascending=[True, True, True, True])
    mae_scaling.to_csv(outdir / f"maes_ft_{str(mfu).replace('.', 'p')}_mfu.csv")
    return mae_scaling


# JEPA presets from the parked CONFIGS table in models/meta_arch/jepa.py
# (predictor mlp = predictor embedding * mlp_ratio)
JEPA_CONFIGS = {
    "S": {
        "encoder": {"layers": 12, "heads": 6, "embedding": 384, "mlp": 1536},
        "predictor": {"layers": 6, "heads": 6, "embedding": 192, "mlp": 768},
    },
    "B": {
        "encoder": {"layers": 12, "heads": 12, "embedding": 768, "mlp": 3072},
        "predictor": {"layers": 12, "heads": 12, "embedding": 384, "mlp": 1536},
    },
    "L": {
        "encoder": {"layers": 24, "heads": 16, "embedding": 1024, "mlp": 4096},
        "predictor": {"layers": 12, "heads": 12, "embedding": 384, "mlp": 1536},
    },
    "H": {
        "encoder": {"layers": 32, "heads": 16, "embedding": 1280, "mlp": 5120},
        "predictor": {"layers": 12, "heads": 12, "embedding": 384, "mlp": 1536},
    },
    "2B": {
        "encoder": {"layers": 24, "heads": 32, "embedding": 2560, "mlp": 10240},
        "predictor": {"layers": 8, "heads": 8, "embedding": 512, "mlp": 2048},
    },
    "6B": {
        "encoder": {"layers": 32, "heads": 32, "embedding": 4096, "mlp": 16384},
        "predictor": {"layers": 8, "heads": 8, "embedding": 512, "mlp": 2048},
    },
    "g": {
        "encoder": {"layers": 40, "heads": 16, "embedding": 1408, "mlp": 6144},
        "predictor": {"layers": 12, "heads": 12, "embedding": 512, "mlp": 2234},
    },
    "G": {
        "encoder": {"layers": 48, "heads": 16, "embedding": 1664, "mlp": 8192},
        "predictor": {"layers": 16, "heads": 16, "embedding": 1024, "mlp": 5041},
    },
    "e": {
        "encoder": {"layers": 56, "heads": 16, "embedding": 1792, "mlp": 15360},
        "predictor": {"layers": 16, "heads": 16, "embedding": 1024, "mlp": 8777},
    },
}

# mean fraction of patches kept as context by the blocked MaskGenerator (2 blocks), see measure_masks.py
JEPA_CONTEXT_FRACTION = {"2D": 0.138, "3D": 0.278, "4D": 0.474}

# LeJEPA (Balestriero & LeCun 2025, arXiv:2511.08544) defaults
LEJEPA_GLOBAL_VIEWS = 2  # V_g (paper Table 1b)
LEJEPA_LOCAL_VIEWS = 6  # V_l (V = V_g + V_l = 8)
LEJEPA_LOCAL_SCALE = 0.5  # local-crop size relative to the global crop, per spatial dim
LEJEPA_NUM_SLICES = 256  # SIGReg random projections (Algorithm 1)

# LeVJEPA (Kuhn et al. 2026, arXiv:2608.27395) defaults
LEVJEPA_GLOBAL_VIEWS = 1
LEVJEPA_LOCAL_VIEWS = 4
LEVJEPA_LOCAL_SCALE = 0.5  # the paper uses 96/224 ~= 0.43 on images
LEVJEPA_DROP_RATIO = 0.95  # uniform random token drop per view (rho)
LEVJEPA_NUM_SLICES = 1024  # SIGReg random projections (Appendix A)


def get_dimensions(ishape, patch, tpatch):
    dimensions = {
        "2D(g)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": 1},
        "2D(rgb)": {"t": 1, "z": 1, "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
        "3D(g)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
        "3D(rgb)": {"t": 1, "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']},
        "4D(g)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": 1},
        "4D(rgb)": {"t": ishape['t'], "z": ishape['z'], "y": ishape['y'], "x": ishape['x'], "c": ishape['c']}
    }
    patches = {
        "2D(g)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": 1},
        "2D(rgb)": {"t": 1, "z": 1, "y": patch, "x": patch, "c": ishape['c']},
        "3D(g)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": 1},
        "3D(rgb)": {"t": 1, "z": patch, "y": patch, "x": patch, "c": ishape['c']},
        "4D(g)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": 1},
        "4D(rgb)": {"t": tpatch, "z": patch, "y": patch, "x": patch, "c": ishape['c']}
    }
    return dimensions, patches


def local_crop(volume_size, patch_size, scale):
    """ Shrink the spatial dims (z, y, x) of a [t, z, y, x, c] volume by `scale`, snapped to whole patches """
    crop = list(volume_size)
    for i in (1, 2, 3):
        if volume_size[i] > 1:
            crop[i] = max(patch_size[i], int(round(volume_size[i] * scale / patch_size[i])) * patch_size[i])
    return crop


def transformer_flops(num_tokens, config, causal_frac=1.0):
    return profile.encoder_transformer_flops(
        num_tokens=num_tokens,
        layers=config["layers"],
        embed_dim=config["embedding"],
        heads=config["heads"],
        mlp_dim=config["mlp"],
        causal_frac=causal_frac,
    )


def transformer_params(config):
    return profile.encoder_transformer_params(
        layers=config["layers"],
        embed_dim=config["embedding"],
        mlp_dim=config["mlp"]
    )


def scaling_jepa(
    ishape={'t': 16, 'z': 128, 'y': 256, 'x': 256, 'c': 2},
    dtype='float16',
    outdir=Path("../scaling/data/jepas/ssl"),
    mode="ssl",
    mfu=0.5,
    gpu="H200",
    tpatch=4,
):
    """ Context encoder + predictor + EMA target encoder

        ssl: training FLOPs = 3 * (E(context) + P(all)) + E(all)  (no gradients through the target encoder)
        ft: training FLOPs = E(all) + 3 * P(all)  (frozen encoder, trainable predictor as the task head)
    """
    assert mode in ("ssl", "ft")
    jepa_configs = {}

    for patch in [14, 16]:
        dimensions, patches = get_dimensions(ishape, patch, tpatch)

        for dims in dimensions.keys():
            volume_size = list(dimensions[dims].values())
            patch_size = list(patches[dims].values())

            num_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size)
            num_context_tokens = round(num_tokens * JEPA_CONTEXT_FRACTION[dims[:2]])
            memory_per_volume = profile.data_memory_footprint(
                volume_size=volume_size,
                batch_size=1,
                dtype=dtype,
            )

            for v in JEPA_CONFIGS:
                logger.info(f"{dims} JEPA {v}/{patch}")
                encoder = JEPA_CONFIGS[v]["encoder"]
                predictor = JEPA_CONFIGS[v]["predictor"]

                eparams = transformer_params(encoder)
                pparams = transformer_params(predictor)
                params = eparams + pparams

                eflops_context = transformer_flops(num_context_tokens, encoder)
                eflops = transformer_flops(num_tokens, encoder)
                pflops = transformer_flops(num_tokens, predictor)

                if mode == "ssl":
                    training_flops = 3 * (eflops_context + pflops) + eflops
                    model_training_memory = profile.transformer_training_memory_footprint(params=params, dtype=dtype) \
                        + profile.transformer_inference_memory_footprint(params=eparams, dtype=dtype)
                else:
                    training_flops = eflops + 3 * pflops
                    model_training_memory = profile.transformer_inference_memory_footprint(params=eparams, dtype=dtype) \
                        + profile.transformer_training_memory_footprint(params=pparams, dtype=dtype)

                inference_flops = eflops + pflops
                model_inference_memory = profile.transformer_inference_memory_footprint(params=params, dtype=dtype)

                jepa_configs[f"{dims} JEPA {v}/{patch}"] = {
                    "data": dims,
                    "class": f"{v}/{patch}",
                    "transformer": "jepa",
                    "encoder_layers": encoder["layers"],
                    "encoder_heads": encoder["heads"],
                    "encoder_mlp": encoder["mlp"],
                    "encoder_embedding": encoder["embedding"],
                    "predictor_layers": predictor["layers"],
                    "predictor_heads": predictor["heads"],
                    "predictor_mlp": predictor["mlp"],
                    "predictor_embedding": predictor["embedding"],
                    "t": dimensions[dims]["t"],
                    "x": dimensions[dims]["x"],
                    "y": dimensions[dims]["y"],
                    "z": dimensions[dims]["z"],
                    "c": dimensions[dims]["c"],
                    "pt": patches[dims]["t"],
                    "px": patches[dims]["x"],
                    "py": patches[dims]["y"],
                    "pz": patches[dims]["z"],
                    "pc": patches[dims]["c"],
                    "patches_per_volume": num_tokens,
                    "context_patches": num_context_tokens,
                    "memory_per_volume": memory_per_volume,
                    "parameters": params,
                    "inference_gflops_per_volume": np.round(inference_flops / 1e9, 3),
                    "training_gflops_per_volume": np.round(training_flops / 1e9, 3),
                    "model_inference_memory": model_inference_memory,
                    "model_training_memory": model_training_memory,
                    "inference_time_per_volume": profile.compute_time(flops=inference_flops, gpu=gpu, unit="seconds", mfu=mfu),
                    "training_time_per_volume": profile.compute_time(flops=training_flops, gpu=gpu, unit="seconds", mfu=mfu),
                    "mfu": mfu,
                }

    jepa_scaling = pd.DataFrame.from_dict(jepa_configs, orient='index')
    jepa_scaling = jepa_scaling.sort_values(['px', 'parameters', 'encoder_layers', 'encoder_heads'], ascending=[True, True, True, True])
    jepa_scaling.to_csv(outdir / f"jepas_{mode}_{str(mfu).replace('.', 'p')}_mfu.csv")
    return jepa_scaling


def scaling_lejepa(
    ishape={'t': 16, 'z': 128, 'y': 256, 'x': 256, 'c': 2},
    dtype='float16',
    outdir=Path("../scaling/data/lejepas"),
    variant="shared",
    mfu=0.5,
    gpu="H200",
    tpatch=4,
    vg=LEJEPA_GLOBAL_VIEWS,
    vl=LEJEPA_LOCAL_VIEWS,
    local_scale=LEJEPA_LOCAL_SCALE,
    num_slices=LEJEPA_NUM_SLICES,
):
    """ LeJEPA encoder training subtotal: a single shared encoder over V_g global and V_l local views
        (no predictor, no EMA target encoder, no stop-gradient)

        paper: Algorithm 2 encodes the global views twice (target centroid + prediction),
               forward = 2 * V_g * E(global) + V_l * E(local)
        shared: one pass over all views, forward = V_g * E(global) + V_l * E(local)
        local: local views only (V_g = 0), a cost reference rather than an equivalent objective

        training FLOPs = 3 * forward + full-view patch embedding (forward + weight gradient, no input gradient).
        Projector, SIGReg/invariance losses and class tokens are excluded; num_slices is recipe metadata only.
    """
    assert variant in ("paper", "shared", "local")
    if variant == "local":
        vg = 0

    global_passes = 2 * vg if variant == "paper" else vg
    lejepa_configs = {}

    for patch in [14, 16]:
        dimensions, patches = get_dimensions(ishape, patch, tpatch)

        for dims in dimensions.keys():
            volume_size = list(dimensions[dims].values())
            patch_size = list(patches[dims].values())
            local_size = local_crop(volume_size, patch_size, scale=local_scale)

            num_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size)
            num_local_tokens = profile.patchify(volume_size=local_size, patch_size=patch_size)
            memory_per_volume = profile.data_memory_footprint(
                volume_size=volume_size,
                batch_size=1,
                dtype=dtype,
            )

            for v in JEPA_CONFIGS:
                logger.info(f"{dims} LeJEPA {v}/{patch}")
                encoder = JEPA_CONFIGS[v]["encoder"]
                params = transformer_params(encoder)

                eflops = transformer_flops(num_tokens, encoder)
                eflops_local = transformer_flops(num_local_tokens, encoder)
                forward_flops = global_passes * eflops + vl * eflops_local

                patch_flops = profile.patch_embedding_flops(num_tokens, patch_size, encoder["embedding"])
                patch_training_flops = global_passes * profile.patch_embedding_flops(num_tokens, patch_size, encoder["embedding"], training=True) \
                    + vl * profile.patch_embedding_flops(num_local_tokens, patch_size, encoder["embedding"], training=True)

                training_flops = 3 * forward_flops + patch_training_flops
                inference_flops = eflops + patch_flops

                lejepa_configs[f"{dims} LeJEPA {v}/{patch}"] = {
                    "data": dims,
                    "class": f"{v}/{patch}",
                    "transformer": f"lejepa_{variant}",
                    "encoder_layers": encoder["layers"],
                    "encoder_heads": encoder["heads"],
                    "encoder_mlp": encoder["mlp"],
                    "encoder_embedding": encoder["embedding"],
                    "predictor_layers": 0,
                    "predictor_heads": 0,
                    "predictor_mlp": 0,
                    "predictor_embedding": 0,
                    "t": dimensions[dims]["t"],
                    "x": dimensions[dims]["x"],
                    "y": dimensions[dims]["y"],
                    "z": dimensions[dims]["z"],
                    "c": dimensions[dims]["c"],
                    "pt": patches[dims]["t"],
                    "px": patches[dims]["x"],
                    "py": patches[dims]["y"],
                    "pz": patches[dims]["z"],
                    "pc": patches[dims]["c"],
                    "patches_per_volume": num_tokens,
                    "context_patches": num_local_tokens,
                    "global_views": vg,
                    "local_views": vl,
                    "num_slices": num_slices,
                    "variant": variant,
                    "training_block_gflops": 3 * forward_flops / 1e9,
                    "training_patch_embedding_gflops": patch_training_flops / 1e9,
                    "cost_scope": "encoder subtotal; projector, loss and class-token overhead excluded",
                    "memory_per_volume": memory_per_volume,
                    "parameters": params,
                    "inference_gflops_per_volume": np.round(inference_flops / 1e9, 3),
                    "training_gflops_per_volume": np.round(training_flops / 1e9, 3),
                    "model_inference_memory": profile.transformer_inference_memory_footprint(params=params, dtype=dtype),
                    "model_training_memory": profile.transformer_training_memory_footprint(params=params, dtype=dtype),
                    "inference_time_per_volume": profile.compute_time(flops=inference_flops, gpu=gpu, unit="seconds", mfu=mfu),
                    "training_time_per_volume": profile.compute_time(flops=training_flops, gpu=gpu, unit="seconds", mfu=mfu),
                    "mfu": mfu,
                }

    lejepa_scaling = pd.DataFrame.from_dict(lejepa_configs, orient='index')
    lejepa_scaling = lejepa_scaling.sort_values(['px', 'parameters', 'encoder_layers', 'encoder_heads'], ascending=[True, True, True, True])
    lejepa_scaling.to_csv(outdir / f"lejepas_{variant}_{str(mfu).replace('.', 'p')}_mfu.csv")
    return lejepa_scaling


def scaling_levjepa(
    ishape={'t': 16, 'z': 128, 'y': 256, 'x': 256, 'c': 2},
    dtype='float16',
    outdir=Path("../scaling/data/levjepas"),
    mfu=0.5,
    gpu="H200",
    tpatch=4,
    vg=LEVJEPA_GLOBAL_VIEWS,
    vl=LEVJEPA_LOCAL_VIEWS,
    local_scale=LEVJEPA_LOCAL_SCALE,
    drop=LEVJEPA_DROP_RATIO,
    num_slices=LEVJEPA_NUM_SLICES,
    causal=True,
):
    """ LeVJEPA encoder training subtotal: LeJEPA on video with token dropping and block-causal attention

        A single shared encoder encodes 1 global + V_l local views once each (no predictor, no target encoder).
        A fraction `drop` of every view's tokens is dropped after patch embedding, so each pass sees (1 - drop) * N tokens.
        Block-causal attention (bidirectional within a frame, causal across frames) scales the quadratic
        attention term by (F + 1) / 2F for F = t / pt temporal slots (no change for 2D/3D, where F = 1).

        training FLOPs = 3 * (V_g * E(global kept) + V_l * E(local kept)) + full-view patch embedding
        (forward + weight gradient, no input gradient). Projector, SIGReg loss and class tokens are excluded;
        num_slices is recipe metadata only. `training_gflops_bidirectional` is the same cost with full attention.
    """
    levjepa_configs = {}

    for patch in [14, 16]:
        dimensions, patches = get_dimensions(ishape, patch, tpatch)

        for dims in dimensions.keys():
            volume_size = list(dimensions[dims].values())
            patch_size = list(patches[dims].values())
            local_size = local_crop(volume_size, patch_size, scale=local_scale)

            num_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size)
            num_kept_tokens = profile.patchify(volume_size=volume_size, patch_size=patch_size, mask_ratio=drop)
            num_local_tokens = profile.patchify(volume_size=local_size, patch_size=patch_size)
            num_kept_local_tokens = profile.patchify(volume_size=local_size, patch_size=patch_size, mask_ratio=drop)

            frames = volume_size[0] // patch_size[0]
            causal_frac = (frames + 1) / (2 * frames) if causal and frames > 1 else 1.0
            memory_per_volume = profile.data_memory_footprint(
                volume_size=volume_size,
                batch_size=1,
                dtype=dtype,
            )

            for v in JEPA_CONFIGS:
                logger.info(f"{dims} LeVJEPA {v}/{patch}")
                encoder = JEPA_CONFIGS[v]["encoder"]
                params = transformer_params(encoder)

                block_training_flops = 3 * (
                    vg * transformer_flops(num_kept_tokens, encoder, causal_frac=causal_frac)
                    + vl * transformer_flops(num_kept_local_tokens, encoder, causal_frac=causal_frac)
                )
                bidirectional_block_training_flops = 3 * (
                    vg * transformer_flops(num_kept_tokens, encoder)
                    + vl * transformer_flops(num_kept_local_tokens, encoder)
                )
                patch_training_flops = vg * profile.patch_embedding_flops(num_tokens, patch_size, encoder["embedding"], training=True) \
                    + vl * profile.patch_embedding_flops(num_local_tokens, patch_size, encoder["embedding"], training=True)

                training_flops = block_training_flops + patch_training_flops
                bidirectional_training_flops = bidirectional_block_training_flops + patch_training_flops

                # the deployed encoder sees the full view
                inference_flops = profile.patch_embedding_flops(num_tokens, patch_size, encoder["embedding"]) \
                    + transformer_flops(num_tokens, encoder, causal_frac=causal_frac)

                levjepa_configs[f"{dims} LeVJEPA {v}/{patch}"] = {
                    "data": dims,
                    "class": f"{v}/{patch}",
                    "transformer": "levjepa",
                    "encoder_layers": encoder["layers"],
                    "encoder_heads": encoder["heads"],
                    "encoder_mlp": encoder["mlp"],
                    "encoder_embedding": encoder["embedding"],
                    "predictor_layers": 0,
                    "predictor_heads": 0,
                    "predictor_mlp": 0,
                    "predictor_embedding": 0,
                    "t": dimensions[dims]["t"],
                    "x": dimensions[dims]["x"],
                    "y": dimensions[dims]["y"],
                    "z": dimensions[dims]["z"],
                    "c": dimensions[dims]["c"],
                    "pt": patches[dims]["t"],
                    "px": patches[dims]["x"],
                    "py": patches[dims]["y"],
                    "pz": patches[dims]["z"],
                    "pc": patches[dims]["c"],
                    "patches_per_volume": num_tokens,
                    "context_patches": num_kept_tokens,
                    "full_local_patches": num_local_tokens,
                    "training_block_gflops": block_training_flops / 1e9,
                    "training_patch_embedding_gflops": patch_training_flops / 1e9,
                    "cost_scope": "encoder subtotal; projector, loss and class-token overhead excluded",
                    "retained_global": num_kept_tokens,
                    "retained_local": num_kept_local_tokens,
                    "global_views": vg,
                    "local_views": vl,
                    "drop_ratio": drop,
                    "num_slices": num_slices,
                    "frames": frames,
                    "causal_frac": np.round(causal_frac, 4),
                    "memory_per_volume": memory_per_volume,
                    "parameters": params,
                    "inference_gflops_per_volume": np.round(inference_flops / 1e9, 3),
                    "training_gflops_per_volume": np.round(training_flops / 1e9, 3),
                    "training_gflops_bidirectional": np.round(bidirectional_training_flops / 1e9, 3),
                    "model_inference_memory": profile.transformer_inference_memory_footprint(params=params, dtype=dtype),
                    "model_training_memory": profile.transformer_training_memory_footprint(params=params, dtype=dtype),
                    "inference_time_per_volume": profile.compute_time(flops=inference_flops, gpu=gpu, unit="seconds", mfu=mfu),
                    "training_time_per_volume": profile.compute_time(flops=training_flops, gpu=gpu, unit="seconds", mfu=mfu),
                    "mfu": mfu,
                }

    levjepa_scaling = pd.DataFrame.from_dict(levjepa_configs, orient='index')
    levjepa_scaling = levjepa_scaling.sort_values(['px', 'parameters', 'encoder_layers', 'encoder_heads'], ascending=[True, True, True, True])
    levjepa_scaling.to_csv(outdir / f"levjepas_{str(mfu).replace('.', 'p')}_mfu.csv")
    return levjepa_scaling


def main(args=None):

    timeit = time.time()
    args = parse_args(args)
    logger.info(args)

    args.outdir = args.outdir / args.arch / f"size-{args.ishape}" / f"patch-{args.ipatch}"
    args.outdir.mkdir(parents=True, exist_ok=True)


    args.ishape = {
        o: int(i) for o, i in zip(args.order.split('-'), args.ishape.split('-'))
    } if isinstance(args.ishape, str) else args.ishape

    args.ipatch = {
        o: int(i) for o, i in zip(args.order.split('-'), args.ipatch.split('-'))
    } if isinstance(args.ipatch, str) else args.ipatch


    if args.arch == "powerlaw":
        vis.plot_powerlaw(args.outdir)
    elif args.arch == "gpt_vit":
        vis.plot_gpt_vit(args.outdir)
    elif args.arch == "published_models":
        models = {
            "ViT":{
                "S": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "ImageNet-21K",
                    "dataset_size": 14197122,
                    "epochs": 7,
                    "steps": 14197122 * 7 / 4096,
                    "batch_size": 4096
                },
                "B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "ImageNet-21K",
                    "dataset_size": 14197122,
                    "epochs": 7,
                    "steps": 14197122 * 7 / 4096,
                    "batch_size": 4096
                },
                "L": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "JFT-300M",
                    "dataset_size": 303000000,
                    "epochs": 14,
                    "steps": 1000000,
                    "batch_size": 4096
                },
                "H": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "JFT-300M",
                    "dataset_size": 303000000,
                    "epochs": 14,
                    "steps": 1000000,
                    "batch_size": 4096
                },
                "g": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "JFT-1B",
                    "dataset_size": 3000000000,
                    "epochs": 4000000 * 4096 / 3000000000,
                    "steps": 4000000,
                    "batch_size": 4096
                },
                # "G": {
                #     "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                #     "dataset": "JFT-3B",
                #     "dataset_size": 3000000000,
                #     "epochs": 5000000 * 4096 / 3000000000,
                #     "steps": 5000000,
                #     "batch_size": 4096
                # },
                "e": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "JFT-3B",
                    "dataset_size": 3000000000,
                    "epochs": 1000000 * 16384 / 3000000000,
                    "steps": 1000000,
                    "batch_size": 16384
                },
                "22B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "JFT-4B",
                    "dataset_size": 4000000000,
                    "epochs": 177000 * 65000 / 4000000000,
                    "steps": 177000,
                    "batch_size": 65000
                },
            },
            "MAE-SSL":{
                "S": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 1600,
                    "steps": 1281167 * 1600 / 4096,
                    "batch_size": 4096,
                    "mask_ratio": 0.75
                },
                "B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 1600,
                    "steps": 1281167 * 1600 / 4096,
                    "batch_size": 4096,
                    "mask_ratio": 0.75
                },
                "L": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 1600,
                    "steps": 1281167 * 1600 / 4096,
                    "batch_size": 4096,
                    "mask_ratio": 0.75
                },
                "H": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "Instagram-3B",
                    "dataset_size": 3000000000,
                    "epochs": 1,
                    "steps": 3000000000 * 1 / 4096,
                    "batch_size": 4096,
                    "mask_ratio": 0.75
                },
                "2B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "Instagram-3B",
                    "dataset_size": 3000000000,
                    "epochs": 4,
                    "steps": 3000000000 * 4 / 4096,
                    "batch_size": 4096,
                    "mask_ratio": 0.75
                },
                "6B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 224, 'x': 224, 'c': 3},
                    "dataset": "Instagram-3B",
                    "dataset_size": 3000000000,
                    "epochs": 4,
                    "steps": 3000000000 * 4 / 4096,
                    "batch_size": 4096,
                    "mask_ratio": 0.75
                },
            },
            "MAE-FT": {
                "S": {
                    "ishape": {'t': 1, 'z': 1, 'y': 518, 'x': 518, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 50,
                    "steps": 1281167 * 50 / 1024,
                    "batch_size": 1024
                },
                "B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 518, 'x': 518, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 50,
                    "steps": 1281167 * 50 / 1024,
                    "batch_size": 1024
                },
                "L": {
                    "ishape": {'t': 1, 'z': 1, 'y': 518, 'x': 518, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 50,
                    "steps": 1281167 * 50 / 1024,
                    "batch_size": 1024
                },
                "H": {
                    "ishape": {'t': 1, 'z': 1, 'y': 518, 'x': 518, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 50,
                    "steps": 1281167 * 50 / 1024,
                    "batch_size": 1024
                },
                "2B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 518, 'x': 518, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 50,
                    "steps": 1281167 * 50 / 1024,
                    "batch_size": 1024
                },
                "6B": {
                    "ishape": {'t': 1, 'z': 1, 'y': 518, 'x': 518, 'c': 3},
                    "dataset": "ImageNet-1K",
                    "dataset_size": 1281167,
                    "epochs": 50,
                    "steps": 1281167 * 50 / 1024,
                    "batch_size": 1024
                },
            }
        }

        for m in models.keys():
            out = args.outdir / m
            out.mkdir(parents=True, exist_ok=True)

            dataframes = []
            for mfu in [.1, .3, .6]:
                if m == "ViT":
                    df = scaling_vit(
                        ishape=models[m]['S']['ishape'],
                        dtype=args.dtype,
                        outdir=out,
                        only_2d=True,
                        mfu=mfu
                    )
                elif m == "MAE-SSL":
                    df = scaling_mae_ssl(
                        ishape=models[m]['S']['ishape'],
                        dtype=args.dtype,
                        outdir=out,
                        mask_ratio=models[m]['S']['mask_ratio'],
                        only_2d=True,
                        mfu=mfu
                    )

                elif m == "MAE-FT":
                    df = scaling_mae_ft(
                        ishape=models[m]['S']['ishape'],
                        dtype=args.dtype,
                        outdir=out,
                        only_2d=True,
                        mfu=mfu
                    )
                dataframes.append(df)

            df = pd.concat(dataframes)
            df = df.loc[df['data'].str.match(r'2D\(rgb\)')]
            
            for p in [14, 16]:
                for v, d in models[m].items():
                    idx = df.loc[df['class'].str.match(f"{v}/{p}")].index
                    for col, val in d.items():
                        if col == "ishape":
                            for dim, size in val.items():
                                df.loc[idx, dim] = size
                        else:
                            if col not in df.columns:
                                df[col] = pd.Series(np.nan, index=df.index, dtype=object)
                            df.loc[idx, col] = val

            df.to_csv(out / f"published_models_{str(mfu).replace('.', 'p')}_mfu.csv")

            vis.plot_published_models(
                df,
                outdir=out,
                models=models[m],
                cost_h100_per_hr=args.cost_h100_per_hr,
            )

    else:
        summary = args.outdir / "summary"
        summary.mkdir(parents=True, exist_ok=True)

        dataframes = []
        for mfu in [.1, .3, .6]:
            
            if args.arch == "vit":
                df = scaling_vit(ishape=args.ishape, dtype=args.dtype, outdir=args.outdir, mfu=mfu, gpu=args.gpu, tpatch=args.ipatch["t"])
                training_paradigm = "Supervised training"
            elif args.arch == "mae_ssl":
                df = scaling_mae_ssl(ishape=args.ishape, dtype=args.dtype, outdir=args.outdir, mask_ratio=args.mask_ratio, mfu=mfu, gpu=args.gpu, tpatch=args.ipatch["t"])
                training_paradigm = "Self-supervised pretraining"
            elif args.arch == "mae_ft":
                df = scaling_mae_ft(ishape=args.ishape, dtype=args.dtype, outdir=args.outdir, mask_ratio=args.mask_ratio, mfu=mfu, gpu=args.gpu, tpatch=args.ipatch["t"])
                training_paradigm = "Supervised finetuning"
            elif args.arch == "transformer":
                df = scaling_transformer(ishape=args.ishape, dtype=args.dtype, outdir=args.outdir, mfu=mfu, gpu=args.gpu, tpatch=args.ipatch["t"])
                training_paradigm = "Supervised training"
            elif args.arch in ("jepa_ssl", "jepa_ft"):
                mode = args.arch.split("_")[1]
                df = scaling_jepa(ishape=args.ishape, dtype=args.dtype, outdir=args.outdir, mode=mode, mfu=mfu, gpu=args.gpu, tpatch=args.ipatch["t"])
                training_paradigm = "Self-supervised pretraining" if mode == "ssl" else "Supervised finetuning"
            elif args.arch in ("lejepa_paper", "lejepa_shared", "lejepa_local"):
                df = scaling_lejepa(ishape=args.ishape, dtype=args.dtype, outdir=args.outdir, variant=args.arch.split("_")[1], mfu=mfu, gpu=args.gpu, tpatch=args.ipatch["t"])
                training_paradigm = "Self-supervised pretraining"
            elif args.arch == "levjepa":
                df = scaling_levjepa(ishape=args.ishape, dtype=args.dtype, outdir=args.outdir, mfu=mfu, gpu=args.gpu, tpatch=args.ipatch["t"])
                training_paradigm = "Self-supervised pretraining"
            dataframes.append(df)

        df = pd.concat(dataframes)
        if args.arch in ("mae_ssl", "mae_ft"):
            df = df[~df["class"].str.startswith("22B/")]  # the MAE figures stop at 6B; the ViT figure keeps 22B
            
        df["number_h100_for_batch"] = np.ceil(df["model_training_memory"] + (df["memory_per_volume"] * args.batch_size) / 80)
        df["cost_h100_for_batch"] = df["number_h100_for_batch"] * 37500
        df["training_gpu_hours_per_step"] = args.batch_size * df["training_time_per_volume"] / 3600
        df["training_tflops_per_volume"] = df["training_gflops_per_volume"] / 1000

        for epoch in [1, 100]:
            for dataset_size in [100000, 1000000, 1281167, 14197122, 10000000, 100000000, 303000000, 1000000000]:
                e = "" if epoch == 1 else f"{epoch}_"
                df[f"training_gpu_days_per_{e}epoch_{dataset_size}"] = dataset_size * df["training_time_per_volume"] / 3600 / 24 * epoch
                df[f"multigpu_training_days_per_{e}epoch_{dataset_size}"] = df[f"training_gpu_days_per_epoch_{dataset_size}"] / df["number_h100_for_batch"] * epoch
                df[f"multigpu_256_training_days_per_{e}epoch_{dataset_size}"] = df[f"training_gpu_days_per_epoch_{dataset_size}"] / 256 * epoch
                df[f"training_gpu_cost_per_{e}epoch_{dataset_size}"] = df[f"training_gpu_days_per_epoch_{dataset_size}"] * 24 * args.cost_h100_per_hr * epoch
                df[f"training_tflops_per_{e}epoch_{dataset_size}"] = df[f"training_tflops_per_volume"] * dataset_size * epoch
                df[f"memory_per_{dataset_size}"] = df[f"memory_per_volume"] * dataset_size
                df[f"num_volumes"] = df[f"memory_per_volume"] * dataset_size

        for arch in df['transformer'].unique():
            data = df[df['transformer'] == arch]

            outdir = args.outdir / arch
            outdir.mkdir(parents=True, exist_ok=True)

            outdir_summary = summary / arch
            outdir_summary.mkdir(parents=True, exist_ok=True)

            vis.plot_data_parameter_scaling(
                data,
                outdir=outdir_summary,
                x="parameters",
                xlabel="Trainable parameters (excluding input and head layers)",
                y="number_h100_for_batch",
                ylabel=f"Minimum number of H100s needed for a batch ({args.batch_size})",
                ytwin1="cost_h100_for_batch",
                ytwinlabel1=f"Cost of H100s needed for a batch ({args.batch_size}, $37,500 each)",
                published_models_only=False,
                ylog=True,
                patch_size=args.ipatch["x"],
                cost_h100_per_hr=args.cost_h100_per_hr,
                rgb='rgb' if args.rgb else 'g',
                legend=[
                    'Data (x, y, z, t, c)',
                        f'({args.ishape["x"]}, {args.ishape["y"]}, {args.ishape["z"]}, {args.ishape["t"]}, {args.ishape["c"] if args.rgb else 1})',
                        f'({args.ishape["x"]}, {args.ishape["y"]}, {args.ishape["z"]}, 1, {args.ishape["c"] if args.rgb else 1})',
                        f'({args.ishape["x"]}, {args.ishape["y"]}, 1, 1, {args.ishape["c"] if args.rgb else 1})',
                    'Patch (x, y, z, t, c)',
                        f'({args.ipatch["x"]}, {args.ipatch["y"]}, {args.ipatch["z"]}, {args.ipatch["t"]}, {args.ipatch["c"] if args.rgb else 1})',
                    'Model FLOPs Utilization',
                        'MFU(0.1)',
                        'MFU(0.3)',
                        'MFU(0.6)',
                ],
                gpu=args.gpu,
            )

            for var in ['days', 'cost']:
                for epoch in [1, 100]:
                    e = "" if epoch == 1 else f"{epoch}_"
                    vis.plot_data_parameter_scaling(
                        data,
                        outdir=outdir_summary,
                        x="parameters",
                        xlabel="Trainable parameters (excluding input and head layers)",
                        y=f"training_gpu_{var}_per_{e}epoch_100000",
                        ylabel=f"{training_paradigm} {args.gpu} {var} per epoch" if epoch == 1 else f"{training_paradigm} {args.gpu} {var} for ({epoch}) epoch(s)",
                        yscalelabel="100K",
                        ytwin1=f"training_gpu_{var}_per_{e}epoch_1000000",
                        ytwinlabel1=f"1M",
                        ytwin2=f"training_gpu_{var}_per_{e}epoch_10000000",
                        ytwinlabel2=f"10M",
                        ytwin3=f"training_gpu_{var}_per_{e}epoch_100000000",
                        ytwinlabel3=f"100M",
                        published_models_only=False,
                        ylog=True,
                        patch_size=args.ipatch["x"],
                        rgb='rgb' if args.rgb else 'g',
                        legend=[
                            'Data (x, y, z, t, c)',
                                f'({args.ishape["x"]}, {args.ishape["y"]}, {args.ishape["z"]}, {args.ishape["t"]}, {args.ishape["c"] if args.rgb else 1})',
                                f'({args.ishape["x"]}, {args.ishape["y"]}, {args.ishape["z"]}, 1, {args.ishape["c"] if args.rgb else 1})',
                                f'({args.ishape["x"]}, {args.ishape["y"]}, 1, 1, {args.ishape["c"] if args.rgb else 1})',
                            'Patch (x, y, z, t, c)',
                                f'({args.ipatch["x"]}, {args.ipatch["y"]}, {args.ipatch["z"]}, {args.ipatch["t"]}, {args.ipatch["c"] if args.rgb else 1})',
                            'Model FLOPs Utilization',
                                'MFU(0.1)',
                                'MFU(0.3)',
                                'MFU(0.6)',
                        ],
                        gpu=args.gpu,
                    )

            # vis.plot_individual_parameters(
            #     data,
            #     batch_size=args.batch_size,
            #     outdir=outdir,
            #     cost_h100_per_hr=args.cost_h100_per_hr,
            #     rgb='rgb' if args.rgb else 'g',
            #     legend=[
            #         'Data (x, y, z, t, c)',
            #             f'({args.ishape["x"]}, {args.ishape["y"]}, {args.ishape["z"]}, {args.ishape["t"]}, {args.ishape["c"] if args.rgb else 1})',
            #             f'({args.ishape["x"]}, {args.ishape["y"]}, {args.ishape["z"]}, 1, {args.ishape["c"] if args.rgb else 1})',
            #             f'({args.ishape["x"]}, {args.ishape["y"]}, 1, 1, {3 if args.rgb else 1})',
            #         'Patch (x, y, z, t, c)',
            #             f'({args.ipatch["x"]}, {args.ipatch["y"]}, {args.ipatch["z"]}, {args.ipatch["t"]}, {args.ipatch["c"] if args.rgb else 1})',
            #         'Model FLOPs Utilization',
            #             'MFU(0.1)',
            #             'MFU(0.3)',
            #             'MFU(0.6)',
            #     ]
            # )

    logger.info(f"Total time elapsed: {time.time() - timeit:.2f} sec.")


if __name__ == "__main__":
    main()
