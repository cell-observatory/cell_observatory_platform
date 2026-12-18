"""Truthful backbone configuration.

Two jobs:

1. ``check_extra_kwargs``: a backbone constructor's ``**kwargs`` used to swallow
   every key it did not declare, so a typo or an option the model does not
   implement built the default model without a word. Each constructor now
   names the extra keys it tolerates (factory metadata and legacy config keys)
   and everything else raises.
2. ``summarize_*``: a resolved architecture summary read back from the BUILT
   modules (attention class, bias flags, q/k norm, LayerScale, MLP class and
   activation, hidden width, drop-path), so it reports what was constructed
   rather than echoing the config.
"""

import difflib
import logging
from typing import Any, Callable, Iterable, Mapping, Optional

import torch.nn as nn

from cell_observatory_platform.models.layers.layer_scale import LayerScale

logger = logging.getLogger(__name__)

# ViT encoder block options (models/layers/transformer.py). They apply to the
# ENCODER only; predictors/decoders keep the Transformer defaults below, which
# are also the legacy behaviour, so a config that omits them builds the same
# modules (and state_dict) as before.
ENCODER_BLOCK_DEFAULTS = {
    "qkv_bias": True,
    "qk_norm": False,
    "proj_bias": True,
    "ffn_bias": True,
    "layer_scale_init_values": None,
}

# Legacy handler: takes the value, returns a note to log (None: nothing to log)
# or raises when the value asks for behaviour the model does not implement.
LegacyHandler = Callable[[Any], Optional[str]]


def check_extra_kwargs(
    owner: str,
    extra: Mapping[str, Any],
    known: Iterable[str],
    tolerated: Mapping[str, LegacyHandler],
) -> None:
    """Raise for keys in ``extra`` that ``owner`` neither declares nor tolerates."""
    unknown = [k for k in extra if k not in tolerated]
    if unknown:
        candidates = sorted(set(known) | set(tolerated))
        hints = []
        for key in unknown:
            close = difflib.get_close_matches(str(key), candidates, n=1)
            hints.append(f"{key!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise ValueError(
            f"{owner}: unknown configuration key(s) {', '.join(hints)}. "
            "The model does not implement them; remove them or fix the spelling."
        )
    for key, value in extra.items():
        note = tolerated[key](value)
        if note:
            logger.info(f"{owner}: ignoring {key}={value!r}: {note}")


def inert(reason: str) -> LegacyHandler:
    """Tolerate a legacy key only while it is falsy (None/0/False): it never had an effect."""
    def handler(value):
        if value:
            raise ValueError(f"{reason}; got {value!r}. Remove the key or set it to null.")
        return reason
    return handler


def accepted(value) -> Optional[str]:
    """Factory metadata passed by a sibling constructor; nothing to log."""
    return None


def expect_equal(key: str, expected: Any, meaning: str, note: Optional[str] = None) -> LegacyHandler:
    """Tolerate a key that restates a value the model already fixes; raise when it disagrees."""
    def handler(value):
        if value is not None and value != expected:
            raise ValueError(f"{key}={value!r} disagrees with {meaning} ({expected!r}).")
        return note
    return handler


def legacy_rope_mixed(rope_pos_enc: bool, rope_type: str) -> LegacyHandler:
    """``rope_mixed`` predates ``rope_type`` and is read by no model."""
    def handler(value):
        if value and not (rope_pos_enc and rope_type == "mixed"):
            raise ValueError(
                f"rope_mixed=True has no effect: this model builds "
                f"rope_pos_enc={rope_pos_enc}, rope_type={rope_type!r}. "
                "Set rope_pos_enc: true and rope_type: mixed for mixed RoPE, "
                "or set rope_mixed: false."
            )
        return "superseded by rope_type"
    return handler


def legacy_meta_arch_keys(rope_pos_enc: bool, rope_type: str) -> dict:
    """Keys MAE/JEPA configs carry today that no MAE/JEPA code reads."""
    return {
        "rope_mixed": legacy_rope_mixed(rope_pos_enc, rope_type),
        "out_layers": inert("out_layers is not used by MAE/JEPA pretraining (only by backbone wrappers)"),
        "hiera_checkpoint_first_n_blocks": inert(
            "hiera_checkpoint_first_n_blocks is not implemented; configure activation "
            "checkpointing under optimizations.activation_checkpoint"
        ),
    }


ENCODER_ONLY_NOTE = (
    "qkv_bias, qk_norm, proj_bias, ffn_bias and layer_scale_init_values configure the ViT "
    "encoder only; the predictor is built with the Transformer defaults. The Hiera encoder "
    "ignores the shared act_layer/mlp_layer/mlp_ratio and uses hiera_act_layer/hiera_mlp_ratio "
    "(default GELU, 4.0)."
)


def check_hiera_block_options(owner: str, backbone_type: str, act_layer, mlp_ratio) -> dict:
    """Explicit Hiera encoder MLP overrides -> MaskedHieraEncoder kwargs ({} keeps legacy blocks)."""
    options = {k: v for k, v in dict(act_layer=act_layer, mlp_ratio=mlp_ratio).items() if v is not None}
    if options and backbone_type != "hiera":
        raise ValueError(
            f"{owner}: hiera_act_layer/hiera_mlp_ratio configure the Hiera encoder; "
            f"backbone_type={backbone_type!r} (got {options}). Use act_layer/mlp_ratio for the ViT."
        )
    return options


def summarize_predictor(predictor: nn.Module) -> Optional[dict]:
    """Summary of the Encoder stack inside a predictor/decoder head."""
    for name in ("encoder", "decoder"):
        stack = getattr(predictor, name, None)
        if isinstance(stack, nn.Module) and hasattr(stack, "transformer_blocks"):
            return summarize_transformer_stack(stack)
    return None


def check_encoder_block_options(owner: str, backbone_type: str, options: Mapping[str, Any]) -> None:
    """Reject ViT block options on a backbone that does not implement them."""
    changed = {k: v for k, v in options.items() if v != ENCODER_BLOCK_DEFAULTS[k]}
    if changed and backbone_type != "vit":
        raise ValueError(
            f"{owner}: {sorted(changed)} are ViT encoder block options; the "
            f"{backbone_type!r} backbone does not implement them (got {changed})."
        )


def _class_name(module) -> Optional[str]:
    return None if module is None else type(module).__name__


def _drop_prob(module) -> float:
    return float(getattr(module, "drop_prob", 0.0))


def _summarize_mlp(mlp: nn.Module) -> dict:
    linears = [m for m in mlp.modules() if isinstance(m, nn.Linear)]
    act = getattr(mlp, "act", None)
    return {
        "mlp_layer": _class_name(mlp),
        # SwiGLUFFN_ListFwdMixin hard-codes F.silu and has no act module
        "mlp_act": _class_name(act) if act is not None else "silu (fixed in forward)",
        # hidden width = input width of the output projection (the last Linear).
        # The first Linear's out_features is 2x that for fused-gate GLU MLPs.
        "mlp_hidden_features": linears[-1].in_features if linears else None,
        "ffn_bias": all(m.bias is not None for m in linears),
    }


def summarize_transformer_stack(encoder: nn.Module) -> dict:
    """Summary of an ``Encoder`` (models/backbones/encoder.py) from its built blocks."""
    blocks = list(encoder.transformer_blocks)
    block = blocks[0]
    att = block.att
    projections = [getattr(att, name, None) for name in ("wq", "wk", "wv")]
    projections = [p for p in projections if isinstance(p, nn.Linear)]
    return {
        "depth": len(blocks),
        "embed_dim": int(encoder.embed_dim),
        "num_heads": int(encoder.num_heads),
        "attention": _class_name(att),
        "rope_type": getattr(att, "rope_type", None),
        "qkv_bias": all(p.bias is not None for p in projections) if projections else None,
        "qk_norm": (not isinstance(att.q_norm, nn.Identity)) if hasattr(att, "q_norm") else None,
        "proj_bias": (att.proj.bias is not None) if isinstance(getattr(att, "proj", None), nn.Linear) else None,
        "layer_scale": isinstance(block.ls1, LayerScale),
        "layer_scale_init_values": getattr(block.ls1, "init_values", None),
        "norm_layer": _class_name(block.norm1),
        **_summarize_mlp(block.mlp),
        "drop_path": [_drop_prob(b.drop_path1) for b in blocks],
    }


def summarize_hiera(hiera: nn.Module) -> dict:
    """Summary of a ``Hiera`` (models/backbones/hiera.py) from its built blocks."""
    blocks = list(hiera.blocks)
    block = blocks[0]
    mlp = _summarize_mlp(block.mlp)
    return {
        "depth": len(blocks),
        "stage_ends": list(hiera.stage_ends),
        "dims": [int(b.dim_out) for b in blocks],
        "q_pool": int(hiera.q_pool),
        "q_stride": list(hiera.q_stride),
        "mask_unit_size": list(hiera.mask_unit_size),
        "attention": _class_name(block.attn),
        "norm_layer": _class_name(block.norm1),
        **mlp,
        "mlp_ratio": mlp["mlp_hidden_features"] / block.dim_out,
        "drop_path": [_drop_prob(b.drop_path) for b in blocks],
    }
