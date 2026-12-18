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




def check_hiera_block_options(owner: str, backbone_type: str, act_layer, mlp_ratio) -> dict:
    """Explicit Hiera encoder MLP overrides -> MaskedHieraEncoder kwargs ({} keeps legacy blocks)."""
    options = {k: v for k, v in dict(act_layer=act_layer, mlp_ratio=mlp_ratio).items() if v is not None}
    if options and backbone_type != "hiera":
        raise ValueError(
            f"{owner}: hiera_act_layer/hiera_mlp_ratio configure the Hiera encoder; "
            f"backbone_type={backbone_type!r} (got {options}). Use act_layer/mlp_ratio for the ViT."
        )
    return options




def check_encoder_block_options(owner: str, backbone_type: str, options: Mapping[str, Any]) -> None:
    """Reject ViT block options on a backbone that does not implement them."""
    changed = {k: v for k, v in options.items() if v != ENCODER_BLOCK_DEFAULTS[k]}
    if changed and backbone_type != "vit":
        raise ValueError(
            f"{owner}: {sorted(changed)} are ViT encoder block options; the "
            f"{backbone_type!r} backbone does not implement them (got {changed})."
        )
