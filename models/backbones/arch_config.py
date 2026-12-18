"""Explicit Hiera encoder configuration."""


def check_hiera_block_options(owner: str, backbone_type: str, act_layer, mlp_ratio) -> dict:
    """Explicit Hiera encoder MLP overrides -> MaskedHieraEncoder kwargs ({} keeps legacy blocks)."""
    options = {k: v for k, v in dict(act_layer=act_layer, mlp_ratio=mlp_ratio).items() if v is not None}
    if options and backbone_type != "hiera":
        raise ValueError(
            f"{owner}: hiera_act_layer/hiera_mlp_ratio configure the Hiera encoder; "
            f"backbone_type={backbone_type!r} (got {options}). Use act_layer/mlp_ratio for the ViT."
        )
    return options
