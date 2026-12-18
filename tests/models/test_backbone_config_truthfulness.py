"""Backbone configuration truthfulness.

Builds a few tiny legacy-style models and checks that configuration keys
reach the modules they name: the encoder-only ViT block options are built,
unknown keys fail loudly instead of being dropped, legacy metadata keys still
build, Hiera keeps its Mlp/GELU/4x blocks unless the explicit ``hiera_*``
overrides are set, and the resolved summary describes the built modules.

``legacy_backbone_state_shapes.json`` holds the state_dict key -> shape map of
each LEGACY_BUILDERS model, captured from the revision before this change
(569dfd2), so legacy configs and checkpoints keep loading.
"""
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from cell_observatory_platform.models.meta_arch import jepa as jepa_mod
from cell_observatory_platform.models.meta_arch import maskedautoencoder as mae_mod
from cell_observatory_platform.models.backbones import maskedencoder as me_mod
from cell_observatory_platform.models.backbones import masked_hiera_encoder as mhe_mod

SNAPSHOT = Path(__file__).with_name("legacy_backbone_state_shapes.json")

# Shared tiny geometry: 16^3 ZYXC volume, 4^3 patches -> 64 tokens.
VIT_COMMON = dict(
    input_fmt="ZYXC",
    input_shape=(16, 16, 16, 1),
    patch_shape=(4, 4, 4, None),
    embed_dim=16,
    depth=2,
    num_heads=2,
    mlp_ratio=4.0,
    proj_drop_rate=0.0,
    att_drop_rate=0.0,
    drop_path_rate=0.1,
    init_std=0.02,
    fixed_dropout_depth=False,
    norm_layer="RmsNorm",
    act_layer="SiLU",
    mlp_layer="SwiGLU",
    abs_sincos_enc=True,
    rope_pos_enc=False,
    rope_random_rotation_per_head=True,
    rope_theta=100.0,
    mlp_wide_silu=False,
    dtype=torch.float32,
    buffer_device="cpu",
)

# Hiera geometry: 64^3 ZYXC, (4, 8, 8) patches -> (16, 8, 8) tokens.
HIERA_COMMON = dict(
    input_fmt="ZYXC",
    input_shape=(64, 64, 64, 1),
    patch_shape=(4, 8, 8, None),
    embed_dim=32,
    num_heads=2,
    depth=4,
    mlp_ratio=4.0,
    drop_path_rate=0.0,
    norm_layer="LayerNorm",
    # every legacy Hiera config names these, and the Hiera encoder never used them
    act_layer="SiLU",
    mlp_layer="SwiGLU",
    abs_sincos_enc=True,
    rope_pos_enc=False,
    dtype=torch.float32,
    buffer_device="cpu",
    backbone_type="hiera",
    hiera_q_pool=1,
    hiera_q_stride=(2, 2, 2),
    hiera_stages=(1, 1, 1, 1),
    hiera_mask_unit_size=(2, 2, 2),
)


def _mae_vit(**over):
    return mae_mod.MaskedAutoEncoder(
        model_template="mae", decoder_embed_dim=16, decoder_depth=1, decoder_num_heads=2,
        **{**VIT_COMMON, **over},
    )


def _jepa_vit(**over):
    return jepa_mod.JEPA(
        predictor_embed_dim=16, predictor_depth=1, predictor_num_heads=2,
        **{**VIT_COMMON, **over},
    )


def _mae_hiera(**over):
    return mae_mod.MaskedAutoEncoder(
        model_template="mae", decoder_embed_dim=32, decoder_depth=1, decoder_num_heads=2,
        **{**HIERA_COMMON, **over},
    )


def _jepa_hiera(**over):
    return jepa_mod.JEPA(
        predictor_embed_dim=32, predictor_depth=1, predictor_num_heads=2,
        **{**HIERA_COMMON, **over},
    )


# A masked_vit backbone YAML as it exists today (configs/models/backbones/masked_encoder/*.yaml).
MASKED_VIT_CFG = dict(
    name="masked_vit",
    input_fmt="ZYXC",
    input_shape=(16, 16, 16, 1),
    patch_shape=(4, 4, 4, None),
    embed_dim=16,
    depth=2,
    num_heads=2,
    mlp_ratio=4.0,
    proj_drop_rate=0.0,
    att_drop_rate=0.0,
    drop_path_rate=0.0,
    init_std=0.02,
    fixed_dropout_depth=False,
    norm_layer="RmsNorm",
    act_layer="SiLU",
    mlp_layer="SwiGLU",
    abs_sincos_enc=True,
    rope_pos_enc=False,
    rope_random_rotation_per_head=True,
    rope_mixed=False,
    rope_theta=100.0,
    weight_init_type="mae",
    mlp_wide_silu=False,
    out_layers=None,
    patch_embed_type="joint",
    patch_embed_args=None,
    dtype=torch.float32,
)

MASKED_HIERA_CFG = dict(
    name="masked_hiera",
    input_fmt="ZYXC",
    input_shape=(64, 64, 64, 1),
    patch_shape=(4, 8, 8, None),
    embed_dim=32,
    num_heads=2,
    drop_path_rate=0.0,
    q_pool=1,
    q_stride=[2, 2, 2],
    stages=[1, 1, 1, 1],
    mask_unit_size=[2, 2, 2],
    norm_layer="LayerNorm",
    channel_proj_type="equalization",
    multiscale_out_dim=32,
)

LEGACY_BUILDERS = {
    "mae_vit_abs": lambda: _mae_vit(),
    "mae_vit_rope_axial": lambda: _mae_vit(abs_sincos_enc=False, rope_pos_enc=True, rope_type="axial"),
    "mae_vit_mlp_gelu": lambda: _mae_vit(act_layer="GELU", mlp_layer="Mlp", norm_layer="LayerNorm"),
    "jepa_vit_abs": lambda: _jepa_vit(),
    "jepa_vit_rope_axial": lambda: _jepa_vit(abs_sincos_enc=False, rope_pos_enc=True, rope_type="axial"),
    "mae_hiera": lambda: _mae_hiera(),
    "jepa_hiera": lambda: _jepa_hiera(),
    "jepa_hiera_multiscale": lambda: _jepa_hiera(multiscale=True, multiscale_out_dim=32),
    "masked_vit_build": lambda: me_mod.BUILD(dict(MASKED_VIT_CFG)),
    "masked_hiera_build": lambda: mhe_mod.BUILD(dict(MASKED_HIERA_CFG)),
}


def _state_shapes(model: nn.Module) -> dict:
    return {k: list(v.shape) for k, v in model.state_dict().items()}


def write_snapshot():  # run once, at the base revision, to (re)create the fixture
    SNAPSHOT.write_text(json.dumps(
        {name: _state_shapes(build()) for name, build in LEGACY_BUILDERS.items()},
        indent=1, sort_keys=True,
    ) + "\n")


@pytest.mark.parametrize("name", sorted(LEGACY_BUILDERS))
def test_legacy_state_dict_keys_and_shapes_unchanged(name):
    expected = json.loads(SNAPSHOT.read_text())[name]
    assert _state_shapes(LEGACY_BUILDERS[name]()) == expected


# --------------------------------------------------------------------------
# encoder-only ViT block options
# --------------------------------------------------------------------------

BLOCK_OPTIONS = dict(qkv_bias=False, qk_norm=True, proj_bias=False, ffn_bias=False, layer_scale_init_values=1e-3)


def _assert_block_options_built(block):
    from cell_observatory_platform.models.layers.layer_scale import LayerScale
    att = block.att
    assert not isinstance(att.q_norm, nn.Identity) and not isinstance(att.k_norm, nn.Identity)
    assert att.wq.bias is None and att.wk.bias is None and att.wv.bias is None
    assert att.proj.bias is None
    assert isinstance(block.ls1, LayerScale) and isinstance(block.ls2, LayerScale)
    assert torch.allclose(block.ls1.gamma, torch.full_like(block.ls1.gamma, 1e-3))
    assert all(m.bias is None for m in block.mlp.modules() if isinstance(m, nn.Linear))


def _assert_default_block(block):
    att = block.att
    assert isinstance(att.q_norm, nn.Identity) and att.wq.bias is not None and att.proj.bias is not None
    assert isinstance(block.ls1, nn.Identity)


# abs_sincos -> plain Attention (proj_bias newly plumbed); rope -> RopeAttention
@pytest.mark.parametrize("pos", [
    dict(),
    dict(abs_sincos_enc=False, rope_pos_enc=True, rope_type="axial"),
], ids=["attention", "rope_attention"])
@pytest.mark.parametrize("build", [_mae_vit, _jepa_vit], ids=["mae", "jepa"])
def test_encoder_block_options_reach_encoder_only(build, pos):
    model = build(**pos, **BLOCK_OPTIONS)
    encoder = model.masked_encoder if hasattr(model, "masked_encoder") else model.input_encoder
    for block in encoder.encoder.transformer_blocks:
        _assert_block_options_built(block)
    predictor = model.masked_decoder if hasattr(model, "masked_decoder") else model.target_predictor
    for block in predictor.encoder.transformer_blocks:
        _assert_default_block(block)
    if hasattr(model, "target_encoder"):  # JEPA EMA target is a copy of the input encoder
        _assert_block_options_built(model.target_encoder.encoder.transformer_blocks[0])
    x = torch.randn(2, *VIT_COMMON["input_shape"])
    tokens, _ = encoder(x)
    assert torch.isfinite(tokens).all()


def test_masked_vit_build_forwards_block_options():
    model = me_mod.BUILD({**MASKED_VIT_CFG, **BLOCK_OPTIONS})
    _assert_block_options_built(model.encoder.transformer_blocks[0])


@pytest.mark.parametrize("build", [_mae_hiera, _jepa_hiera], ids=["mae", "jepa"])
def test_hiera_rejects_vit_block_options(build):
    with pytest.raises(ValueError, match="ViT encoder block options"):
        build(qk_norm=True)


def test_deformable_attention_without_rope_rejects_projection_options():
    from cell_observatory_platform.models.backbones.encoder import Encoder
    with pytest.raises(ValueError, match="DeformableAttention"):
        Encoder(
            embed_dim=16, depth=1, num_heads=2, input_fmt="ZYXC", input_shape=(16, 16, 16, 1),
            patch_shape=(4, 4, 4, None), rope_pos_enc=False, use_deformable_attn=True, qk_norm=True,
        )


# --------------------------------------------------------------------------
# unknown and legacy keys
# --------------------------------------------------------------------------

def _mae_cfg(**over):
    return {"_target_": "x", "name": "mae", "model_template": "mae", "decoder_embed_dim": 16,
            "decoder_depth": 1, "decoder_num_heads": 2, **VIT_COMMON, **over}


def _jepa_cfg(**over):
    return {"_target_": "x", "name": "jepa", "predictor_embed_dim": 16, "predictor_depth": 1,
            "predictor_num_heads": 2, **VIT_COMMON, **over}


def _build_mae(cfg):
    return mae_mod.MaskedAutoEncoder(**mae_mod._extract_model_kwargs(cfg))


def _build_jepa(cfg):
    return jepa_mod.JEPA(**jepa_mod._extract_model_kwargs(cfg))


FACTORIES = {
    "mae": (_build_mae, _mae_cfg),
    "jepa": (_build_jepa, _jepa_cfg),
    "masked_vit": (me_mod.BUILD, lambda **over: {**MASKED_VIT_CFG, **over}),
}


@pytest.mark.parametrize("factory", sorted(FACTORIES))
def test_unknown_config_key_raises_with_suggestion(factory):
    build, cfg = FACTORIES[factory]
    with pytest.raises(ValueError, match=r"'qk_nrom' \(did you mean 'qk_norm'\?\)"):
        build(cfg(qk_nrom=True))


@pytest.mark.parametrize("factory", ["mae", "jepa"])
def test_legacy_meta_arch_keys_still_build(factory, caplog):
    build, cfg = FACTORIES[factory]
    with caplog.at_level("INFO"):
        build(cfg(rope_mixed=False, out_layers=None, hiera_checkpoint_first_n_blocks=0))
    assert "ignoring rope_mixed=False" in caplog.text


@pytest.mark.parametrize("factory, key, value, match", [
    # rope_mixed predates rope_type: true with axial RoPE trained axial RoPE
    ("mae", "rope_mixed", True, "rope_mixed=True has no effect"),
    ("jepa", "rope_mixed", True, "rope_mixed=True has no effect"),
    ("masked_vit", "rope_mixed", True, "rope_mixed=True has no effect"),
    ("mae", "out_layers", [0, 1], "out_layers is not used"),
    ("jepa", "hiera_checkpoint_first_n_blocks", 2, "not implemented"),
    ("masked_vit", "weight_init_type", "vjepa", "weight_init_type='vjepa' disagrees"),
])
def test_legacy_key_claiming_behaviour_raises(factory, key, value, match):
    build, cfg = FACTORIES[factory]
    with pytest.raises(ValueError, match=match):
        build(cfg(**{key: value}))


def test_rope_mixed_true_is_accepted_with_mixed_rope():
    _build_jepa(_jepa_cfg(abs_sincos_enc=False, rope_pos_enc=True, rope_type="mixed", rope_mixed=True))


def test_masked_encoder_checks_factory_metadata():
    with pytest.raises(ValueError, match="channels=3 disagrees"):
        me_mod.MaskedEncoder(**{k: v for k, v in MASKED_VIT_CFG.items() if k != "name"}, channels=3)


# --------------------------------------------------------------------------
# Hiera: legacy Mlp/GELU/4x blocks unless the explicit hiera_* overrides are set
# --------------------------------------------------------------------------

def _hiera_encoder(model):
    enc = model.masked_encoder if hasattr(model, "masked_encoder") else model.input_encoder
    return enc.encoder


@pytest.mark.parametrize("build", [_mae_hiera, _jepa_hiera], ids=["mae", "jepa"])
def test_hiera_encoder_keeps_legacy_blocks_by_default(build):
    from timm.layers import Mlp
    model = build()  # config says act_layer=SiLU, mlp_layer=SwiGLU: never applied to Hiera
    for block in _hiera_encoder(model).blocks:
        assert type(block.mlp) is Mlp and isinstance(block.mlp.act, nn.GELU)
        assert block.mlp.fc1.out_features == 4 * block.dim_out


@pytest.mark.parametrize("build", [_mae_hiera, _jepa_hiera], ids=["mae", "jepa"])
def test_hiera_encoder_overrides_are_explicit(build):
    model = build(hiera_act_layer="SiLU", hiera_mlp_ratio=2.0)
    for block in _hiera_encoder(model).blocks:
        assert isinstance(block.mlp.act, nn.SiLU)
        assert block.mlp.fc1.out_features == 2 * block.dim_out


@pytest.mark.parametrize("build", [_mae_vit, _jepa_vit], ids=["mae", "jepa"])
def test_hiera_overrides_rejected_on_vit(build):
    with pytest.raises(ValueError, match="hiera_act_layer/hiera_mlp_ratio"):
        build(hiera_act_layer="SiLU")


# --------------------------------------------------------------------------
# resolved architecture: read back from the built modules
# --------------------------------------------------------------------------
