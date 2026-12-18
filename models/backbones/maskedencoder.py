import inspect
import logging
import sys
from typing import Any, List, Literal, Mapping, Union, Optional

import torch
from cell_observatory_platform.models.layers.validity import input_validity, gather_validity, zero_invalid_tokens
import torch.nn as nn

from cell_observatory_platform.models.layers.mlp import get_mlp
from cell_observatory_platform.models.layers.norm import get_norm
from cell_observatory_platform.models.backbones.arch_config import (
    accepted,
    check_extra_kwargs,
    expect_equal,
    inert,
    legacy_rope_mixed,
)
from cell_observatory_platform.models.backbones.encoder import Encoder
from cell_observatory_platform.models.layers.activation import get_activation
from cell_observatory_platform.data.masking.mask_generator import apply_masks
from cell_observatory_platform.models.layers.patch_embeddings import (
    ChannelAdaptivePatchEmbedding,
    PatchEmbedding,
    calc_num_patches,
)
from cell_observatory_platform.models.layers.positional_encoding import PosEmbedding, make_axial_rope_freqs

logger = logging.getLogger(__name__)


CONFIGS = {
    "me-tiny": {
        "embed_dim": 192,
        "depth": 12,
        "num_heads": 3,
        "mlp_ratio": 4,
    },
    "me-small": {
        "embed_dim": 384,
        "depth": 12,
        "num_heads": 6,
        "mlp_ratio": 4,
    },
    "me-base": {
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "mlp_ratio": 4,
    },
    "me-large": {
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "mlp_ratio": 4,
    },
    "me-huge": {
        "embed_dim": 1280,
        "depth": 32,
        "num_heads": 16,
        "mlp_ratio": 4,
    },
    "me-2billion": {
        "embed_dim": 2560,
        "depth": 24,
        "num_heads": 32,
        "mlp_ratio": 4,
    },
    "me-6billion": {
        "embed_dim": 4096,
        "depth": 32,
        "num_heads": 32,
        "mlp_ratio": 4,
    },
    "me-giant": {
        "embed_dim": 1408,
        "depth": 40,
        "num_heads": 16,
        "mlp_ratio": 48 / 11,
    },
    "me-gigantic": {
        "embed_dim": 1664,
        "depth": 48,
        "num_heads": 16,
        "mlp_ratio": 64 / 13,
    },
    "me-enormous": {
        "embed_dim": 1792,
        "depth": 56,
        "num_heads": 16,
        "mlp_ratio": 8.5714285714,
    },
}


class MaskedEncoder(nn.Module):
    def __init__(
        self,
        model_template: Literal[
            "me",  # custom use `embed_dim`, `depth`, `num_heads` and `mlp_ratio` to config model
            "me-tiny",
            "me-small",
            "me-base",
            "me-large",
            "me-huge",
            "me-giant",
            "me-gigantic",
        ] = "me",
        input_fmt="TZYXC",
        input_shape: tuple = (16, 128, 128, 128, 2),
        patch_shape: tuple = (4, 16, 16, 16),
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        proj_drop_rate=0.0,
        att_drop_rate=0.0,
        drop_path_rate=0.1,
        init_std=0.02,
        fixed_dropout_depth=False,
        norm_layer: Union[nn.Module, Literal["RmsNorm", "LayerNorm", "SyncBatchNorm", "GroupNorm"]] = "RmsNorm",
        act_layer: Union[nn.Module, Literal["GELU", "SiLU", "LeakyReLU", "GLU", "Sigmoid", "Tanh"]] = "SiLU",
        mlp_layer: Union[nn.Module, Literal["Mlp", "SwiGLU"]] = "SwiGLU",
        abs_sincos_enc: bool = False,
        rope_pos_enc: bool = True,
        rope_random_rotation_per_head: bool = True,
        rope_type: Literal["mixed", "axial", "custom"] = "axial",
        rope_theta: float = 10.0,
        mlp_wide_silu: bool = False,
        out_layers: List[int] = None,
        dtype: torch.dtype = torch.bfloat16,
        patch_embed_type: Literal["joint", "channel_adaptive"] = "joint",
        patch_embed_args: Optional[Mapping[str, Any]] = None,
        # encoder block options (models/layers/transformer.py); defaults = legacy blocks
        qkv_bias: bool = True,
        qk_norm: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        layer_scale_init_values: Optional[float] = None,
        **kwargs,
    ):
        super().__init__()

        axis_to_value = dict(zip(input_fmt, input_shape))
        check_extra_kwargs(
            "MaskedEncoder", kwargs, inspect.signature(MaskedEncoder.__init__).parameters,
            tolerated={
                # factory metadata from MaskedAutoEncoder / JEPA
                "channels": expect_equal("channels", axis_to_value["C"], "the C axis of input_shape"),
                "use_deformable_attn": inert(
                    "use_deformable_attn is not supported on the masked encoder (MaskedAutoEncoder "
                    "rejects it; JEPA applies it to the predictor only)"
                ),
                "da_n_points": accepted,
                "da_n_levels": accepted,
                # legacy keys in configs/models/backbones/masked_encoder/*.yaml
                "rope_mixed": legacy_rope_mixed(rope_pos_enc, rope_type),
                "weight_init_type": expect_equal(
                    "weight_init_type", "mae", "MaskedEncoder's only init (xavier-uniform, MAE style)",
                    note="MaskedEncoder always uses the MAE init",
                ),
            },
        )

        if model_template in CONFIGS.keys():
            config = CONFIGS[model_template]
            self.depth = config["depth"]
            self.embed_dim = config["embed_dim"]
            self.num_heads = config["num_heads"]
            self.mlp_ratio = config["mlp_ratio"]
        else:
            self.depth = depth
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.mlp_ratio = mlp_ratio

        self.input_fmt = input_fmt
        self.input_shape = input_shape

        axis_to_value = dict(zip(input_fmt, input_shape))
        self.in_chans = axis_to_value["C"]
        self.num_frames = axis_to_value.get("T", None)

        self.patch_shape = patch_shape

        self.proj_drop_rate = proj_drop_rate
        self.att_drop_rate = att_drop_rate
        self.drop_path_rate = drop_path_rate
        self.fixed_dropout_depth = fixed_dropout_depth

        self.init_std = init_std

        self.norm_layer = get_norm(norm_layer)
        self.act_layer = get_activation(act_layer)
        self.mlp_layer = get_mlp(mlp_layer)

        self.norm = self.norm_layer(self.embed_dim) if norm_layer is not None else nn.Identity()

        self.patch_embed_type = patch_embed_type
        # tokens per patch the encoder sees: 1 (joint / attn_pool) or C (concat)
        self.tokens_per_patch = 1
        if patch_embed_type == "joint":
            self.patch_embedding = PatchEmbedding(
                input_fmt=self.input_fmt,
                input_shape=self.input_shape,
                patch_shape=self.patch_shape,
                embed_dim=self.embed_dim,
                channels=self.in_chans,
            )
        elif patch_embed_type == "channel_adaptive":
            self.patch_embedding = self._build_channel_adaptive_patch_embed(patch_embed_args)
            if self.patch_embedding.channel_fusion == "concat":
                self.tokens_per_patch = int(self.in_chans)
        else:
            raise ValueError(f"unknown patch_embed_type {patch_embed_type!r}; expected joint | channel_adaptive")

        # positional encoding parameters
        self.abs_sincos_enc = abs_sincos_enc
        self.rope_pos_enc = rope_pos_enc
        self.rope_type = rope_type
        self.rope_theta = rope_theta
        self.wide_silu = mlp_wide_silu
        self.rope_random_rotation_per_head = rope_random_rotation_per_head

        if self.abs_sincos_enc:
            self.pos_embedding = PosEmbedding(
                input_fmt=self.input_fmt,
                input_shape=self.input_shape,
                patch_shape=self.patch_shape,
                embed_dim=self.embed_dim,
                channels=self.in_chans,
                # TODO: add support for cls token
                cls_token=False,
            )
        # precompute axial RoPE frequencies once and store as buffer
        if self.rope_pos_enc and self.rope_type == "axial":
            freqs_cis = make_axial_rope_freqs(
                input_fmt=self.input_fmt,
                input_shape=self.input_shape,
                patch_shape=self.patch_shape,
                dim=self.embed_dim // self.num_heads,
                theta=self.rope_theta,
            )
            if self.tokens_per_patch > 1:
                # concat fusion: token order is (patch, channel); every channel token
                # of a patch sits at that patch's position
                freqs_cis = freqs_cis.repeat_interleave(self.tokens_per_patch, dim=0)
            self.register_buffer("freqs_cis", freqs_cis)
        else:
            self.freqs_cis = None

        self.encoder = Encoder(
            embed_dim=self.embed_dim,
            depth=self.depth,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            proj_drop_rate=self.proj_drop_rate,
            att_drop_rate=self.att_drop_rate,
            drop_path_rate=self.drop_path_rate,
            fixed_dropout_depth=self.fixed_dropout_depth,
            norm_layer=self.norm_layer,
            act_layer=self.act_layer,
            mlp_layer=self.mlp_layer,
            init_std=self.init_std,
            rope_pos_enc=rope_pos_enc,
            rope_random_rotation_per_head=rope_random_rotation_per_head,
            rope_type=rope_type,
            rope_theta=rope_theta,
            input_fmt=input_fmt,
            input_shape=input_shape,
            patch_shape=self.patch_shape,
            wide_silu=mlp_wide_silu,
            out_layers=out_layers,
            dtype=dtype,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            proj_bias=proj_bias,
            ffn_bias=ffn_bias,
            layer_scale_init_values=layer_scale_init_values,
        )

        self.out_layers = out_layers

        self._init_model_weights()

    def _build_channel_adaptive_patch_embed(self, patch_embed_args) -> ChannelAdaptivePatchEmbedding:
        """Per-channel patch tokens + token embedding, sized from the frozen vocab.

        ``channel_vocab`` is the resolved ``{localization: {tok: id}, fluorophore:
        {tok: id}}`` table (data/channel_vocab.py injects it into the config
        before the model is built); ``vocab_extra_slots`` spare rows let tokens
        appended later load into the same weights.
        """
        args = dict(patch_embed_args or {})
        channel_embed = str(args.pop("channel_embed", "factorized"))
        vocab = args.pop("channel_vocab", None)
        extra = int(args.pop("vocab_extra_slots", 16))
        args.pop("unknown_policy", None)
        sizes = {}
        if channel_embed != "none":
            if vocab is None:
                raise ValueError(
                    "patch_embed_type=channel_adaptive with channel_embed="
                    f"{channel_embed!r} needs patch_embed_args.channel_vocab (resolved by "
                    "data/channel_vocab.py at dataloader construction, or pinned in the config)"
                )
            table_size = vocab.get("table_size") or {}
            for kind in ("localization", "fluorophore"):
                table = vocab.get(kind)
                if table is None:
                    raise ValueError(f"channel_vocab is missing the {kind!r} table")
                # the frozen table_size IS the checkpointed weight shape; a vocab
                # without one (unit tests, hand-pinned) gets tokens + extra slots
                sizes[f"{kind}_vocab_size"] = int(table_size.get(kind, len(table) + extra))
        return ChannelAdaptivePatchEmbedding(
            input_fmt=self.input_fmt,
            patch_shape=self.patch_shape,
            embed_dim=self.embed_dim,
            use_channel_embed=channel_embed != "none",
            channel_embed="single" if channel_embed == "none" else channel_embed,
            **sizes,
            **args,
        )

    def _init_model_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        self.apply(_init_weights)
        w = self.patch_embedding.proj.weight
        torch.nn.init.xavier_uniform_(w.view(w.shape[0], -1))

    @torch.jit.ignore
    def get_num_heads(self):
        return self.encoder.get_num_heads()

    @torch.jit.ignore
    def get_head_dims(self):
        return self.encoder.get_head_dims()

    @torch.jit.ignore
    def get_num_layers(self):
        return self.encoder.get_num_layers()

    @torch.jit.ignore
    def get_encoder(self):
        return self.encoder

    def resolved_architecture(self) -> dict:
        """What was built, read back from the modules (not echoed from the config)."""
        return {
            "backbone": "vit",
            "patch_embedding": type(self.patch_embedding).__name__,
            "tokens_per_patch": int(self.tokens_per_patch),
            "abs_sincos_enc": hasattr(self, "pos_embedding"),
            "final_norm": type(self.norm).__name__,
            **self.encoder.resolved_architecture(),
        }

    @torch.jit.ignore
    def get_num_patches(self):
        if self.abs_sincos_enc:
            return self.pos_embedding.num_patches
        else:
            num_patches, _ = calc_num_patches(
                input_fmt=self.input_fmt,
                input_shape=self.input_shape,
                patch_shape=self.patch_shape,
            )
            return num_patches

    def forward(
        self,
        inputs,
        masks=None,
        concat_masks=True,
        spatial_kwargs: Optional[dict] = None,
        channel_ids: Optional[torch.Tensor] = None,
        return_patches: bool = True,
        valid_tokens: Optional[torch.Tensor] = None,
        channel_present: Optional[torch.Tensor] = None,
    ):
        """Returns ``(tokens, patches)``; ``patches`` (raw pixel rows, [B, N, P]) is
        ``None`` when ``return_patches=False`` so callers that never read them
        (JEPA) do not keep the full copy alive."""
        valid, present = input_validity(inputs, self.get_num_patches(), valid_tokens, channel_present)
        if self.patch_embed_type == "channel_adaptive":
            x, patches, _ = self.patch_embedding(
                inputs, return_patches=True, channel_ids=channel_ids,
                valid_tokens=valid, channel_present=present,
            )
            if self.tokens_per_patch > 1 and valid is not None:
                valid = valid[:, :, None].expand(-1, -1, inputs.shape[-1])
                if present is not None:
                    valid = valid & present[:, None, :]
                valid = valid.reshape(inputs.shape[0], -1)

            if self.abs_sincos_enc:
                pos = self.pos_embedding(inputs)
                if self.tokens_per_patch > 1:
                    pos = pos.repeat_interleave(self.tokens_per_patch, dim=1)
                x = x + pos

            if masks is not None:
                x = apply_masks(x, masks, concat=concat_masks)
        else:
            # joint Linear is per-token: gather the kept patch rows FIRST, then
            # project (and add the matching positional rows), so the projection
            # and its saved-for-backward input cover only the context tokens.
            patches = self.patch_embedding._patchify(inputs)
            patches = zero_invalid_tokens(patches, valid)
            if present is not None:
                # Joint rows store pixels with C as the innermost axis.
                patches = patches.reshape(*patches.shape[:2], -1, inputs.shape[-1])
                patches = patches.masked_fill(~present[:, None, None, :], 0).flatten(2)
            if masks is not None:
                x = self.patch_embedding.proj(apply_masks(patches, masks, concat=concat_masks))
                if self.abs_sincos_enc:
                    pos = self.pos_embedding(inputs).expand(patches.shape[0], -1, -1)
                    x = x + apply_masks(pos, masks, concat=concat_masks)
            else:
                x = self.patch_embedding.proj(patches)
                if self.abs_sincos_enc:
                    x = x + self.pos_embedding(inputs)

        if not return_patches:
            patches = None

        valid = gather_validity(valid, masks, concat=concat_masks)
        x = self.encoder(x, masks=masks, pos_enc=self.freqs_cis, spatial_kwargs=spatial_kwargs, valid_tokens=valid)

        if self.out_layers is not None:
            outs = []
            for x_i in x:
                x_i = zero_invalid_tokens(self.norm(x_i), valid)
                outs.append(x_i)
            return outs, patches

        if isinstance(x, list):
            x = [zero_invalid_tokens(self.norm(xi), None if valid is None else vi)
                 for xi, vi in zip(x, [None] * len(x) if valid is None else valid)]
        else:
            x = zero_invalid_tokens(self.norm(x), valid)
        return x, patches

    def forward_features(
        self,
        inputs,
        masks=None,
        concat_masks=True,
        spatial_kwargs: Optional[dict] = None,
        channel_ids: Optional[torch.Tensor] = None,
        valid_tokens: Optional[torch.Tensor] = None,
        channel_present: Optional[torch.Tensor] = None,
    ):
        x, _ = self.forward(
            inputs, masks=masks, concat_masks=concat_masks, spatial_kwargs=spatial_kwargs,
            channel_ids=channel_ids, valid_tokens=valid_tokens, channel_present=channel_present,
        )
        return x


def _extract_model_encoder_kwargs(cfg: Mapping[str, Any]) -> dict:
    # Every config key reaches the constructor, which rejects the ones it does
    # not implement (it used to drop them here without a word).
    ignore = {"_target_", "BUILD", "name"}
    return {k: v for k, v in cfg.items() if k not in ignore}


from cell_observatory_platform.utils.registry import REGISTRY


@REGISTRY.register("backbone", "masked_vit")
def BUILD(cfg: Mapping[str, Any]) -> MaskedEncoder:
    """
    Hydra entrypoint for MaskedEncoder.

    Expects something like:

      backbone_args:
        _target_: <maskedencoder_module>.BUILD
        model_template: me-base
        input_fmt: TZYXC
        input_shape: [16, 128, 128, 128, 2]
        patch_shape: [4, 16, 16, 16]
        abs_sincos_enc: true
        rope_pos_enc: true
        # etc.

    Unknown keys raise (MaskedEncoder.__init__ names the legacy keys it
    tolerates); CONFIGS logic stays inside MaskedEncoder.__init__.
    """
    model = MaskedEncoder(**_extract_model_encoder_kwargs(cfg))
    logger.info(f"masked_vit resolved architecture: {model.resolved_architecture()}")
    return model
