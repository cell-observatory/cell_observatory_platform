# Backbone configuration and observation validity

These changes keep the existing MAE/JEPA training objectives. Existing configurations
without new options retain their backbone parameter names and shapes.

## Configuration

The flat ViT encoder exposes `qkv_bias` (default `true`), `qk_norm` (`false`),
`proj_bias` (`true`), `ffn_bias` (`true`) and `layer_scale_init_values` (`null`).
MAE applies these to its encoder; JEPA applies them to both input and EMA target
encoders. Decoder/predictor blocks retain their previous settings. For example:

```yaml
qk_norm: true
layer_scale_init_values: 1.0e-5
qkv_bias: false
```

Hiera retains its original ordinary MLP, GELU and expansion ratio 4. Use explicit
`hiera_act_layer` and `hiera_mlp_ratio` overrides for its encoder. The shared
`act_layer`/`mlp_layer` settings do not select Hiera encoder blocks. Unsupported
ViT block overrides on Hiera raise errors.

`resolved_architecture()` reads settings from the constructed modules and reports
encoder and predictor/decoder separately. Startup logging includes that summary.
Unknown configuration keys raise errors with spelling suggestions. Recognized
legacy metadata remains accepted only in its documented inert/consistent form;
contradictory requests, such as enabling the obsolete `rope_mixed` flag without
selecting mixed RoPE, fail explicitly.

When changing block options, use matching backbone settings when loading the
resulting checkpoint for downstream work. Default checkpoint compatibility does
not imply that a checkpoint can be loaded into a different architecture.

## Activation checkpointing

Full, selective-operation and selective-layer activation checkpointing preserve
RNG state during recomputation. This keeps dropout, stochastic depth and sampled
residual batch indices consistent with the forward pass. The regression tests
compare eager outputs, input gradients and parameter gradients. Compiled execution
uses PyTorch's compiler RNG handling and needs separate backend validation.

## Observation masks

At the `MaskedEncoder` boundary, or in MAE/JEPA `data_sample["metainfo"]`, supply:

| Field | Shape | Meaning |
| --- | --- | --- |
| `valid_tokens` | `[B, N]`, boolean | True for observed patches on the **full original spatial/temporal patch grid**, before SSL token selection. |
| `channel_present` | `[B, C]` or `[C]`, boolean | True for observed channels; `[C]` broadcasts across the batch. |
| `channel_ids` | Existing channel-ID layout | Required for token embedding modes and MAE/JEPA training with channel embeddings. Single-mode inference defaults to IDs `0..C-1`. Absent slots may use sentinel IDs; presence masking excludes them from lookup. |

`masks`, `context_masks`, `target_masks` and `patches_used` keep their existing SSL
selection meanings. They do not become validity masks. Inside an attention block,
`valid_tokens` instead describes that block's current sequence; the encoder and
predictor gather the full-grid mask along with their tokens.

The validity mask covers whole patches; it does not describe partially observed
voxels within a patch. Channel presence is per sample, not per spatial patch.
Zero image intensity alone never marks an observation missing.

Invalid values are cleared before projection, invalid keys are excluded from
attention, and invalid output tokens are zero. Joint channel projection and
channel-adaptive attention pooling support these masks. Standalone concatenated
channel encoders expand patch validity to channel tokens; MAE/JEPA still reject
concatenated multichannel tokens because their SSL indexing assumes one token per
patch. Missing all channels makes that sample's tokens invalid.

MAE excludes absent channel pixels and invalid target patches from reconstruction
loss. JEPA excludes invalid target representations. With explicit validity, L1,
L2 and smooth-L1 average observed elements within each patch, then observed target
patches. FP16/BF16 inputs use FP32 loss arithmetic and return an FP32 scalar on
this validity path. No observed targets yields differentiable zero, including when missing
inputs contain NaNs. Omitting both masks preserves the legacy reduction path.
Inference propagates the same validity and channel-ID metadata.

Each observed patch has equal weight even when its number of observed channels
differs. Supplying validity masks can change the selected SDPA backend and its
memory/runtime cost; profile this path on the target GPU before scaling it up.

Hiera, deformable attention, auxiliary Fourier loss and custom pretraining losses
do not yet implement observation validity and reject unsupported mask requests.
No dataset automatically infers these masks; a producer must supply them when
padding or missing channels occur.
