"""LeVJEPA-1.5-Large (the released v1 checkpoint) as a Patch Policy encoder.

Encoder contract of this repo (Part 1, Q1/Q3): forward(x[..., C, H, W]) with x in [0, 1] returns
[..., P, E] tokens, every leading dimension being an independent image.

The checkpoint is loaded through LeVJEPA's own loader (legacy/encoder.py @ a748e0f), which builds the
paper's ViT-L/16 (tubelet 1, 3-D RoPE, block-causal attention, [cls] over the whole clip) and takes
clips (B, T, C, H, W) that are already ImageNet-normalised. This wrapper adds the normalisation (once),
the [0, 1] input check and the reshaping to the contract above.

Modes (Part 1, Q6):
  A  every frame is encoded as a clip of one frame (I1). Its tokens depend on that frame only, so
     precompute, on-the-fly encoding and rollout give the same tokens with no change outside the
     wrapper. With one frame, causality makes this exactly what the model saw as the first frame of
     every pretraining clip.
  B  (not implemented yet) the tokens of frame t are the last-frame tokens of a causal clip of
     clip_len frames, clip_stride apart, ending at t (I2).

The LeVJEPA code and weights are CC BY-NC 4.0, so they are not copied into this repo: `levjepa_repo`
points at a checkout of the LeVJEPA repository and `checkpoint` at model.safetensors.
"""
import os
import sys

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCHES_PER_FRAME = 196  # 224 / 16 = 14 -> 14 x 14


def _legacy_module(levjepa_repo):
    """Import legacy.encoder from a LeVJEPA checkout. Appended (not prepended) to sys.path so that no
    LeVJEPA module can shadow a module of this repo."""
    repo = os.path.abspath(os.path.expanduser(levjepa_repo))
    if not os.path.isfile(os.path.join(repo, "legacy", "encoder.py")):
        raise FileNotFoundError(f"no legacy/encoder.py under levjepa_repo={repo}")
    if repo not in sys.path:
        sys.path.append(repo)
    from legacy import encoder as legacy_encoder

    return legacy_encoder


class LeVJEPAEncoder(nn.Module):
    def __init__(
        self,
        checkpoint,
        levjepa_repo,
        mode="A",
        use_cls=False,
        name="vit_large",
        num_frames=16,
        output_dim=1024,
        n_patches=196,
        output_dtype="float32",
        **_,
    ):
        """checkpoint: path to model.safetensors (None builds random weights, for tests only).
        output_dim / n_patches are the values the trunk is built with (configs/encoder/*.yaml ->
        model.obs_dim / model.n_patches); they are checked against the model here.
        output_dtype: dtype of the tokens forward() returns. The configs use float16: precompute keeps
        the tokens of every frame in host memory, and in float32 LeVJEPA's (196 x 1024 per frame)
        peak at ~125 GB, above the 121 GiB of the machine (Part 1, Q6). The encoder itself runs in
        float32; the trunk runs under bfloat16 autocast (trunk_bf16), which rounds its inputs more
        coarsely than float16 does, so nothing the trunk sees is lost. Tokens stay far below the
        float16 limit (65504; max |token| ~26, see T3)."""
        super().__init__()
        if output_dtype not in ("float32", "float16"):
            raise ValueError(f"output_dtype must be float32 or float16, got {output_dtype!r}")
        self.output_dtype = getattr(torch, output_dtype)
        if mode != "A":
            raise NotImplementedError(f"mode {mode!r}: only Mode A is implemented so far")
        legacy = _legacy_module(levjepa_repo)
        # attn_mode is not stored in the weights: "full" would load without error and give worse
        # features (LeVJEPA README), so it is set explicitly and checked.
        model_kwargs = dict(name=name, num_frames=num_frames, tubelet_size=1, use_rope=True,
                            attn_mode="block_causal")
        if checkpoint is None:
            self.encoder = legacy.LegacyEncoder(**model_kwargs).eval()
        else:
            self.encoder = legacy.load_legacy_encoder(os.path.expanduser(checkpoint), **model_kwargs)
        vit = self.encoder.vit
        assert vit.attn_mode == "block_causal" and vit.tubelet_size == 1 and vit.token_drop_rate == 0

        self.mode = mode
        self.use_cls = use_cls
        self.emb_dim = self.output_dim = vit.embed_dim
        self.patch_size = vit.patch_size
        self.latent_ndim = 2
        self.n_patches = PATCHES_PER_FRAME + int(use_cls)
        if checkpoint is not None and (output_dim, n_patches) != (self.emb_dim, self.n_patches):
            raise ValueError(f"config says output_dim={output_dim}, n_patches={n_patches}, but this "
                             f"encoder gives {self.emb_dim} x {self.n_patches} (use_cls={use_cls})")
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(3, 1, 1), persistent=False)
        self.eval()

    def train(self, mode=True):
        """The encoder is frozen: whatever a caller asks for, the backbone stays in eval mode."""
        super().train(mode)
        self.encoder.eval()
        return self

    def normalize(self, x):
        """[0, 1] images -> ImageNet-normalised. The only place normalisation happens."""
        if x.min() < 0 or x.max() > 1:
            raise ValueError(f"LeVJEPA encoder expects images in [0, 1], got range "
                             f"[{x.min().item():.3f}, {x.max().item():.3f}]")
        return (x - self.mean) / self.std

    def encode_clip(self, clip):
        """clip (B, T, C, H, W) in [0, 1] -> cls (B, E) over the whole clip, patches (B, T, 196, E)."""
        if clip.ndim != 5 or clip.shape[-3] != 3:
            raise ValueError(f"expected a clip (B, T, 3, H, W), got {tuple(clip.shape)}")
        cls, patches, _ = self.encoder(self.normalize(clip))
        return cls, patches

    def forward(self, x):
        """x [..., C, H, W] in [0, 1] -> [..., n_patches, E] in output_dtype; every leading index is
        its own image."""
        prefix = x.shape[:-3]
        clip = x.reshape(-1, 1, *x.shape[-3:])  # Mode A: each image is a clip of one frame
        cls, patches = self.encode_clip(clip)
        tokens = patches[:, 0]  # (N, 196, E)
        if self.use_cls:  # with one frame the clip [cls] is a per-frame token too
            tokens = torch.cat([cls[:, None], tokens], dim=1)
        return tokens.reshape(*prefix, *tokens.shape[1:]).to(self.output_dtype)
