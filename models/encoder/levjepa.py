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
  B  the tokens of frame t are the last-frame tokens of the causal clip
         o_{t - s(K-1)}, ..., o_{t - s}, o_t      (K = clip_len, s = clip_stride; I2),
     keeping only frames >= 0, so the clip is shorter at an episode start. The same rule is applied
     by the two entry points that need history:
       encode_episode(frames)  precompute: all frames of one episode, time on dim 0;
       encode_step(obs)        rollout: the newest frame of every env; the wrapper keeps the last
                               s(K-1)+1 frames per env and reset_history() clears them when the
                               envs are reset.
     forward() refuses to run in Mode B: the on-the-fly path (precompute_embeddings=false) only ever
     sees W frames, which cannot give the same tokens (Part 1, Q3/Q4).
     In Mode A, encode_episode / encode_step are forward, and reset_history does nothing.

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


def clip_indices(t, clip_len, clip_stride):
    """Mode B rule: frame indices of the clip whose last frame is t, oldest first."""
    return [t - clip_stride * i for i in reversed(range(clip_len)) if t - clip_stride * i >= 0]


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
        clip_len=8,
        clip_stride=3,
        clips_per_batch=32,
        token_stats=None,
        encoder_dtype="float32",
        **_,
    ):
        """checkpoint: path to model.safetensors (None builds random weights, for tests only).
        output_dim / n_patches are the values the trunk is built with (configs/encoder/*.yaml ->
        model.obs_dim / model.n_patches); they are checked against the model here.
        output_dtype: dtype of the tokens returned. The configs use float16: precompute keeps the
        tokens of every frame in host memory, and in float32 LeVJEPA's (196 x 1024 per frame) peak at
        ~125 GB, above the 121 GiB of the machine (Part 1, Q6). The encoder itself runs in float32;
        the trunk runs under bfloat16 autocast (trunk_bf16), which rounds its inputs more coarsely
        than float16 does. Tokens stay far below the float16 limit (65504; max |token| ~26, see T3).
        clip_len / clip_stride: Mode B clip (K, s). clips_per_batch: Mode B precompute batch size.
        token_stats: path to a file from scripts/tools/levjepa_token_stats.py (per-dimension mean and
        std of this mode's patch tokens on training frames). If given, every returned token is
        standardised, (token - mean) / std, with these fixed numbers. D1: ~98% of a LeVJEPA token is a
        vector shared by all tokens and the per-dimension std is ~0.17 (DINOv2: ~1.7), so without it
        the trunk would see a ~10x weaker signal than with DINOv2.
        encoder_dtype: "bfloat16" runs the ViT under bfloat16 autocast (the configs do: on the GB10 a
        Mode B control step for 10 envs takes ~1.0 s instead of ~3.1 s in float32, which would make a
        Mode B run ~36 h). The same code path is used by precompute and rollout; clips_per_batch (10
        in the configs, = num_envs) also batches Mode A frames, so both paths run the same shapes.
        The token_stats file must have been computed with the same encoder_dtype."""
        super().__init__()
        if encoder_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"encoder_dtype must be float32 or bfloat16, got {encoder_dtype!r}")
        self.encoder_dtype = encoder_dtype
        if mode not in ("A", "B"):
            raise ValueError(f"mode must be 'A' or 'B', got {mode!r}")
        if output_dtype not in ("float32", "float16"):
            raise ValueError(f"output_dtype must be float32 or float16, got {output_dtype!r}")
        if mode == "B" and not (1 <= clip_len <= num_frames and clip_stride >= 1):
            raise ValueError(f"Mode B needs 1 <= clip_len <= {num_frames} and clip_stride >= 1")
        self.output_dtype = getattr(torch, output_dtype)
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
        self.clip_len, self.clip_stride, self.clips_per_batch = clip_len, clip_stride, clips_per_batch
        self.history_len = clip_stride * (clip_len - 1) + 1 if mode == "B" else 1
        self.emb_dim = self.output_dim = vit.embed_dim
        self.patch_size = vit.patch_size
        self.latent_ndim = 2
        self.n_patches = PATCHES_PER_FRAME + int(use_cls)
        if checkpoint is not None and (output_dim, n_patches) != (self.emb_dim, self.n_patches):
            raise ValueError(f"config says output_dim={output_dim}, n_patches={n_patches}, but this "
                             f"encoder gives {self.emb_dim} x {self.n_patches} (use_cls={use_cls})")
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(3, 1, 1), persistent=False)
        self.token_stats = None
        if token_stats is not None:
            stats = torch.load(os.path.expanduser(token_stats), map_location="cpu")
            stats_dtype = stats.get("encoder_dtype", "float32")
            if stats["mode"] != mode or stats["mean"].shape != (self.emb_dim,) or stats_dtype != encoder_dtype:
                raise ValueError(f"token_stats {token_stats} are for mode {stats['mode']}, "
                                 f"{tuple(stats['mean'].shape)}, encoder_dtype {stats_dtype}; this encoder "
                                 f"is mode {mode}, ({self.emb_dim},), encoder_dtype {encoder_dtype}")
            self.token_stats = os.path.expanduser(token_stats)
            self.register_buffer("tok_mean", stats["mean"].float(), persistent=False)
            self.register_buffer("tok_std", stats["std"].float().clamp_min(1e-6), persistent=False)
        self._history = []  # Mode B rollout: last history_len frames, each (N, C, H, W)
        self.eval()

    def train(self, mode=True):
        """The encoder is frozen: whatever a caller asks for, the backbone stays in eval mode."""
        super().train(mode)
        self.encoder.eval()
        return self

    # ------------------------------------------------------------------ building blocks

    def normalize(self, x):
        """[0, 1] images -> ImageNet-normalised. The only place normalisation happens."""
        if x.min() < 0 or x.max() > 1:
            raise ValueError(f"LeVJEPA encoder expects images in [0, 1], got range "
                             f"[{x.min().item():.3f}, {x.max().item():.3f}]")
        return (x - self.mean) / self.std

    def encode_clip(self, clip):
        """clip (B, T, C, H, W) in [0, 1] -> cls (B, E) over the whole clip, patches (B, T, 196, E),
        returned in float32 (computed under bfloat16 autocast if encoder_dtype is bfloat16)."""
        if clip.ndim != 5 or clip.shape[-3] != 3:
            raise ValueError(f"expected a clip (B, T, 3, H, W), got {tuple(clip.shape)}")
        x = self.normalize(clip)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=self.encoder_dtype == "bfloat16"):
            cls, patches, _ = self.encoder(x)
        return cls.float(), patches.float()

    def _last_frame_tokens(self, clips):
        """clips (B, L, C, H, W) -> tokens of the last frame (B, n_patches, E), float32, standardised
        if token_stats was given. Every entry point (forward, encode_episode, encode_step) goes
        through here, so all three paths get the same tokens."""
        cls, patches = self.encode_clip(clips)
        tokens = patches[:, -1]
        if self.use_cls:  # the clip [cls] only sees frames <= t, so it is a valid token for step t
            tokens = torch.cat([cls[:, None], tokens], dim=1)
        if self.token_stats is not None:
            tokens = (tokens - self.tok_mean) / self.tok_std
        return tokens

    def _encode_batched(self, clips):
        """clips (n, L, C, H, W) -> last-frame tokens (n, n_patches, E). The ViT always gets exactly
        clips_per_batch clips: the last batch is padded with copies of its last clip and the extra
        outputs are dropped. With bfloat16 the result for a clip depends on the batch shape (kernel
        choice), not on the other clips in it, so equal shapes make precompute and rollout (10 envs)
        give the same tokens."""
        B, out = self.clips_per_batch, []
        for i in range(0, len(clips), B):
            chunk = clips[i:i + B]
            n = len(chunk)
            if n < B:
                chunk = torch.cat([chunk, chunk[-1:].expand(B - n, *chunk.shape[1:])])
            out.append(self._last_frame_tokens(chunk)[:n])
        return torch.cat(out)

    # ------------------------------------------------------------------ entry points

    def forward(self, x):
        """Mode A: x [..., C, H, W] in [0, 1] -> [..., n_patches, E] in output_dtype; every leading
        index is its own image."""
        if self.mode == "B":
            raise RuntimeError("LeVJEPA Mode B tokens depend on the frame history: use encode_episode "
                               "(precompute_embeddings=true) and encode_step (rollout), not forward")
        prefix = x.shape[:-3]
        tokens = self._encode_batched(x.reshape(-1, 1, *x.shape[-3:]))  # each image: a 1-frame clip
        return tokens.reshape(*prefix, *tokens.shape[1:]).to(self.output_dtype)

    def encode_episode(self, frames):
        """Precompute: frames (T, ..., C, H, W) of one episode, time on dim 0 (train_policy passes
        (T, V, C, H, W)) -> (T, ..., n_patches, E) in output_dtype."""
        if self.mode == "A":
            return self(frames)
        T, mid = frames.shape[0], frames.shape[1:-3]
        flat = frames.reshape(T, -1, *frames.shape[-3:])  # (T, M, C, H, W); M = views
        M = flat.shape[1]
        out = torch.empty(T, M, self.n_patches, self.emb_dim, dtype=self.output_dtype,
                          device=frames.device)
        groups = {}  # clips of equal length are batched together
        for t in range(T):
            groups.setdefault(len(clip_indices(t, self.clip_len, self.clip_stride)), []).append(t)
        for ts in groups.values():
            for i in range(0, len(ts), self.clips_per_batch):
                chunk = ts[i:i + self.clips_per_batch]
                idx = torch.tensor([clip_indices(t, self.clip_len, self.clip_stride) for t in chunk],
                                   device=frames.device)              # (b, L)
                clips = flat[idx]                                     # (b, L, M, C, H, W)
                clips = clips.transpose(1, 2).reshape(-1, idx.shape[1], *flat.shape[-3:])
                tokens = self._encode_batched(clips)                  # (b*M, P, E)
                out[chunk] = tokens.reshape(len(chunk), M, *tokens.shape[1:]).to(self.output_dtype)
        return out.reshape(T, *mid, *out.shape[2:])

    def reset_history(self):
        """Rollout: forget the frames of the previous episodes (call when the envs are reset)."""
        self._history = []

    def encode_step(self, obs):
        """Rollout: obs (N, ..., C, H, W), the newest frame of each of N envs (train_policy passes
        (N, V, C, H, W)) -> (N, ..., n_patches, E) in output_dtype, by the same rule as
        encode_episode."""
        if self.mode == "A":
            return self(obs)
        flat = obs.reshape(-1, *obs.shape[-3:])  # (N*V, C, H, W)
        if self._history and self._history[-1].shape != flat.shape:
            raise RuntimeError("encode_step got a different batch than the previous step: "
                               "call reset_history() when the envs are reset")
        self._history = (self._history + [flat])[-self.history_len:]
        t = len(self._history) - 1  # position of the newest frame in the kept history
        idx = clip_indices(t, self.clip_len, self.clip_stride)
        clips = torch.stack([self._history[i] for i in idx], dim=1)  # (N*V, L, C, H, W)
        tokens = self._encode_batched(clips)
        return tokens.reshape(*obs.shape[:-3], *tokens.shape[1:]).to(self.output_dtype)
