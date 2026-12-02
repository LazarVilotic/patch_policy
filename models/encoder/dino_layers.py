"""DINOv2 patch tokens from K layers, for layer-subset fusion (bonus, FuseReg arXiv:2609.31620 Sec. 3.2).

forward(x[..., C, H, W]) in [0, 1] -> [..., K * P, E]: the K layers' patch tokens stacked along the
token axis (layer-major), so that the existing precompute / slicing / rollout code carries them
unchanged. The trunk (BehaviorTransformer, fusion_layers = K) splits them back into K layers and fuses
them before its input layer; the trunk is built for P tokens per step (n_patches = P).

Every layer goes through DINOv2's own final LayerNorm (get_intermediate_layers(norm=True)), i.e. the
paper's h_k = LN(E_lk(x)); the last layer is then exactly the x_norm_patchtokens of dino_patch, the
features of R1, so variant (a) of B3 (last layer only) is R1 itself.
"""
import torch
import torch.nn as nn
from torchvision import transforms

torch.hub._validate_not_a_forked_repo = lambda a, b, c: True


class DinoV2LayersEncoder(nn.Module):
    def __init__(self, name="dinov2_vits14", layers=(6, 8, 10, 12), output_dim=384, n_patches=256,
                 n_layers=None, output_dtype="float16", **_):
        """layers: 1-indexed block numbers (DINOv2 ViT-S/14 has 12). n_layers must equal len(layers)
        (the config passes it to the trunk as model.fusion_layers). output_dtype float16: K layers
        multiply the stored features by K."""
        super().__init__()
        self.base_model = torch.hub.load("facebookresearch/dinov2:b48308a", name)
        depth = len(self.base_model.blocks)
        self.layers = [int(l) for l in layers]
        if not all(1 <= l <= depth for l in self.layers) or len(set(self.layers)) != len(self.layers):
            raise ValueError(f"layers must be distinct block numbers in 1..{depth}, got {self.layers}")
        if n_layers is not None and n_layers != len(self.layers):
            raise ValueError(f"n_layers={n_layers} but {len(self.layers)} layers are listed")
        self.n_layers = len(self.layers)
        self.emb_dim = self.output_dim = self.base_model.num_features
        if output_dim != self.emb_dim:
            raise ValueError(f"output_dim={output_dim} but {name} has width {self.emb_dim}")
        self.n_patches = n_patches  # per layer: what the trunk sees after fusion
        self.patch_size = self.base_model.patch_size
        self.latent_ndim = 2
        self.output_dtype = getattr(torch, output_dtype)
        self.normalization = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, x):
        assert x.max() <= 1.0 and x.min() >= 0, "expect 0..1 range"
        prefix = x.shape[:-3]
        x = self.normalization(x.reshape(-1, *x.shape[-3:]))
        outs = self.base_model.get_intermediate_layers(x, n=[l - 1 for l in self.layers], norm=True)
        if outs[0].shape[1] != self.n_patches:
            raise ValueError(f"{outs[0].shape[1]} patch tokens per layer, config says n_patches={self.n_patches}")
        tokens = torch.cat(outs, dim=1)  # (N, K * P, E), layer-major
        return tokens.reshape(*prefix, *tokens.shape[1:]).to(self.output_dtype)
