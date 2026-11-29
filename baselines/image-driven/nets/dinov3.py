# DINOv3 backbone integration (Phase 2: option-a + SPM).
#
# Architecture (replaces nets/base.py:Encoder, returns the SAME 4-scale contract
# the decoders already expect, so DecoderMulti / base.py stay unchanged):
#
#   image 1024^2
#     |-- DINOv3 ViT (frozen) ----------------> [B,1024,64,64]
#     |     |-- proj 1024->256 --------------> tokens [B,4096,256]
#     |     |-- Transformer Stage 3 (64^2->64^2, stride 1, +GTPE) -> c3 [B,256,64,64]
#     |     |-- Transformer Stage 4 (64^2->32^2, stride 2, +GTPE) -> c4 [B,512,32,32]
#     |-- SPM conv branch on raw image -------> c1 [B, 64,256,256]
#                                               c2 [B,128,128,128]
#   output = [c1, c2, c3, c4]  ==  [64@256^2, 128@128^2, 256@64^2, 512@32^2]
#
# Notes:
#  * The high-res scales c1/c2 are GENUINE (conv branch reads the raw image), not
#    fabricated by upsampling the 64^2 ViT map.
#  * GTPE (context) is injected INSIDE the two transformer stages (token bias),
#    the same way CAFormer injects it into stage_3 / stage_4. It is sampled at 64^2
#    (loc downsampled first) so the 1024^2 "giant carpet" tensor never exists.
#  * DINOv3 is frozen; proj + stage3 + stage4 + SPM + context are trainable.
#  * DinoEncoderNoSPM (below) is the ablation without SPM: it returns only [c3, c4]
#    and the decoder does all the upsampling (--backbone=dinov3_nospm).

import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.context import ContextEncoder
from nets.meta_ops import MHSABlock


class MockViTBackbone(nn.Module):
  """Stand-in for a frozen DINOv3 ViT-L/16: patchify 1024 -> 64 (stride 16),
  one conv block. FOR LOCAL SHAPE/PLUMBING TESTS ONLY."""

  def __init__(self, embed_dim=1024, patch=16):
    super().__init__()
    self.embed_dim = embed_dim
    self.proj = nn.Conv2d(3, embed_dim, patch, stride=patch)  # 1024 -> 64
    self.blk = nn.Sequential(
        nn.Conv2d(embed_dim, embed_dim, 3, padding=1),
        nn.GELU(),
    )

  def forward(self, image):
    x = self.proj(image)   # [B, D, 64, 64]
    return self.blk(x)


class SPM(nn.Module):
  """Spatial Prior Module: a conv branch over the RAW image that produces genuine
  high-resolution features at stride 4 (256^2) and stride 8 (128^2). Channels stay
  small while resolution is high, so no 'giant carpet' / int32 overflow."""

  def __init__(self, out_channels=(64, 128)):
    super().__init__()
    c1, c2 = out_channels
    self.to_c1 = nn.Sequential(
        nn.Conv2d(3, 32, 3, stride=2, padding=1),   # 1024 -> 512
        nn.GroupNorm(8, 32), nn.GELU(),
        nn.Conv2d(32, c1, 3, stride=2, padding=1),   # 512 -> 256
        nn.GroupNorm(16, c1), nn.GELU(),
    )
    self.to_c2 = nn.Sequential(
        nn.Conv2d(c1, c2, 3, stride=2, padding=1),   # 256 -> 128
        nn.GroupNorm(16, c2), nn.GELU(),
    )

  def forward(self, image):
    c1 = self.to_c1(image)   # [B, 64, 256, 256]
    c2 = self.to_c2(c1)      # [B, 128, 128, 128]
    return c1, c2


class DinoEncoder(nn.Module):
  """Frozen DINOv3 + two trainable transformer stages (with GTPE injection) + SPM.
  Returns the 4-scale list [c1, c2, c3, c4] that the SegFormer / U-Net decoders
  expect: channels [64, 128, 256, 512] at resolutions [256^2, 128^2, 64^2, 32^2]."""

  def __init__(self, context="both", backbone=None,
               backbone_name="vit_large_patch16_dinov3.sat493m",
               pretrained=True, freeze=True,
               dim3=256, dim4=512, num_heads=8,
               depth3=2, depth4=2, grid=64, use_spm=True):
    super().__init__()
    self.use_spm = use_spm
    self.context = context
    self.grid = grid
    self.dim3, self.dim4 = dim3, dim4

    # --- frozen DINOv3 backbone (falls back to mock locally) ---
    if backbone is not None:
      self.backbone = backbone
      in_dim = getattr(backbone, "embed_dim", 1024)
    else:
      try:
        self.backbone = build_dinov3_backbone(backbone_name, pretrained, freeze)
        in_dim = self.backbone.embed_dim
        print(f"[dinov3] loaded {backbone_name} (embed_dim={in_dim}, frozen={freeze})")
      except Exception as e:
        print(f"[dinov3] WARNING: using MockViTBackbone ({type(e).__name__}: {e})")
        in_dim = 1024
        self.backbone = MockViTBackbone(embed_dim=in_dim)

    # --- project ViT 1024 -> 256 and norm, then feed Stage 3 as tokens ---
    self.proj = nn.Conv2d(in_dim, dim3, 1)
    self.proj_norm = nn.LayerNorm(dim3)

    # --- Transformer Stage 3: 64^2 -> 64^2 (all stride 1) ---
    self.stage3 = nn.ModuleList([
        MHSABlock(input_dim=dim3, output_dim=dim3, image_size=grid, stride=1,
                  num_heads=num_heads, extra_token_num=0)
        for _ in range(depth3)
    ])
    # --- Transformer Stage 4: 64^2 -> 32^2 (block 0 stride 2, rest stride 1) ---
    stage4 = [MHSABlock(input_dim=dim3, output_dim=dim4, image_size=grid, stride=2,
                        num_heads=num_heads, extra_token_num=0)]
    stage4 += [MHSABlock(input_dim=dim4, output_dim=dim4, image_size=grid // 2,
                         stride=1, num_heads=num_heads, extra_token_num=0)
               for _ in range(depth4 - 1)]
    self.stage4 = nn.ModuleList(stage4)

    # --- GTPE (context) injected as a token bias at each stage's resolution ---
    if context is not None:
      self.context_emb = ContextEncoder(context)
      self.ctx_conv3 = nn.Conv2d(64, dim3, 3, padding=1)   # -> 64^2, dim3
      self.ctx_conv4 = nn.Conv2d(64, dim4, 3, padding=1)   # -> 32^2, dim4

    # --- SPM: genuine high-res scales from the raw image (optional) ---
    if use_spm:
      self.spm = SPM(out_channels=(64, 128))

    # init trainable parts (NOT the frozen backbone / not SIREN context)
    trainable = [self.proj, self.proj_norm, self.stage3, self.stage4]
    if use_spm:
      trainable.append(self.spm)
    for m in trainable:
      m.apply(self._init_weights)
    if context is not None:
      self.ctx_conv3.apply(self._init_weights)
      self.ctx_conv4.apply(self._init_weights)

  @staticmethod
  def _init_weights(m):
    if isinstance(m, nn.Linear):
      nn.init.trunc_normal_(m.weight, std=.02)
      if m.bias is not None:
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
      nn.init.constant_(m.bias, 0)
      nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Conv2d):
      nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
      if m.bias is not None:
        nn.init.constant_(m.bias, 0)

  def _gtpe_biases(self, loc, time, device):
    """Return (bias3 [B,4096,dim3], bias4 [B,1024,dim4]) token biases, or (0, 0)."""
    if self.context is None or loc is None:
      zero = torch.tensor(0.0, device=device)
      return zero, zero
    loc_s = F.interpolate(loc, size=(self.grid, self.grid),
                          mode="bilinear", align_corners=False)
    fctx = self.context_emb(loc_s, time)                      # [B, 64, 64, 64]
    bias3 = self.ctx_conv3(fctx)                              # [B, dim3, 64, 64]
    bias3 = bias3.flatten(2).transpose(1, 2)                  # [B, 4096, dim3]
    bias4 = F.interpolate(self.ctx_conv4(fctx), size=(self.grid // 2, self.grid // 2),
                          mode="bilinear", align_corners=False)  # [B, dim4, 32, 32]
    bias4 = bias4.flatten(2).transpose(1, 2)                  # [B, 1024, dim4]
    return bias3, bias4

  def forward(self, inputs):
    image, loc, time = inputs
    c3, c4 = self._trunk(image, loc, time)
    c1, c2 = self.spm(image)                      # [B,64,256,256], [B,128,128,128]
    return [c1, c2, c3, c4]

  def _trunk(self, image, loc, time):
    """frozen DINOv3 -> proj -> Stage 3 (64^2) -> Stage 4 (32^2), GTPE in both.
    Returns c3 [B,256,64,64], c4 [B,512,32,32]."""
    B = image.shape[0]
    g = self.grid

    # DINOv3 (frozen) -> project -> tokens
    feat = self.backbone(image)                  # [B, in_dim, 64, 64]
    feat = self.proj(feat)                        # [B, dim3, 64, 64]
    x = feat.flatten(2).transpose(1, 2)          # [B, 4096, dim3]
    x = self.proj_norm(x)

    bias3, bias4 = self._gtpe_biases(loc, time, image.device)

    # Stage 3: 64^2 -> 64^2 (tokens, stride 1), GTPE each block
    for blk in self.stage3:
      x = blk(x, g, g, bias3)
    c3 = x.transpose(1, 2).reshape(B, self.dim3, g, g)        # [B, 256, 64, 64]

    # Stage 4: 64^2 -> 32^2 (block 0 patch-embeds the spatial map), GTPE each block
    x = c3
    for ind, blk in enumerate(self.stage4):
      if ind == 0:
        x = blk(x, g, g, bias4, [])              # stride 2: spatial in, extra_tokens=[]
      else:
        x = blk(x, g // 2, g // 2, bias4)        # stride 1: tokens
    c4 = x.transpose(1, 2).reshape(B, self.dim4, g // 2, g // 2)  # [B, 512, 32, 32]
    return c3, c4


class DinoEncoderNoSPM(DinoEncoder):
  """Ablation of DinoEncoder WITHOUT the SPM branch:

      image -> frozen DINOv3 (64^2) -> Stage 3 (64^2) -> Stage 4 (32^2) -> [c3, c4]

  Only the two genuine scales are returned. All upsampling back to 1024^2 happens in
  the decoder (nets/base.py:Decoder with 2 inputs: one skip at 64^2, no skips at
  128^2 / 256^2). Selected with `--backbone=dinov3_nospm`; cnn decoder only."""

  def __init__(self, context="both", **kwargs):
    super().__init__(context, use_spm=False, **kwargs)

  def forward(self, inputs):
    image, loc, time = inputs
    c3, c4 = self._trunk(image, loc, time)
    return [c3, c4]


def build_dinov3_backbone(name="vit_large_patch16_dinov3.sat493m",
                          pretrained=True, freeze=True, layer_index=-1):
  """Load the real frozen DINOv3 backbone (recent timm + gated HF weights).
  Returns a module mapping image[B,3,1024,1024] -> feature[B, embed_dim, 64, 64]."""
  import timm
  model = timm.create_model(name, pretrained=pretrained, num_classes=0)
  if freeze:
    for p in model.parameters():
      p.requires_grad = False
    model.eval()
  return _DinoV3Wrapper(model, freeze=freeze, layer_index=layer_index)


class _DinoV3Wrapper(nn.Module):
  """Adapts a timm DINOv3 ViT to emit a [B, D, 64, 64] feature map; applies the
  model's own mean/std normalization (dataset delivers images in [0, 1])."""

  def __init__(self, vit, freeze=True, layer_index=-1):
    super().__init__()
    self.vit = vit
    self.freeze = freeze
    self.layer_index = layer_index
    self.embed_dim = getattr(vit, "embed_dim",
                             getattr(vit, "num_features", 1024))
    cfg = getattr(vit, "pretrained_cfg", {}) or {}
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std = cfg.get("std", (0.229, 0.224, 0.225))
    self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
    self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

  def _extract(self, x):
    return self.vit.forward_intermediates(
        x, norm=True, output_fmt="NCHW",
        intermediates_only=True)[self.layer_index]

  def forward(self, image):
    x = (image - self.mean) / self.std
    if self.freeze:
      self.vit.eval()
      with torch.no_grad():
        return self._extract(x)
    return self._extract(x)


if __name__ == "__main__":
  # local CPU shape test with the mock backbone (no weights / no timm needed)
  B, S = 2, 1024
  image = torch.rand(B, 3, S, S)
  loc = torch.rand(B, 2, S, S)
  time = torch.rand(B, 2)

  enc = DinoEncoder(context="both", backbone=MockViTBackbone(embed_dim=1024))
  feats = enc([image, loc, time])
  print("DinoEncoder output (expect ch 64/128/256/512 at 256/128/64/32):")
  for f in feats:
    print("  ", tuple(f.shape))
