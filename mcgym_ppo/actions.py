"""Factorized Minecraft PvP action spaces (Sword, Axe, DiaPot) and zero-copy GPU decoder.

Base 8 heads (Sword):
  0: forward     (3)  -> {-1 (S), 0, +1 (W)}
  1: strafe      (3)  -> {-1 (D), 0, +1 (A)}
  2: jump        (2)  -> {0, 1}
  3: sprint      (2)  -> {0, 1}
  4: sneak       (2)  -> {0, 1}
  5: attack      (2)  -> {0, 1}
  6: delta_yaw   (11) -> fine & coarse symmetric yaw bins in degrees/tick
  7: delta_pitch (7)  -> fine & coarse symmetric pitch bins in degrees/tick

Multi-kit extension (+2 heads for Axe & DiaPot):
  8: use_item    (2)  -> {0, 1} (Right-click: Shield / Bow / Crossbow / Splash Potion / Eat)
  9: item_slot   (4 for Axe, 5 for DiaPot) -> hotbar slot selection
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch

SWORD_NVEC: Tuple[int, ...]  = (3, 3, 2, 2, 2, 2, 11, 7)
AXE_NVEC: Tuple[int, ...]    = (3, 3, 2, 2, 2, 2, 11, 7, 2, 4)
DIAPOT_NVEC: Tuple[int, ...] = (3, 3, 2, 2, 2, 2, 11, 7, 2, 5)

KIT_NVEC: Dict[str, Tuple[int, ...]] = {
    "sword":  SWORD_NVEC,
    "axe":    AXE_NVEC,
    "diapot": DIAPOT_NVEC,
}

SWORD_NUM_HEADS: int = len(SWORD_NVEC)
SWORD_LOGIT_DIM: int = sum(SWORD_NVEC)  # 32

YAW_BINS_DEG: Tuple[float, ...] = (
    -40.0, -20.0, -10.0, -4.0, -1.5, 0.0, 1.5, 4.0, 10.0, 20.0, 40.0
)
PITCH_BINS_DEG: Tuple[float, ...] = (
    -20.0, -8.0, -2.5, 0.0, 2.5, 8.0, 20.0
)
AXIS_VALS: Tuple[int, ...] = (-1, 0, 1)


def get_kit_nvec(kit: str) -> Tuple[int, ...]:
    return KIT_NVEC.get(kit.lower(), SWORD_NVEC)


class GPUActionDecoder:
    """Decodes factorized int16 action indices [M, H] directly into MCSim's GPU buffers
    (`int8[M, 8]` discrete + `float32[M, 2]` aim) with zero host syncs and full CUDA Graph safety."""

    def __init__(self, device: torch.device, kit: str = "sword"):
        self.device = device
        self.kit = kit.lower()
        self.nvec = get_kit_nvec(self.kit)
        self.has_items = len(self.nvec) >= 10
        self.axis_lut = torch.tensor(AXIS_VALS, dtype=torch.int8, device=device)
        self.yaw_lut = torch.tensor(YAW_BINS_DEG, dtype=torch.float32, device=device)
        self.pitch_lut = torch.tensor(PITCH_BINS_DEG, dtype=torch.float32, device=device)

    def decode_into(
        self,
        actions: torch.Tensor,
        out_discrete: torch.Tensor,
        out_aim: torch.Tensor,
    ) -> None:
        """Write decoded MCSim controls in-place into pre-allocated GPU buffers.

        Args:
            actions:      int16/int64 [M, 8 or 10]
            out_discrete: int8        [M, 8]
            out_aim:      float32     [M, 2]
        """
        a = actions.long()
        out_discrete[:, 0].copy_(self.axis_lut.index_select(0, a[:, 0]))
        out_discrete[:, 1].copy_(self.axis_lut.index_select(0, a[:, 1]))
        out_discrete[:, 2].copy_(a[:, 2].to(torch.int8))
        out_discrete[:, 3].copy_(a[:, 3].to(torch.int8))
        out_discrete[:, 4].copy_(a[:, 4].to(torch.int8))
        out_discrete[:, 5].copy_(a[:, 5].to(torch.int8))
        if self.has_items:
            out_discrete[:, 6].copy_(a[:, 8].to(torch.int8))
            out_discrete[:, 7].copy_(a[:, 9].to(torch.int8))
        else:
            out_discrete[:, 6].zero_()
            out_discrete[:, 7].zero_()

        out_aim[:, 0].copy_(self.yaw_lut.index_select(0, a[:, 6]))
        out_aim[:, 1].copy_(self.pitch_lut.index_select(0, a[:, 7]))

    def decode(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m = actions.shape[0]
        disc = torch.empty((m, 8), dtype=torch.int8, device=self.device)
        aim = torch.empty((m, 2), dtype=torch.float32, device=self.device)
        self.decode_into(actions, disc, aim)
        return disc, aim
