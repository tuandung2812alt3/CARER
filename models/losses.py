import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossViewAlignmentLoss(nn.Module):
    def forward(self, z_e: torch.Tensor, z_r: torch.Tensor) -> torch.Tensor:
        b = z_e.size(0)
        z_e = F.normalize(z_e, dim=-1)
        z_r = F.normalize(z_r, dim=-1)
        q_e = z_e @ z_e.t()
        q_r = z_r @ z_r.t()
        return torch.sum((q_e - q_r) ** 2) / (b * b)

class CARERLoss(nn.Module):
    def __init__(self, gamma: float = 1500.0, pos_weight: float = 1.0):
        super().__init__()
        self.gamma = gamma
        self.align = CrossViewAlignmentLoss()
        pw = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight != 1.0 else None
        self.register_buffer("pw", pw)

    def forward(self, logits, targets, z_e, z_r):
        pw = self.pw.to(logits.device) if self.pw is not None else None
        l_cls = F.binary_cross_entropy_with_logits(
            logits, targets.float(), pos_weight=pw, reduction="none"
        ).sum(dim=-1).mean()
        l_align = self.align(z_e, z_r)
        return {
            "total": l_cls + self.gamma * l_align,
            "cls": l_cls,
            "align": l_align,
        }
