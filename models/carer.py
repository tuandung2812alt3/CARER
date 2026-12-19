import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from models.encoders import (
    EMBED_DIM,
    DROPOUT,
    LONGFORMER_NAME,
    ICDSequenceEncoder,
    LabValueEncoder,
    DemographicEncoder,
)

HIDDEN_DIM = 256
ATTN_HEADS = 8
FREEZE_REASON_LAYERS = 9

class _AttentionPooling(nn.Module):

    def __init__(self, q_dim: int, kv_dim: int, out_dim: int):
        super().__init__()
        self.num_heads = ATTN_HEADS
        self.head_dim = max(out_dim // ATTN_HEADS, 32)
        inner = self.num_heads * self.head_dim
        self.Wq = nn.Linear(q_dim, inner)
        self.Wk = nn.Linear(kv_dim, inner)
        self.Wv = nn.Linear(kv_dim, inner)
        self.Wo = nn.Linear(inner, out_dim)
        self.drop = nn.Dropout(DROPOUT)
        self.scale = self.head_dim ** 0.5

    def forward(self, z_q, kv_tokens, mask=None):
        bsz, seq_len, _ = kv_tokens.shape
        h, d = self.num_heads, self.head_dim
        q = self.Wq(z_q).view(bsz, 1, h, d).transpose(1, 2)
        k = self.Wk(kv_tokens).view(bsz, seq_len, h, d).transpose(1, 2)
        v = self.Wv(self.drop(kv_tokens)).view(bsz, seq_len, h, d).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask[:, None, None, :] == 0, float("-inf"))
        w = F.softmax(scores, dim=-1)
        out = torch.matmul(w, v).squeeze(2).reshape(bsz, h * d)
        return self.Wo(self.drop(out))

class CARERModel(nn.Module):
    def __init__(self, num_icd_codes: int, num_lab_items: int,
                 demo_input_dim: int, num_classes: int,
                 use_notes: bool = True, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.use_notes = use_notes
        self.embed_dim = embed_dim
        hidden_dim = max(HIDDEN_DIM, embed_dim)

        self.icd_enc = ICDSequenceEncoder(num_icd_codes, embed_dim=embed_dim)
        self.lab_enc = LabValueEncoder(num_lab_items, embed_dim=embed_dim)
        self.demo_enc = DemographicEncoder(demo_input_dim, embed_dim=embed_dim)

        self.reason_model = AutoModel.from_pretrained(LONGFORMER_NAME, use_safetensors=True)
        self.reason_hidden = self.reason_model.config.hidden_size
        for p in self.reason_model.embeddings.parameters():
            p.requires_grad = False
        for i in range(min(FREEZE_REASON_LAYERS, len(self.reason_model.encoder.layer))):
            for p in self.reason_model.encoder.layer[i].parameters():
                p.requires_grad = False

        if use_notes:
            self.note_attn_pool = _AttentionPooling(embed_dim, self.reason_hidden, embed_dim)
            self.note_proj = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(DROPOUT),
                nn.Linear(embed_dim, embed_dim),
            )

        self.ln_i = nn.LayerNorm(embed_dim)
        self.ln_v = nn.LayerNorm(embed_dim)
        self.ln_d = nn.LayerNorm(embed_dim)
        self.ln_n = nn.LayerNorm(embed_dim)
        self.ln_e = nn.LayerNorm(hidden_dim)
        self.ln_fr = nn.LayerNorm(hidden_dim)
        self.w_i = nn.Parameter(torch.tensor(1.0))
        self.w_v = nn.Parameter(torch.tensor(0.2))
        self.w_d = nn.Parameter(torch.tensor(0.2))
        self.w_n = nn.Parameter(torch.tensor(0.2))
        self.w_e = nn.Parameter(torch.tensor(1.0))
        self.w_r = nn.Parameter(torch.tensor(0.35))

        self.struct_proj = nn.Linear(embed_dim, hidden_dim) if embed_dim != hidden_dim else nn.Identity()
        self.reason_drop = nn.Dropout(DROPOUT)
        self.reason_cls_proj = nn.Linear(self.reason_hidden, hidden_dim)
        self.attn_pool = _AttentionPooling(hidden_dim, self.reason_hidden, hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(DROPOUT),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, batch: dict) -> dict:
        z_i = self.w_i * self.ln_i(self.icd_enc(batch["icd_seq"], batch["time_intervals"], batch["visit_mask"]))
        z_v = self.w_v * self.ln_v(self.lab_enc(batch["lab_seq"], batch["elapsed_time"], batch["visit_mask"], batch.get("lab_mask")))
        z_d = self.w_d * self.ln_d(self.demo_enc(batch["demo"]))
        z_s = z_i + z_v + z_d

        if self.use_notes and "note_ids" in batch:
            note_out = self.reason_model(
                input_ids=batch["note_ids"],
                attention_mask=batch["note_mask"],
            )
            z_fn = self.note_attn_pool(z_s, note_out.last_hidden_state, batch["note_mask"])
            z_s = z_s + self.w_n * self.ln_n(self.note_proj(z_fn))

        z_e = self.ln_e(self.struct_proj(z_s))

        r_out = self.reason_model(
            input_ids=batch["reason_ids"],
            attention_mask=batch["reason_mask"],
        )
        r_hidden = r_out.last_hidden_state
        r_mask_f = batch["reason_mask"].unsqueeze(-1).to(dtype=r_hidden.dtype)
        r_mean = (r_hidden * r_mask_f).sum(dim=1) / r_mask_f.sum(dim=1).clamp(min=1.0)
        z_r = self.reason_cls_proj(0.5 * r_hidden[:, 0] + 0.5 * r_mean)

        z_fr = self.ln_fr(self.attn_pool(z_e, self.reason_drop(r_hidden), batch["reason_mask"]))
        if self.training:
            drop_r = (torch.rand(z_e.size(0), 1, device=z_e.device) < 0.10).to(z_fr.dtype)
            z_fr_in = z_fr * (1.0 - drop_r) / 0.90
        else:
            z_fr_in = z_fr

        z = self.w_e * z_e + self.w_r * z_fr_in + 0.5 * self.fusion(torch.cat([z_e, z_fr_in], dim=-1))
        logits = self.classifier(z)
        return {"logits": logits, "z_e": z_e, "z_r": z_r}
