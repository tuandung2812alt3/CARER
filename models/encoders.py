import torch
import torch.nn as nn
import torch.nn.functional as F

EMBED_DIM = 64
DROPOUT = 0.35
ICD_DROPOUT = 0.15
NUM_HEADS = 4
NUM_LAYERS = 1
LONGFORMER_NAME = "yikuan8/Clinical-Longformer"

class ICDSequenceEncoder(nn.Module):

    def __init__(self, num_codes: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.embed_dim = embed_dim
        self.code_proj = nn.Linear(num_codes, embed_dim)
        self.time_emb = nn.Sequential(
            nn.Linear(1, embed_dim), nn.Tanh(), nn.Linear(embed_dim, embed_dim)
        )
        self.ln_in = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(DROPOUT)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=NUM_HEADS,
            dim_feedforward=embed_dim * 2,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=NUM_LAYERS)
        self.local_attn = nn.Linear(embed_dim, 1)
        self.global_time_attn = nn.Sequential(
            nn.Linear(1, embed_dim), nn.Tanh(), nn.Linear(embed_dim, 1)
        )
        self.fusion_gate = nn.Linear(embed_dim * 2, 2)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, icd_seq, time_intervals, visit_mask):
        visit_mask_bool = visit_mask.bool()
        lengths = visit_mask_bool.sum(dim=1).long().clamp(min=1)
        t_eff = int(lengths.max().item())
        icd_seq = icd_seq[:, :t_eff]
        time_intervals = time_intervals[:, :t_eff]
        visit_mask_bool = visit_mask_bool[:, :t_eff]

        dt_s = torch.log1p(time_intervals.clamp(min=0)) / 5.0
        if self.training:
            icd_seq = F.dropout(icd_seq, p=ICD_DROPOUT, training=True)

        x = self.drop(self.ln_in(F.gelu(self.code_proj(icd_seq)) + self.time_emb(dt_s)))
        x = self.transformer(x, src_key_padding_mask=~visit_mask_bool)

        l_logits = self.local_attn(x).squeeze(-1).masked_fill(~visit_mask_bool, float("-inf"))
        g_logits = self.global_time_attn(dt_s).squeeze(-1).masked_fill(~visit_mask_bool, float("-inf"))
        h_local = (x * F.softmax(l_logits, dim=-1).unsqueeze(-1)).sum(dim=1)
        h_global = (x * F.softmax(g_logits, dim=-1).unsqueeze(-1)).sum(dim=1)
        eta = F.softmax(self.fusion_gate(torch.cat([h_local, h_global], dim=-1)), dim=-1)
        x_pooled = eta[:, 0:1] * h_local + eta[:, 1:2] * h_global
        return x_pooled + self.out(F.gelu(x_pooled))

class _TimeLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        combined = input_dim + hidden_dim
        self.Wi = nn.Linear(combined, hidden_dim)
        self.Wf = nn.Linear(combined, hidden_dim)
        self.Wo = nn.Linear(combined, hidden_dim)
        self.Wc = nn.Linear(combined, hidden_dim)
        self.W_decay = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_t, h, c, dt):
        c_short = torch.tanh(self.W_decay(c))
        discount = 1.0 / (torch.log(1.0 + dt.clamp(min=0)) + 1.0)
        c_adj = (c - c_short) + c_short * discount

        cat = torch.cat([x_t, h], dim=-1)
        i = torch.sigmoid(self.Wi(cat))
        f = torch.sigmoid(self.Wf(cat))
        o = torch.sigmoid(self.Wo(cat))
        g = torch.tanh(self.Wc(cat))

        c_new = f * c_adj + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new

class LabValueEncoder(nn.Module):
    def __init__(self, num_labs: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        inner = min(embed_dim, 64)
        self.inner = inner
        self.proj = nn.Linear(num_labs * 2, inner)
        self.cell = _TimeLSTMCell(inner, inner)
        self.out = nn.Linear(inner, embed_dim)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, lab_seq, time_intervals, visit_mask, lab_mask=None):
        t_eff = max(int(visit_mask.bool().sum(dim=1).max().item()), 1)
        lab_seq = lab_seq[:, :t_eff]
        time_intervals = time_intervals[:, :t_eff]
        visit_mask = visit_mask[:, :t_eff]
        if lab_mask is not None:
            lab_mask = lab_mask[:, :t_eff]
        else:
            lab_mask = torch.ones_like(lab_seq)

        bsz = lab_seq.size(0)
        dev = lab_seq.device
        x_in = torch.cat([lab_seq * lab_mask, lab_mask], dim=-1)
        x = self.drop(self.proj(x_in))
        h = torch.zeros(bsz, self.inner, device=dev)
        c = torch.zeros(bsz, self.inner, device=dev)

        for t in range(t_eff):
            h_new, c_new = self.cell(x[:, t], h, c, time_intervals[:, t])
            m = visit_mask[:, t].unsqueeze(-1).float()
            h = h_new * m + h * (1.0 - m)
            c = c_new * m + c * (1.0 - m)

        return self.out(h)

class DemographicEncoder(nn.Module):

    def __init__(self, input_dim: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        inner = min(embed_dim, 64)
        self.net = nn.Sequential(
            nn.Linear(input_dim, inner),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(inner, embed_dim),
        )

    def forward(self, x):
        return self.net(x)
