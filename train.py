import os
import math
import time
import argparse

import numpy as np
import torch
from transformers import AutoTokenizer

from metrics import compute_metrics
from models.carer import CARERModel
from models.encoders import LONGFORMER_NAME
from models.losses import CARERLoss
from utils import build_loaders

LR_TEXT_ENCODER = 3e-6
EPOCHS = 25
PATIENCE = 8
WARMUP_EPOCHS = 2
GRAD_CLIP = 1.0
SEED = 42
CHECKPOINT_DIR = "checkpoints"

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    tot = cls = ali = nb = 0.0
    use_amp = str(device).startswith("cuda")
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(batch)
            loss = criterion(out["logits"], batch["targets"], out["z_e"], out["z_r"])
        loss["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        tot += loss["total"].item()
        cls += loss["cls"].item()
        nb += 1.0
    return {"loss": tot / max(nb, 1.0), "cls": cls / max(nb, 1.0)}

@torch.no_grad()
def evaluate(model, loader, criterion, device, task: str):
    model.eval()
    tot = nb = 0.0
    all_tgt, all_sc = [], []
    use_amp = str(device).startswith("cuda")
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(batch)
            loss = criterion(out["logits"], batch["targets"], out["z_e"], out["z_r"])
        tot += loss["total"].item()
        nb += 1.0
        all_sc.append(torch.sigmoid(out["logits"].float()).cpu().numpy())
        all_tgt.append(batch["targets"].cpu().numpy())
    metrics = compute_metrics(np.concatenate(all_tgt), np.concatenate(all_sc), task)
    metrics["loss"] = tot / max(nb, 1.0)
    return metrics

def main():
    ap = argparse.ArgumentParser(description="Train CARER")
    ap.add_argument("--dataset", choices=["mimic3", "mimic4"], default="mimic3")
    ap.add_argument("--task", choices=["diagnosis", "heart_failure"], default="diagnosis")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--pos-weight", type=float, default=None)
    ap.add_argument("--embed-dim", type=int, default=64)
    args = ap.parse_args()

    gamma = args.gamma if args.gamma is not None else (1500.0 if args.task == "diagnosis" else 1.0)
    pos_weight = args.pos_weight if args.pos_weight is not None else (3.0 if args.task == "diagnosis" else 1.2)

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"CARER | dataset={args.dataset} task={args.task} device={device} "
        f"bs={args.batch_size} lr={args.lr} lr_text={LR_TEXT_ENCODER} "
        f"wd={args.weight_decay} gamma={gamma} pos_weight={pos_weight}"
    )

    tokenizer = AutoTokenizer.from_pretrained(LONGFORMER_NAME)
    loaders, icd_vocab, num_labs, demo_dim, use_notes = build_loaders(
        args.dataset, tokenizer, args.task, args.batch_size
    )
    num_classes = 1 if args.task == "heart_failure" else len(icd_vocab)

    model = CARERModel(
        num_icd_codes=len(icd_vocab),
        num_lab_items=num_labs,
        demo_input_dim=demo_dim,
        num_classes=num_classes,
        use_notes=use_notes,
        embed_dim=args.embed_dim,
    ).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_total:,} total, {n_train:,} trainable (embed_dim={args.embed_dim})")

    text_params = [p for n, p in model.named_parameters() if p.requires_grad and "reason_model" in n]
    main_params = [p for n, p in model.named_parameters() if p.requires_grad and "reason_model" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": main_params, "lr": args.lr},
            {"params": text_params, "lr": LR_TEXT_ENCODER},
        ],
        weight_decay=args.weight_decay,
    )

    total_steps = EPOCHS * len(loaders["train"])
    warmup_steps = WARMUP_EPOCHS * len(loaders["train"])

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    criterion = CARERLoss(gamma=gamma, pos_weight=pos_weight).to(device)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    suffix = f"_d{args.embed_dim}" if args.embed_dim != 64 else ""
    best_path = os.path.join(CHECKPOINT_DIR, f"best_{args.dataset}_{args.task}{suffix}.pt")
    metric_key = "F1" if args.task == "heart_failure" else "R@20"
    best_metric = -1e9
    patience_counter = 0

    for epoch in range(EPOCHS):
        t0 = time.time()
        tm = train_epoch(model, loaders["train"], criterion, optimizer, scheduler, device)
        vm = evaluate(model, loaders["val"], criterion, device, args.task)
        cur = vm[metric_key]
        val_str = "  ".join(f"{k}={v}" for k, v in vm.items() if k != "loss")
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} [{time.time() - t0:.1f}s] | "
            f"Train loss={tm['loss']:.4f} (cls={tm['cls']:.4f}, align={tm['align']:.4f}) | "
            f"Val {val_str}"
        )
        if cur > best_metric:
            best_metric = cur
            patience_counter = 0
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "val": vm}, best_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    test_m = evaluate(model, loaders["test"], criterion, device, args.task)
    print(f"\nTest results ({args.dataset} / {args.task}):")
    for k, v in test_m.items():
        if k != "loss":
            print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
