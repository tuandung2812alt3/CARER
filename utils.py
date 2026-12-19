import os
import re
import json
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

MAX_VISITS = 50
MAX_REASON_TOKENS = 2048
MAX_NOTE_TOKENS = 2048
NUM_WORKERS = 4

DATA_DIRS = {
    "mimic3": "data/mimic3",
    "mimic4": "data/mimic4",
}

BASE_LAB_NAMES = [
    "creatinine", "potassium", "sodium", "glucose", "blood_urea_nitrogen",
    "hemoglobin", "platelet_count", "white_blood_cells", "bicarbonate",
    "anion_gap", "albumin", "calcium_total", "chloride", "lactate",
    "pH", "troponin_t", "c_reactive_protein", "bands",
]

EXTRA_LAB_NAMES = [
    "hematocrit", "magnesium", "phosphate", "total_bilirubin", "eosinophils",
    "lymphocytes", "monocytes", "neutrophils", "po2", "calculated_total_co2",
    "oxygen_saturation",
]

ALL_LAB_NAMES = BASE_LAB_NAMES + EXTRA_LAB_NAMES

def clean_note_text(text: str) -> str:
    text = re.sub(r"\[\*\*.*?\*\*\]", " ", text)
    text = re.sub(r"[^a-zA-Z0-9.,;:!?/%()\- ]+", " ", text).lower()
    return re.sub(r"\s+", " ", text).strip()

class CARERDataset(Dataset):
    def __init__(self, data_path: str, icd_vocab: dict, lab_names: list,
                 race_vocab: dict, rationale_map: dict,
                 task: str = "diagnosis", extra_labs: dict = None):
        self.icd_vocab = icd_vocab
        self.num_codes = len(icd_vocab)
        self.lab_name2idx = {n: i for i, n in enumerate(lab_names)}
        self.num_labs = len(lab_names)
        self.extra_labs = extra_labs
        self.num_extra_labs = len(extra_labs["lab_names"]) if extra_labs is not None else 0
        self.total_labs = self.num_labs + self.num_extra_labs
        self.race_vocab = race_vocab
        self.rationale_map = rationale_map
        self.task = task

        with open(data_path) as f:
            self.patients = [json.loads(line) for line in f]

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        p = self.patients[idx]
        visits = p["input_visits"][:MAX_VISITS]
        nv = len(visits)
        t_max = MAX_VISITS

        icd = np.zeros((t_max, self.num_codes), dtype=np.float32)
        lab = np.zeros((t_max, self.total_labs), dtype=np.float32)
        lab_mask = np.zeros((t_max, self.total_labs), dtype=np.float32)
        mask = np.zeros(t_max, dtype=bool)
        mask[:nv] = True

        pid_int = int(p["patient_id"])
        for i, v in enumerate(visits):
            for c in v.get("icd9_codes", []):
                if c in self.icd_vocab:
                    icd[i, self.icd_vocab[c]] = 1.0
            for l in v.get("lab_values", []):
                if l["name"] in self.lab_name2idx:
                    li = self.lab_name2idx[l["name"]]
                    lab[i, li] = l.get("z_value", 0.0)
                    lab_mask[i, li] = 1.0
            if self.extra_labs is not None:
                pair = (pid_int, int(v["visit_id"]))
                ev = self.extra_labs["values"].get(pair)
                if ev is not None:
                    lab[i, self.num_labs:] = ev
                    lab_mask[i, self.num_labs:] = self.extra_labs["masks"][pair]

        dates = []
        for v in visits:
            try:
                dates.append(datetime.strptime(v["admit_time"], "%Y-%m-%d"))
            except (ValueError, KeyError):
                dates.append(None)

        dt_forward = np.zeros((t_max, 1), dtype=np.float32)
        for i in range(1, nv):
            if dates[i] is not None and dates[i - 1] is not None:
                dt_forward[i, 0] = max(0, (dates[i] - dates[i - 1]).days)
            else:
                dt_forward[i, 0] = 30.0

        dt_reverse = np.zeros((t_max, 1), dtype=np.float32)
        if nv >= 2 and dates[-1] is not None:
            for i in range(nv):
                if dates[i] is not None:
                    dt_reverse[i, 0] = max(0, (dates[-1] - dates[i]).days)
                else:
                    dt_reverse[i, 0] = 30.0 * (nv - 1 - i)

        d = visits[-1].get("demographics", {}) if visits else {}
        age = d.get("age", 0) / 100.0
        gender = [1.0, 0.0] if d.get("gender") == "M" else [0.0, 1.0]
        race_vec = np.zeros(len(self.race_vocab), dtype=np.float32)
        r = d.get("race", "").upper()
        if r in self.race_vocab:
            race_vec[self.race_vocab[r]] = 1.0
        demo = np.concatenate([[age], gender, race_vec]).astype(np.float32)

        labels = p.get("labels", {})
        if self.task == "heart_failure":
            tgt = np.array([labels.get("heart_failure", 0)], dtype=np.float32)
        else:
            tgt = np.zeros(self.num_codes, dtype=np.float32)
            for ci in labels.get("diagnosis_indices", []):
                if ci < self.num_codes:
                    tgt[ci] = 1.0

        rationale = self.rationale_map.get(str(pid_int), "No clinical reasoning available.")
        notes_list = [clean_note_text(v.get("clinical_notes", "")) for v in visits]
        notes_list = [n for n in notes_list if n]
        note_text = " ".join(notes_list) if notes_list else "no clinical notes available."

        return {
            "icd_seq": torch.from_numpy(icd),
            "lab_seq": torch.from_numpy(lab),
            "lab_mask": torch.from_numpy(lab_mask),
            "time_intervals": torch.from_numpy(dt_reverse),
            "elapsed_time": torch.from_numpy(dt_forward),
            "visit_mask": torch.from_numpy(mask),
            "demo": torch.from_numpy(demo),
            "targets": torch.from_numpy(tgt),
            "rationale_text": rationale,
            "note_text": note_text,
        }

def make_collate(tokenizer, use_notes: bool = True):
    def collate(batch):
        out = {
            "icd_seq": torch.stack([s["icd_seq"] for s in batch]),
            "lab_seq": torch.stack([s["lab_seq"] for s in batch]),
            "lab_mask": torch.stack([s["lab_mask"] for s in batch]),
            "time_intervals": torch.stack([s["time_intervals"] for s in batch]),
            "elapsed_time": torch.stack([s["elapsed_time"] for s in batch]),
            "visit_mask": torch.stack([s["visit_mask"] for s in batch]),
            "demo": torch.stack([s["demo"] for s in batch]),
            "targets": torch.stack([s["targets"] for s in batch]),
        }
        r_enc = tokenizer(
            [s["rationale_text"] for s in batch],
            padding=True, truncation=True, max_length=MAX_REASON_TOKENS, return_tensors="pt",
        )
        out["reason_ids"] = r_enc["input_ids"]
        out["reason_mask"] = r_enc["attention_mask"]

        if use_notes:
            n_enc = tokenizer(
                [s["note_text"] for s in batch],
                padding=True, truncation=True, max_length=MAX_NOTE_TOKENS, return_tensors="pt",
            )
            out["note_ids"] = n_enc["input_ids"]
            out["note_mask"] = n_enc["attention_mask"]
        return out

    return collate

def build_loaders(dataset: str, tokenizer, task: str, batch_size: int):
    out_dir = DATA_DIRS[dataset]
    use_notes = dataset == "mimic3"

    with open(os.path.join(out_dir, "icd9_vocab.json")) as f:
        icd_vocab = json.load(f)

    races = set()
    with open(os.path.join(out_dir, "train.jsonl")) as f:
        for line in f:
            for v in json.loads(line).get("input_visits", []):
                r = v.get("demographics", {}).get("race", "")
                if r:
                    races.add(r.upper())
    race_vocab = {r: i for i, r in enumerate(sorted(races))}

    rat_map = {}
    rat_path = os.path.join(out_dir, "rationales.jsonl")
    with open(rat_path) as f:
        for line in f:
            rec = json.loads(line)
            rat_map[str(rec["patient_id"])] = rec["rationale"]

    extra_labs = None
    extra_path = os.path.join(out_dir, "extra_labs_table6.pt")
    if dataset == "mimic3" and os.path.exists(extra_path):
        lab_names = BASE_LAB_NAMES
        extra_labs = torch.load(extra_path, map_location="cpu", weights_only=False)
        num_labs = len(lab_names) + len(extra_labs["lab_names"])
    else:
        lab_names = ALL_LAB_NAMES
        num_labs = len(lab_names)

    collate = make_collate(tokenizer, use_notes=use_notes)
    loaders = {}
    for split in ("train", "val", "test"):
        path = os.path.join(out_dir, f"{split}.jsonl")
        if not os.path.exists(path):
            continue
        ds = CARERDataset(path, icd_vocab, lab_names, race_vocab, rat_map, task=task, extra_labs=extra_labs)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=NUM_WORKERS,
            collate_fn=collate,
            pin_memory=True,
            persistent_workers=NUM_WORKERS > 0,
        )
        print(f"  {split:5s}: {len(ds):,} patients ({len(loaders[split])} batches)")

    demo_dim = 1 + 2 + len(race_vocab)
    return loaders, icd_vocab, num_labs, demo_dim, use_notes
