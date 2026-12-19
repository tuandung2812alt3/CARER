import os
import json
import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

MIN_VISITS = 2
MAX_ICD_PER_VISIT = 50
MAX_NOTE_CHARS = 4096
SEED = 42

LAB_SPECS = [
    (50912, "creatinine",           "mg/dL",  0.6,  1.2,   0.1,  30.0),
    (50971, "potassium",            "mEq/L",  3.5,  5.0,   1.0,  10.0),
    (50983, "sodium",               "mEq/L",  136,  145,   100,  180),
    (50931, "glucose",              "mg/dL",  70,   100,   10,   1500),
    (51006, "blood_urea_nitrogen",  "mg/dL",  7,    20,    1,    200),
    (51222, "hemoglobin",           "g/dL",   12.0, 17.5,  1.0,  25.0),
    (51265, "platelet_count",       "K/uL",   150,  400,   5,    2000),
    (51301, "white_blood_cells",    "K/uL",   4.5,  11.0,  0.1,  200),
    (50882, "bicarbonate",          "mEq/L",  22,   29,    5,    50),
    (50868, "anion_gap",            "mEq/L",  8,    12,    0,    40),
    (50862, "albumin",              "g/dL",   3.5,  5.5,   0.5,  7.0),
    (50893, "calcium_total",        "mg/dL",  8.5,  10.5,  4.0,  16.0),
    (50902, "chloride",             "mEq/L",  96,   106,   70,   140),
    (50813, "lactate",              "mmol/L", 0.5,  2.2,   0.1,  30.0),
    (50820, "pH",                   "",       7.35, 7.45,  6.5,  8.0),
    (51003, "troponin_t",           "ng/mL",  0.0,  0.01,  0.0,  50.0),
    (50889, "c_reactive_protein",   "mg/L",   0.0,  10.0,  0.0,  500.0),
    (51144, "bands",                "%",      0,    5,     0,    100),
    (51221, "hematocrit",           "%",      36.0, 50.0,  5.0,  75.0),
    (50960, "magnesium",            "mg/dL",  1.7,  2.2,   0.3,  10.0),
    (50970, "phosphate",            "mg/dL",  2.5,  4.5,   0.3,  20.0),
    (50885, "total_bilirubin",      "mg/dL",  0.1,  1.2,   0.0,  60.0),
    (51200, "eosinophils",          "%",      0.0,  6.0,   0.0,  100.0),
    (51244, "lymphocytes",          "%",      20.0, 40.0,  0.0,  100.0),
    (51254, "monocytes",            "%",      2.0,  8.0,   0.0,  100.0),
    (51256, "neutrophils",          "%",      40.0, 75.0,  0.0,  100.0),
    (50821, "po2",                  "mmHg",   75.0, 100.0, 10.0, 700.0),
    (50804, "calculated_total_co2", "mEq/L",  23.0, 29.0,  2.0,  60.0),
    (50817, "oxygen_saturation",    "%",      95.0, 100.0, 20.0, 100.0),
]

LAB_BY_ID = {
    s[0]: {"name": s[1], "unit": s[2], "low": s[3], "high": s[4], "bounds": (s[5], s[6])}
    for s in LAB_SPECS
}

def read_table(raw_dir: str, stem: str, **kwargs) -> pd.DataFrame:
    for cand in (f"{stem}.csv.gz", f"{stem}.csv", f"{stem.upper()}.csv.gz", f"{stem.upper()}.csv"):
        p = os.path.join(raw_dir, cand)
        if os.path.exists(p):
            df = pd.read_csv(p, low_memory=False, **kwargs)
            df.columns = [c.lower() for c in df.columns]
            return df
    raise FileNotFoundError(f"Could not find {stem}.csv(.gz) in {raw_dir}")

def normalize_race(raw: str) -> str:
    s = str(raw).strip().upper()
    if "WHITE" in s or "PORTUGUESE" in s:
        return "WHITE"
    if "BLACK" in s or "AFRICAN" in s:
        return "BLACK"
    if "HISPANIC" in s or "LATINO" in s or "SOUTH AMERICAN" in s:
        return "HISPANIC"
    if "ASIAN" in s:
        return "ASIAN"
    if s in ("UNKNOWN", "UNKNOWN/NOT SPECIFIED", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER", "NAN", ""):
        return "UNKNOWN"
    return "OTHER"

def load_icd_and_visits(dataset: str, raw_dir: str):
    adm = read_table(raw_dir, "admissions")
    pat = read_table(raw_dir, "patients")
    diag = read_table(raw_dir, "diagnoses_icd", dtype=str)
    d_icd = read_table(raw_dir, "d_icd_diagnoses", dtype=str)

    adm["admittime"] = pd.to_datetime(adm["admittime"])
    adm["dischtime"] = pd.to_datetime(adm["dischtime"], errors="coerce")
    adm["subject_id"] = adm["subject_id"].astype(int)
    adm["hadm_id"] = adm["hadm_id"].astype(int)
    pat["subject_id"] = pat["subject_id"].astype(int)

    race_col = "ethnicity" if "ethnicity" in adm.columns else "race"
    merged = adm[["subject_id", "hadm_id", "admittime", "dischtime", race_col]].merge(pat, on="subject_id", how="inner")
    merged["race_norm"] = merged[race_col].map(normalize_race)

    if dataset == "mimic3":
        merged["dob"] = pd.to_datetime(merged["dob"], errors="coerce")
        age = ((merged["admittime"] - merged["dob"]).dt.days / 365.25).fillna(0)
        icd_col = "icd9_code"
        icd_lookup = dict(zip(d_icd["icd9_code"].str.strip(), d_icd["long_title"].fillna("")))
        diag = diag.dropna(subset=[icd_col, "hadm_id"]).copy()
        diag["icd9"] = diag[icd_col].str.strip()
    else:
        from icdmappings import Mapper
        age = merged["anchor_age"].astype(float) + (merged["admittime"].dt.year - merged["anchor_year"].astype(int))
        d9 = d_icd[d_icd["icd_version"] == "9"]
        icd_lookup = dict(zip(d9["icd_code"].str.strip(), d9["long_title"].fillna("")))
        diag = diag.dropna(subset=["icd_code", "hadm_id"]).copy()
        diag["icd_code"] = diag["icd_code"].str.strip()
        mapper = Mapper()
        u10 = diag.loc[diag["icd_version"] == "10", "icd_code"].unique()
        m10 = {c: mapped.strip() for c in u10 for mapped in [mapper.map(c, source="icd10", target="icd9")] if mapped and mapped != "NoDx"}
        diag["icd9"] = diag["icd_code"].where(diag["icd_version"] != "10", diag["icd_code"].map(m10))
        diag = diag.dropna(subset=["icd9"]).copy()

    merged["age"] = age.clip(0, 90).astype(int)
    diag["subject_id"] = diag["subject_id"].astype(int)
    diag["hadm_id"] = diag["hadm_id"].astype(int)
    if "seq_num" in diag.columns:
        diag["seq_num"] = pd.to_numeric(diag["seq_num"], errors="coerce").fillna(999)
        diag = diag.sort_values(["subject_id", "hadm_id", "seq_num"])
    diag = diag.drop_duplicates(subset=["subject_id", "hadm_id", "icd9"])

    valid_hadms = set(diag["hadm_id"].unique())
    merged = merged[merged["hadm_id"].isin(valid_hadms)].sort_values(["subject_id", "admittime", "hadm_id"])
    return merged, diag, icd_lookup

def main():
    ap = argparse.ArgumentParser(description="Preprocess MIMIC-III or MIMIC-IV for CARER")
    ap.add_argument("--dataset", choices=["mimic3", "mimic4"], required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sample-n", type=int, default=0, help="Randomly sample N eligible patients (0 = keep all)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    merged, diag, icd_lookup = load_icd_and_visits(args.dataset, args.raw_dir)
    vc = merged.groupby("subject_id")["hadm_id"].nunique()
    eligible_all = np.array(sorted(vc[vc >= MIN_VISITS].index.tolist()))

    if args.sample_n > 0 and args.sample_n < len(eligible_all):
        chosen = np.sort(np.random.RandomState(SEED).choice(eligible_all, size=args.sample_n, replace=False))
    else:
        chosen = eligible_all
    eligible = set(int(p) for p in chosen)
    merged = merged[merged["subject_id"].isin(eligible)]
    target_hadms = set(merged["hadm_id"].tolist())

    diag_idx = defaultdict(list)
    for (pid, hadm), grp in diag[diag["subject_id"].isin(eligible)].groupby(["subject_id", "hadm_id"])["icd9"]:
        diag_idx[(int(pid), int(hadm))] = list(grp)[:MAX_ICD_PER_VISIT]

    note_idx = defaultdict(list)
    if args.dataset == "mimic3":
        notes = read_table(args.raw_dir, "noteevents")
        notes["category"] = notes["category"].astype(str).str.strip()
        keep = {"Nursing", "Nursing/other", "Physician", "Radiology", "ECG"}
        notes = notes[notes["category"].isin(keep) & notes["hadm_id"].isin(target_hadms)].dropna(subset=["text"])
        for (pid, hadm), grp in notes.groupby(["subject_id", "hadm_id"])["text"]:
            note_idx[(int(pid), int(hadm))] = list(grp)

    lab_chunks = []
    lab_path = next(
        os.path.join(args.raw_dir, c)
        for c in ("labevents.csv.gz", "labevents.csv", "LABEVENTS.csv.gz", "LABEVENTS.csv")
        if os.path.exists(os.path.join(args.raw_dir, c))
    )
    for chunk in pd.read_csv(lab_path, chunksize=2_000_000, low_memory=False):
        chunk.columns = [c.lower() for c in chunk.columns]
        sub = chunk[
            chunk["subject_id"].isin(eligible)
            & chunk["hadm_id"].isin(target_hadms)
            & chunk["itemid"].isin(LAB_BY_ID)
            & chunk["valuenum"].notna()
        ][["subject_id", "hadm_id", "itemid", "valuenum"]]
        if len(sub) > 0:
            lab_chunks.append(sub)

    lab_idx = defaultdict(list)
    if lab_chunks:
        ldf = pd.concat(lab_chunks, ignore_index=True)
        ldf["subject_id"] = ldf["subject_id"].astype(int)
        ldf["hadm_id"] = ldf["hadm_id"].astype(int)
        for row in ldf.groupby(["subject_id", "hadm_id", "itemid"])["valuenum"].median().reset_index().itertuples(index=False):
            spec = LAB_BY_ID[int(row.itemid)]
            val = float(np.clip(float(row.valuenum), *spec["bounds"]))
            lab_idx[(int(row.subject_id), int(row.hadm_id))].append((spec["name"], val, spec["unit"], spec["low"], spec["high"]))

    all_pids = np.array(sorted(eligible))
    np.random.RandomState(SEED).shuffle(all_pids)
    n_tr, n_va = int(len(all_pids) * 0.7), int(len(all_pids) * 0.1)
    train_pids = set(all_pids[:n_tr].tolist())
    split_map = {p: "train" for p in all_pids[:n_tr]}
    split_map.update({p: "val" for p in all_pids[n_tr:n_tr + n_va]})
    split_map.update({p: "test" for p in all_pids[n_tr + n_va:]})

    train_vals = defaultdict(list)
    for (pid, _), labs in lab_idx.items():
        if pid in train_pids:
            for name, val, *_ in labs:
                train_vals[name].append(val)
    lab_stats = {
        name: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
        for name, v in train_vals.items()
    }
    with open(os.path.join(args.out_dir, "lab_stats.json"), "w") as f:
        json.dump(lab_stats, f, indent=2)

    p_visits = defaultdict(list)
    for row in merged.itertuples(index=False):
        pid, hadm = int(row.subject_id), int(row.hadm_id)
        codes = diag_idx.get((pid, hadm), [])
        names = [icd_lookup.get(c, c) for c in codes]
        labs_out = []
        for name, val, unit, lo, hi in lab_idx.get((pid, hadm), []):
            st = lab_stats.get(name, {})
            z = round((val - st["mean"]) / st["std"], 4) if st.get("std", 0) > 0 else 0.0
            fl = "low" if val < lo else ("high" if val > hi else "normal")
            labs_out.append({
                "name": name, "value": round(val, 4), "z_value": z, "unit": unit, "flag": fl,
                "verbalized": f"{fl} {name.replace('_', ' ')}, {val:.1f} {unit}".strip(),
            })
        raw_notes = note_idx.get((pid, hadm), [])
        p_visits[pid].append({
            "visit_id": hadm,
            "admit_time": row.admittime.strftime("%Y-%m-%d"),
            "icd9_codes": codes,
            "icd9_names": names,
            "lab_values": labs_out,
            "demographics": {"age": int(row.age), "gender": str(row.gender), "race": str(row.race_norm)},
            "clinical_notes": (" ".join(raw_notes))[:MAX_NOTE_CHARS] if raw_notes else "",
        })

    cc = Counter(c for visits in p_visits.values() for v in visits[:-1] for c in v["icd9_codes"])
    icd_vocab = {c: i for i, (c, cnt) in enumerate(cc.most_common()) if cnt >= 5}
    with open(os.path.join(args.out_dir, "icd9_vocab.json"), "w") as f:
        json.dump(icd_vocab, f, indent=2)

    split_ids = {"train": [], "val": [], "test": []}
    writers = {s: open(os.path.join(args.out_dir, f"{s}.jsonl"), "w") for s in ("train", "val", "test")}
    with open(os.path.join(args.out_dir, "patients.jsonl"), "w") as fall:
        for pid in sorted(p_visits):
            visits = p_visits[pid]
            if len(visits) < 2:
                continue
            label_v = visits[-1]
            rec = {
                "patient_id": pid,
                "input_visits": visits[:-1],
                "label_visit": label_v,
                "labels": {
                    "heart_failure": int(any(c.startswith("428") for c in label_v["icd9_codes"])),
                    "diagnosis_codes": label_v["icd9_codes"],
                    "diagnosis_indices": [icd_vocab[c] for c in label_v["icd9_codes"] if c in icd_vocab],
                },
            }
            line = json.dumps(rec) + "\n"
            fall.write(line)
            s = split_map[pid]
            split_ids[s].append(pid)
            writers[s].write(line)
    for w in writers.values():
        w.close()
    with open(os.path.join(args.out_dir, "split.json"), "w") as f:
        json.dump(split_ids, f, indent=2)

    print(f"Done ({args.dataset}) -> {args.out_dir}: vocab={len(icd_vocab):,}, "
          + ", ".join(f"{k}={len(v):,}" for k, v in split_ids.items()))

if __name__ == "__main__":
    main()
