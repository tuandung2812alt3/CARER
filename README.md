# CARER

Implementation of **CARER** (*ClinicAl Reasoning-Enhanced Representation for Temporal Health Risk Prediction*, EMNLP 2024).

## Repository Layout
- `preprocess.py` — Preprocess MIMIC-III and MIMIC-IV.
- `prepare_rationales.py` — PrimeKG document retrieval +  CoT prompt / GPT rationale generation.
- `models/encoders.py` — Separate encoders for modalities.
- `models/carer.py` — Main model.
- `models/losses.py` — Cross-view alignment loss + BCE.
- `metrics.py` — Evaluation metrics.
- `utils.py` — Dataset & DataLoader builders.
- `train.py` — End-to-end training script.

---

## 1. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 2. Prepare Raw Data

Place the raw files under `data/` as follows:

### A. PrimeKG (`data/primekg/`)
Download `disease_features.csv` from [PrimeKG on Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/IXA7BM) (or via curl):
```bash
mkdir -p data/primekg
curl -sSL -A "Mozilla/5.0" "https://dataverse.harvard.edu/api/access/datafile/6180618?format=original" \
  -o data/primekg/disease_features.csv
```

### B. MIMIC-III (`data/mimic3_raw/`)
Download [MIMIC-III v1.4](https://physionet.org/content/mimiciii/) from PhysioNet and place these files in `data/mimic3_raw/`:
- `ADMISSIONS.csv.gz`
- `PATIENTS.csv.gz`
- `DIAGNOSES_ICD.csv.gz`
- `D_ICD_DIAGNOSES.csv.gz`
- `LABEVENTS.csv.gz`
- `NOTEEVENTS.csv.gz`

### C. MIMIC-IV (`data/mimic4_raw/`)
Download the `hosp/` tables from [MIMIC-IV](https://physionet.org/content/mimiciv/) on PhysioNet (or export them from Google BigQuery `physionet-data.mimiciv_*_hosp`) and place these files in `data/mimic4_raw/`:
- `admissions.csv.gz`
- `patients.csv.gz`
- `diagnoses_icd.csv.gz`
- `d_icd_diagnoses.csv.gz`
- `labevents.csv.gz`
- `d_labitems.csv.gz`

---

## 3. Preprocess Datasets
```bash
# MIMIC-III (all eligible >=2-visit patients, includes non-discharge clinical notes)
python preprocess.py --dataset mimic3 --raw-dir data/mimic3_raw --out-dir data/mimic3

# MIMIC-IV (ICD-10 -> ICD-9, excludes notes)
python preprocess.py --dataset mimic4 --raw-dir data/mimic4_raw --out-dir data/mimic4 --sample-n 9000
```

---

## 4. PrimeKG Retrieval & GPT Rationales

### Option A: OpenAI Batch API (50% cheaper, recommended)
```bash
export OPENAI_API_KEY="sk-..."

# MIMIC-III (include clinical notes in prompts)
python prepare_rationales.py --data-dir data/mimic3 --mode prompts --include-notes
python prepare_rationales.py --data-dir data/mimic3 --mode batch-submit
# Once completed:
python prepare_rationales.py --data-dir data/mimic3 --mode batch-download

# MIMIC-IV (structured EHR + PrimeKG docs)
python prepare_rationales.py --data-dir data/mimic4 --mode prompts
python prepare_rationales.py --data-dir data/mimic4 --mode batch-submit
# Once completed:
python prepare_rationales.py --data-dir data/mimic4 --mode batch-download
```

### Option B: Direct OpenAI API
```bash
export OPENAI_API_KEY="sk-..."
python prepare_rationales.py --data-dir data/mimic3 --mode generate --include-notes
python prepare_rationales.py --data-dir data/mimic4 --mode generate
```

Both options produce `data/<dataset>/rationales.jsonl`.

---

## 5. Train & Evaluate
`embed_dim` defaults to `64`; pass `--embed-dim 384` for Full Diagnosis Prediction.

```bash
# MIMIC-III Full Diagnosis
python train.py --dataset mimic3 --task diagnosis --embed-dim 384 

# MIMIC-III Heart Failure
python train.py --dataset mimic3 --task heart_failure

# MIMIC-IV Full Diagnosis
python train.py --dataset mimic4 --task diagnosis --embed-dim 384 

# MIMIC-IV Heart Failure
python train.py --dataset mimic4 --task heart_failure
```
