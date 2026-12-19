import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

MEDCPT_ARTICLE = "ncbi/MedCPT-Article-Encoder"
MEDCPT_QUERY = "ncbi/MedCPT-Query-Encoder"
LLM_MODEL = "gpt-3.5-turbo"
TOP_K_PER_QUERY = 2
SIM_THRESHOLD = 0.65
MAX_DOCS_PER_VISIT = 10
DOCS_CHAR_BUDGET = 8000

INSTRUCTION_TEMPLATE = (
    "You are given a list of hospital admissions information of a patient, "
    "sorted by admissions time. The information includes the patient's "
    "demographic, diagnoses and lab values. "
    "You are required to summarize the health status and progression of "
    "that patient visit by visit in less than 2000 words.\n\n"
    "1. Visit-level reasoning: First, analyze the information from each "
    "visit separately. Look through their diagnosed diseases and summarize "
    "the main conditions they are suffering from. Next, take a look at some "
    "of the lab values, pay attention to abnormal or fluctuating lab values, "
    "generate knowledge on the typical range of those lab values, and what "
    "the patients' results indicate about their health.\n\n"
    "2. Progression Reasoning: Afterward, summarize and analyze the health "
    "progression of the patient's in-between visits. Pay attention to which "
    "types of conditions are persistent, which types of conditions are cured, "
    "which types are emerging, and the progression of lab values, especially "
    "abnormal ones, and generate reasoning on what those progressions mean "
    "to their health condition. Finally, draw the most important conclusions "
    "on the patients' health state.\n\n"
    "Structure your answer in the following format:\n"
    "[Start Visit-level reasoning]\n"
    "- Visit 1 (Reasoning on visit 1)\n...\n- Visit n (Reasoning on visit n)\n"
    "[End Visit-level reasoning]\n"
    "[Start Progression Reasoning]\n"
    "Persistent Conditions: (Reasoning on persistent conditions)\n\n"
    "Emerging Conditions: (Reasoning on emerging conditions)\n\n"
    "Resolved Conditions: (Reasoning on resolved conditions)\n\n"
    "Lab values progression: (Reasoning on lab values progression)\n\n"
    "Conclusion: (Final conclusion)\n"
    "[End Progression Reasoning]"
)

@torch.no_grad()
def encode_medcpt(texts: list, model_name: str, device: str, batch_size: int = 128) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name, use_safetensors=True).to(device).eval()
    vecs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            h = mod(**enc).last_hidden_state[:, 0]
        h = torch.nn.functional.normalize(h.float(), dim=-1)
        vecs.append(h.cpu().numpy())
    return np.concatenate(vecs, axis=0)

def load_primekg(csv_path: str) -> list:
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    cols = ["mondo_definition", "umls_description", "orphanet_definition", "mayo_symptoms"]
    docs, seen = [], set()
    for row in df.itertuples(index=False):
        name = str(getattr(row, "mondo_name", "")).strip()
        if not name or name.lower() in seen:
            continue
        text = next((str(getattr(row, c)).strip() for c in cols if hasattr(row, c) and pd.notna(getattr(row, c)) and str(getattr(row, c)).strip()), "")
        if text:
            seen.add(name.lower())
            docs.append({"disease_name": name, "text": text[:300]})
    return docs

def build_user_prompt(patient: dict, include_notes: bool = False) -> str:
    visits = patient["input_visits"]
    d = visits[0].get("demographics", {})
    gender = "male" if d.get("gender") == "M" else "female"
    parts = [
        f"Demographic: Patient is a {d.get('race', 'unknown').lower()} {gender}. "
        f"At the first visit, they were {d.get('age', 'unknown')} years old.\n"
        "The following is this patient's diagnosis and treatment history:\n"
    ]
    all_docs, seen_docs = [], set()
    for i, v in enumerate(visits, 1):
        vp = [f"Visit {i}"]
        if v.get("icd9_names"):
            vp.append("ICD Diagnoses: Patient was diagnosed with the following:")
            vp.extend(f"  \u2022 {n}" for n in v["icd9_names"])
        if v.get("lab_values"):
            vp.append("Lab values: The patients recorded the following lab values:")
            vp.extend(f"  \u2022 {l['verbalized']}" for l in v["lab_values"])
        if include_notes and len(v.get("clinical_notes", "")) > 50:
            vp.append(f"Some clinical notes available during this visit:\n{v['clinical_notes'][:2000]}")
        parts.append("\n".join(vp))
        for doc in v.get("retrieved_docs", []):
            if doc["disease_name"] not in seen_docs:
                seen_docs.add(doc["disease_name"])
                all_docs.append(doc)

    if all_docs:
        per_doc = max(100, DOCS_CHAR_BUDGET // len(all_docs))
        doc_lines = ["The following are some retrieved relevant documents:"]
        doc_lines.extend(f"  \u2022 {doc['disease_name']}: {doc['text'][:per_doc]}" for doc in all_docs)
        parts.append("\n".join(doc_lines))
    return "\n\n".join(parts)

def submit_batch(data_dir: str):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    parts = sorted(
        os.path.join(data_dir, fn)
        for fn in os.listdir(data_dir)
        if fn.startswith("batch_prompts_part") and fn.endswith(".jsonl")
    )
    jobs = []
    for p in parts:
        with open(p, "rb") as f:
            up = client.files.create(file=f, purpose="batch")
        b = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h")
        jobs.append({"part": os.path.basename(p), "file_id": up.id, "batch_id": b.id})
        print(f"Submitted {os.path.basename(p)} -> {b.id}")
    with open(os.path.join(data_dir, "batch_jobs.json"), "w") as f:
        json.dump(jobs, f, indent=2)


def download_batch(data_dir: str):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    with open(os.path.join(data_dir, "batch_jobs.json")) as f:
        jobs = json.load(f)
    records = {}
    for j in jobs:
        b = client.batches.retrieve(j["batch_id"])
        print(f"{j['part']}: {b.status} ({b.request_counts.completed}/{b.request_counts.total})")
        if b.status != "completed" or not b.output_file_id:
            continue
        raw_out = os.path.join(data_dir, f"raw_{j['part']}")
        client.files.content(b.output_file_id).write_to_file(raw_out)
        with open(raw_out) as f:
            for line in f:
                obj = json.loads(line)
                resp = obj.get("response")
                if resp and resp.get("status_code") == 200:
                    pid = int(obj["custom_id"].replace("carer_", ""))
                    records[pid] = {
                        "patient_id": pid,
                        "rationale": resp["body"]["choices"][0]["message"]["content"],
                    }
    out_path = os.path.join(data_dir, "rationales.jsonl")
    with open(out_path, "w") as fout:
        for pid in sorted(records):
            fout.write(json.dumps(records[pid]) + "\n")
    print(f"Merged {len(records):,} rationales -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Retrieve PrimeKG docs and build/generate CARER rationales")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--primekg", default="data/primekg/disease_features.csv")
    ap.add_argument("--mode", choices=["prompts", "generate", "batch-submit", "batch-download"], default="prompts")
    ap.add_argument("--include-notes", action="store_true")
    args = ap.parse_args()

    if args.mode == "batch-submit":
        submit_batch(args.data_dir)
        return
    if args.mode == "batch-download":
        download_batch(args.data_dir)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(args.data_dir, "patients.jsonl")) as f:
        patients = [json.loads(line) for line in f]

    corpus = load_primekg(args.primekg)
    c_emb = encode_medcpt([f"{d['disease_name']}. {d['text']}" for d in corpus], MEDCPT_ARTICLE, device)

    queries = sorted({
        q
        for p in patients
        for v in p["input_visits"]
        for q in (v.get("icd9_names", []) + [l["verbalized"] for l in v.get("lab_values", []) if l.get("flag") != "normal"])
    })
    q_emb = encode_medcpt(queries, MEDCPT_QUERY, device)
    q_hits = {}
    for i in range(0, len(queries), 1000):
        sims = q_emb[i:i + 1000] @ c_emb.T
        top_idx = np.argpartition(-sims, TOP_K_PER_QUERY, axis=1)[:, :TOP_K_PER_QUERY]
        for r, q in enumerate(queries[i:i + 1000]):
            hits = [(float(sims[r, j]), corpus[j]) for j in top_idx[r] if sims[r, j] >= SIM_THRESHOLD]
            q_hits[q] = sorted(hits, key=lambda x: x[0], reverse=True)

    for p in patients:
        for v in p["input_visits"]:
            qs = v.get("icd9_names", []) + [l["verbalized"] for l in v.get("lab_values", []) if l.get("flag") != "normal"]
            best = {}
            for q in qs:
                for sc, doc in q_hits.get(q, []):
                    name = doc["disease_name"]
                    if name not in best or sc > best[name][0]:
                        best[name] = (sc, doc)
            v["retrieved_docs"] = [d for _, d in sorted(best.values(), key=lambda x: x[0], reverse=True)[:MAX_DOCS_PER_VISIT]]

    if args.mode == "prompts":
        chunk_size = 15000
        for part, start in enumerate(range(0, len(patients), chunk_size), 1):
            out_path = os.path.join(args.data_dir, f"batch_prompts_part{part:02d}.jsonl")
            with open(out_path, "w") as fout:
                for p in patients[start:start + chunk_size]:
                    fout.write(json.dumps({
                        "custom_id": f"carer_{p['patient_id']}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": LLM_MODEL,
                            "temperature": 0.3,
                            "max_tokens": 2048,
                            "messages": [
                                {"role": "system", "content": INSTRUCTION_TEMPLATE},
                                {"role": "user", "content": build_user_prompt(p, args.include_notes)},
                            ],
                        },
                    }) + "\n")
            print(f"Wrote {out_path}")
    else:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        out_path = os.path.join(args.data_dir, "rationales.jsonl")
        with open(out_path, "w") as fout:
            for p in patients:
                resp = client.chat.completions.create(
                    model=LLM_MODEL, temperature=0.3, max_tokens=2048,
                    messages=[
                        {"role": "system", "content": INSTRUCTION_TEMPLATE},
                        {"role": "user", "content": build_user_prompt(p, args.include_notes)},
                    ],
                )
                fout.write(json.dumps({
                    "patient_id": p["patient_id"],
                    "rationale": resp.choices[0].message.content,
                }) + "\n")
        print(f"Generated {len(patients):,} rationales -> {out_path}")

if __name__ == "__main__":
    main()
