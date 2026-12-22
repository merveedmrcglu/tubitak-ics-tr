"""Export SHAP evidence from the exact seed-2026 past-window fusion model.

The exported 30-report evaluation sample is balanced between true and false
alerts and spread across the test block. Ground truth is stored separately.
"""
from pathlib import Path
import csv, json, hashlib
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from morris_proposal_comparison import NETWORK, PROCESS, OUT

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "work/morris/IanArffDataset.arff"
SEED = 2026

raw, _ = arff.loadarff(DATA)
df = pd.DataFrame(raw)
for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].map(lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v)
df = df.sort_values("time", kind="mergesort").reset_index(drop=True)
y = (df["binary result"].astype(str).str.strip() == "1").astype(np.uint8).to_numpy()
n = len(df); a = int(n * .70); b = int(n * .85)
allcols = NETWORK + PROCESS
temp = {c: pd.to_numeric(df[c], errors="coerce") for c in allcols}
for c, s in list(temp.items()):
    temp[c + "__delta1"] = s.diff().fillna(0)
    for w in (5, 20):
        r = s.rolling(w, min_periods=1)
        temp[f"{c}__mean{w}"] = r.mean()
        temp[f"{c}__std{w}"] = r.std().fillna(0)
        temp[f"{c}__range{w}"] = r.max() - r.min()
X = pd.concat([df[allcols].apply(pd.to_numeric, errors="coerce"),
               pd.DataFrame(temp).drop(columns=allcols)], axis=1)
X = X.loc[:, ~X.columns.duplicated()]
imp = SimpleImputer(strategy="median").fit(X.iloc[:a])
xx = imp.transform(X).astype(np.float32)
cfg = json.loads((OUT / "morris_model_extensions_results.json").read_text(encoding="utf-8"))
selected = next(x for x in cfg["results"] if x["name"] == "Füzyon")
params = dict(selected["params"]); params["random_state"] = SEED
model = XGBClassifier(**params)
model.fit(xx[:a], y[:a], verbose=False)
booster = model.get_booster()
prob = model.predict_proba(xx[b:])[:, 1]
threshold = float(selected["threshold"])
pred = (prob >= threshold).astype(np.uint8)
contrib = booster.predict(__import__("xgboost").DMatrix(xx[b:]), pred_contribs=True)[:, :-1]

# Stratified, time-spread audit sample: 15 true alerts + 15 false alerts.
tp = np.flatnonzero((pred == 1) & (y[b:] == 1))
fp = np.flatnonzero((pred == 1) & (y[b:] == 0))
if len(tp) < 15 or len(fp) < 15:
    raise RuntimeError("Test block lacks enough TP/FP alerts for the planned 30-report audit.")
def spread(ids, count):
    return ids[np.linspace(0, len(ids) - 1, count, dtype=int)]
selected_local = sorted([(int(i), "TP") for i in spread(tp, 15)] +
                        [(int(i), "FP") for i in spread(fp, 15)])
records, gold = [], []
for k, (local_i, stratum) in enumerate(selected_local, 1):
    idx = b + local_i
    order = np.argsort(np.abs(contrib[local_i]))[::-1][:5]
    top = [{"feature": X.columns[j],
            "value": float(X.iloc[idx, j]) if pd.notna(X.iloc[idx, j]) else None,
            "shap_contribution_log_odds": float(contrib[local_i, j])} for j in order]
    rec = {"row_index": idx, "time": str(df.loc[idx, "time"]), "predicted_attack": True,
           "attack_probability": float(prob[local_i]), "threshold": threshold,
           "top_contributions": top, "sample_stratum": stratum}
    records.append(rec)
    gold.append({"report_id": f"MORRIS-{k:02d}", "row_index": idx,
                 "ground_truth": "saldırı" if y[idx] else "normal",
                 "model_prediction": "saldırı", "sample_stratum": stratum})
    rec["report_id"] = f"MORRIS-{k:02d}"

out = {"dataset": "Morris New Gas Pipeline", "model": "XGBoost early fusion + causal past windows",
       "seed": SEED, "split": "chronological 70/15/15", "threshold_selected_on_validation": threshold,
       "feature_count": int(xx.shape[1]), "sample_design": "15 true alerts and 15 false alerts, each time-spread across the test block; test labels were not model inputs.",
       "evidence_records_first_40_alerts": records,
       "caveat": "SHAP contributions describe model score, not physical causality or attack technique. Evaluation labels are kept in a separate key file."}
(OUT / "morris_temporal_shap_evidence.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
with (OUT / "30_Turkce_Rapor_Gold_Key_RESEARCHER_ONLY.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(gold[0])); w.writeheader(); w.writerows(gold)

# Proposal IP3 asks for a JSON evidence object per alarm. Export every predicted
# attack alert in the chronological test block; keep ground truth in a separate
# researcher-only key so the explanation payload is label-free.
all_alert_local = np.flatnonzero(pred == 1)
evidence_path = OUT / "morris_all_test_alerts_evidence.jsonl"
gold_path = OUT / "morris_all_test_alerts_gold_key_RESEARCHER_ONLY.csv"
all_gold = []
with evidence_path.open("w", encoding="utf-8", newline="\n") as f:
    for k, local_i in enumerate(all_alert_local, 1):
        idx = b + int(local_i)
        order = np.argsort(np.abs(contrib[local_i]))[::-1][:5]
        top = [{"feature": X.columns[j],
                "value": float(X.iloc[idx, j]) if pd.notna(X.iloc[idx, j]) else None,
                "shap_contribution_log_odds": float(contrib[local_i, j])} for j in order]
        alert_id = f"MORRIS-ALERT-{k:05d}"
        payload = {"schema_version": "1.0", "alert_id": alert_id,
                   "dataset": "Morris New Gas Pipeline", "model": "XGBoost early fusion + causal past windows",
                   "model_seed": SEED, "row_index": idx, "time": str(df.loc[idx, "time"]),
                   "predicted_label": "attack", "attack_probability": float(prob[local_i]),
                   "decision_threshold": threshold, "top_contributions": top,
                   "explanation_scope": "SHAP contributions explain this model score only; they do not prove physical cause or attack technique."}
        f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        all_gold.append({"alert_id": alert_id, "row_index": idx,
                         "ground_truth": "attack" if y[idx] else "normal",
                         "outcome": "TP" if y[idx] else "FP"})
with gold_path.open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(all_gold[0])); w.writeheader(); w.writerows(all_gold)
digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
manifest = {"dataset": "Morris New Gas Pipeline", "model": "XGBoost early fusion + causal past windows",
            "seed": SEED, "split": "chronological 70/15/15", "test_rows": int(len(y[b:])),
            "threshold_from_validation": threshold, "predicted_attack_alerts_exported": int(len(all_alert_local)),
            "jsonl_file": evidence_path.name, "sha256": digest,
            "ground_truth_key_file": gold_path.name,
            "label_separation": "No ground-truth label appears in JSONL evidence payloads; labels are in the separate researcher-only key.",
            "explanation_limit": "SHAP identifies contributions to the model score; it is not causal or a validated ATT&CK mapping."}
(OUT / "morris_all_test_alerts_evidence_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Exported {len(records)} balanced audit reports and {len(all_alert_local)} per-alert evidence rows; TP={len(tp)}, FP={len(fp)}; threshold={threshold:.6f}")
