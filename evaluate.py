# src/metrics.py
from typing import Dict
import pandas as pd
from jiwer import cer, wer


def evaluate_predictions(pred_csv: str, gt_csv: str) -> Dict[str, float]:
    pred_df = pd.read_csv(pred_csv).fillna("")
    gt_df = pd.read_csv(gt_csv).fillna("")
    merged = pd.merge(gt_df, pred_df, left_on="image_name", right_on="Image Name", how="inner")

    if merged.empty:
        raise ValueError("No matching image names between ground truth and predictions.")

    gt_texts = merged["ground_truth_text"].astype(str).tolist()
    pred_texts = merged["Extracted Text"].astype(str).tolist()

    exact_matches = sum(g.strip() == p.strip() for g, p in zip(gt_texts, pred_texts))
    id_matches = sum(
        str(g).strip() == str(p).strip()
        for g, p in zip(merged["ground_truth_id"], merged["Extracted ID/Number"])
    )

    return {
        "evaluated_samples": len(merged),
        "CER": round(cer(gt_texts, pred_texts), 4),
        "WER": round(wer(gt_texts, pred_texts), 4),
        "exact_match_accuracy": round(exact_matches / len(merged), 4),
        "field_id_accuracy": round(id_matches / len(merged), 4),
    }