
from __future__ import annotations
import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
)


CSV_PATH = os.environ.get("BAYAN_CSV", "cleaned4_news.csv")
DEMO_FAST = os.environ.get("BAYAN_DEMO_FAST", "1").lower() in ("1", "true", "yes")
test_limit = int(os.environ.get("BAYAN_DEMO_ROWS", "80"))
CLASSIFIER_BATCH_SIZE = int(os.environ.get("BAYAN_CLS_BATCH", "32"))
SUMMARY_EVAL_ROWS = int(os.environ.get("BAYAN_ROUGE_ROWS", "10"))

CLASSIFIER_MODEL = "Ammar-alhaj-ali/arabic-MARBERT-news-article-classification"
SUMMARIZER_MODEL = "moussaKam/AraBART"

MAX_LENGTH = 512
GEN_MAX_LENGTH = 150
GEN_MIN_LENGTH = 40
NUM_BEAMS = 2

model_settings = {"truncation": True, "max_length": MAX_LENGTH}


CSV_LABEL_TO_ENGLISH = {
    1: "Sports",
    2: "Politics",
    3: "Finance",
    4: "Politics",  
    5: "Medical",
    6: "Religion",
    7: "Culture",
    8: "Culture",
    9: "Tech",
}


CATEGORY_AR = {
    "Politics": "سياسة",
    "Sports": "رياضة",
    "Culture": "ثقافة",
    "Finance": "اقتصاد",
    "Medical": "صحة",
    "Religion": "دين",
    "Tech": "تكنولوجيا",
}


TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIPELINE_DEVICE = 0 if torch.cuda.is_available() else -1


classifier = None
cls_config = None
summarizer_tokenizer = None
summarizer_model = None

def load_models() -> None:
    """Load classifier + summarizer once (call from __main__ or from Gradio before launch)."""
    global classifier, cls_config, summarizer_tokenizer, summarizer_model

    if classifier is not None:
        return

    print(f"Loading classifier on device={PIPELINE_DEVICE} ({TORCH_DEVICE}) …")
    classifier = pipeline(
        "text-classification",
        model=CLASSIFIER_MODEL,
        device=PIPELINE_DEVICE,
    )
    cls_config = AutoConfig.from_pretrained(CLASSIFIER_MODEL)

    print(f"Loading summarizer {SUMMARIZER_MODEL} on {TORCH_DEVICE} …")
    summarizer_tokenizer = AutoTokenizer.from_pretrained(SUMMARIZER_MODEL)
    summarizer_model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARIZER_MODEL)
    summarizer_model.to(TORCH_DEVICE)
    summarizer_model.eval()
    if TORCH_DEVICE.type == "cuda" and os.environ.get("BAYAN_FP16", "1").lower() in ("1", "true", "yes"):
        summarizer_model.half()


def normalize_classifier_label(raw: str) -> str:
    """Map pipeline label to canonical English (handles LABEL_0 style ids)."""
    if raw.startswith("LABEL_"):
        idx = int(raw.split("_", 1)[1])
        mapped = cls_config.id2label.get(idx) or cls_config.id2label.get(str(idx))
        if mapped is None:
            return raw
        return str(mapped)
    return raw


def get_news_type(text: str) -> tuple[str, str, float]:
    """Single-text prediction for UI / Gradio (uses truncation)."""
    load_models()
    out = classifier(
        str(text),
        **model_settings,
    )[0]
    label_en = normalize_classifier_label(out["label"])
    label_ar = CATEGORY_AR.get(label_en, label_en)
    return label_en, label_ar, float(out["score"])


def predict_categories_batch(texts: list[str], batch_size: int | None = None) -> list[dict]:
    load_models()
    bs = batch_size or CLASSIFIER_BATCH_SIZE
    return classifier(
        [str(t) for t in texts],
        batch_size=bs,
        **model_settings,
    )


def summarize_text(text: str) -> str:
    load_models()
    if pd.isna(text) or len(str(text).strip()) < 10:
        return "Text too short"

    inputs = summarizer_tokenizer(str(text), return_tensors="pt", **model_settings)
    inputs = {k: v.to(TORCH_DEVICE) for k, v in inputs.items()}

    gen_kw = dict(
        max_length=GEN_MAX_LENGTH,
        min_length=GEN_MIN_LENGTH,
        num_beams=NUM_BEAMS,
        early_stopping=True,
        no_repeat_ngram_size=3,
    )

    with torch.inference_mode():
        summary_ids = summarizer_model.generate(
            inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            **gen_kw,
        )

    return summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def _csv_labels_to_english(series: pd.Series) -> pd.Series:
    missing: set[int] = set()
    out: list[str | None] = []
    for v in series.astype(int):
        en = CSV_LABEL_TO_ENGLISH.get(int(v))
        if en is None:
            missing.add(int(v))
            out.append(None)
        else:
            out.append(en)
    if missing:
        warnings.warn(
            f"CSV contains label id(s) {sorted(missing)} with no CSV_LABEL_TO_ENGLISH entry — "
            "those rows are skipped in accuracy.",
            stacklevel=2,
        )
    return pd.Series(out, index=series.index)


def main() -> None:
    load_models()

    df = pd.read_csv(CSV_PATH)
    if DEMO_FAST:
        df = df.head(test_limit).copy()
        print(f"DEMO_FAST=1: evaluating first {len(df)} rows (set BAYAN_DEMO_FAST=0 for full CSV).")

    texts = df["clean_text"].astype(str).tolist()

    t0 = time.perf_counter()
    raw_results = predict_categories_batch(texts)
    cls_seconds = time.perf_counter() - t0

    y_pred_en = [normalize_classifier_label(r["label"]) for r in raw_results]
    y_true_en = _csv_labels_to_english(df["label"])

    mask = y_true_en.notna()
    if mask.sum() == 0:
        raise RuntimeError("No rows with mapped labels — check CSV_LABEL_TO_ENGLISH vs df['label'].")

    y_pred_series = pd.Series(y_pred_en, index=df.index)
    acc = accuracy_score(y_true_en[mask], y_pred_series[mask])
    print("\nClassification")
    print(f"  Accuracy (mapped labels): {acc:.4f}")
    print("  Report:\n", classification_report(y_true_en[mask], y_pred_series[mask]))

    cm = confusion_matrix(y_true_en[mask], y_pred_series[mask])

    print("\nConfusion Matrix:")
    print(cm)

    class ArabicTokenizer:
        def tokenize(self, text):
           
            return text.split()

    
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False, tokenizer=ArabicTokenizer())
    
    rouge1, rouge2, rougeL = [], [], []
    eval_slice = df.head(SUMMARY_EVAL_ROWS)
    
    print(f"\nROUGE on first {len(eval_slice)} rows (Arabic Space-Tokenizer Forced)...")
    for i, row in eval_slice.iterrows():
        body = str(row["clean_text"]).strip()
        gen = summarize_text(body).strip()
        
        
        if len(gen) < 15 or "too short" in gen.lower():
            continue
            
        scores = scorer.score(body, gen)
        
        rouge1.append(scores["rouge1"].fmeasure * 100)
        rouge2.append(scores["rouge2"].fmeasure * 100)
        rougeL.append(scores["rougeL"].fmeasure * 100)

    
    print("\n📊 --- ROUGE Evaluation Metrics ---")
    print(f"   ROUGE-1: {float(np.mean(rouge1)):.2f}%" if rouge1 else "   ROUGE-1: 0.00%")
    print(f"   ROUGE-2: {float(np.mean(rouge2)):.2f}%" if rouge2 else "   ROUGE-2: 0.00%")
    print(f"   ROUGE-L: {float(np.mean(rougeL)):.2f}%" if rougeL else "   ROUGE-L: 0.00%")

    print(f"\nClassification throughput: {len(df) / cls_seconds:.1f} articles/s ({cls_seconds:.2f}s total).")
if __name__ == "__main__":
    main()
