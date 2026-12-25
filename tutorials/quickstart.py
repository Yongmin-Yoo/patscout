"""PatScout Quickstart Tutorial (v1.0.1).

End-to-end CPU walkthrough covering:
1. Loading the frozen PatScout v1.0.1 release from Hugging Face.
2. Inspecting a test-split claim query with X, A, and BM25 Hard U passages.
3. Auditing cross-partition overlap across train, validation, and test.
4. Evaluating a fast lexical TF-IDF baseline across all four PatScout tasks.
5. Reproducing released DeBERTa-v3-base direct and hierarchical metrics.
6. Computing normalized-query cluster bootstrap 95% confidence intervals.

Run from the repository root:
    python tutorials/quickstart.py
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


REPO_ID = "yongminyoo91/patscout"
REVISION = "v1.0.1"
LABEL_MAP = {0: "A", 1: "X", 2: "U"}


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace to match the official query key."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def pairwise_query_accuracy(
    query_groups: list[np.ndarray],
    labels: np.ndarray,
    scores: np.ndarray,
    pos_labels: tuple[int, ...],
    neg_labels: tuple[int, ...],
) -> float:
    """Query-averaged pairwise win rate (win=1.0, tie=0.5, loss=0.0)."""
    query_scores = []
    pos_set = set(pos_labels)
    neg_set = set(neg_labels)

    for idx in query_groups:
        q_labels = labels[idx]
        q_scores = scores[idx]
        pos = q_scores[np.isin(q_labels, list(pos_set))]
        neg = q_scores[np.isin(q_labels, list(neg_set))]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        win_rate = (diff > 0).mean() + 0.5 * (diff == 0).mean()
        query_scores.append(float(win_rate))

    return float(np.mean(query_scores)) if query_scores else float("nan")


def evaluate_patscout_predictions(
    df: pd.DataFrame,
    probs: np.ndarray,
) -> dict[str, float]:
    """Evaluate 3-class probabilities [p(A), p(X), p(U)] on all 4 PatScout tasks.

    Follows the official paper protocol (Table 4):
      - Tasks 1, 3, and 4 evaluate on U-eligible queries (queries with a U pair).
      - Task 2 evaluates on all cited pairs (X and A).
    """
    labels = df["label"].to_numpy(dtype=np.int64)
    if probs.shape != (len(labels), 3):
        raise ValueError(f"Expected probs of shape ({len(labels)}, 3), got {probs.shape}")

    query_keys = df["text"].map(normalize_text)
    eligible_queries = set(query_keys[labels == 2])
    u_mask = query_keys.isin(eligible_queries).to_numpy()

    # Task 1: Citation-status classification (C = {X, A} vs U on U-eligible pairs)
    cited_target = (labels[u_mask] != 2).astype(int)
    s_cu = probs[:, 0] + probs[:, 1]
    cu_auc = float(roc_auc_score(cited_target, s_cu[u_mask]))

    # Task 2: Evidence-category assessment (X vs A on all cited pairs)
    xa_mask = labels != 2
    xa_target = (labels[xa_mask] == 1).astype(int)
    s_xa_all = probs[:, 1] / np.clip(probs[:, 0] + probs[:, 1], 1e-12, None)
    xa_auc = float(roc_auc_score(xa_target, s_xa_all[xa_mask]))

    # Task 3: Joint X/A/U classification (on U-eligible pairs)
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(labels[u_mask], preds[u_mask]))
    macro_f1 = float(
        f1_score(labels[u_mask], preds[u_mask], labels=[0, 1, 2], average="macro", zero_division=0)
    )

    # Task 4: Query-level pairwise ranking (P-C/U and P-X/A on U-eligible queries)
    u_df = df.loc[u_mask]
    u_groups = [grp.index.to_numpy(dtype=np.int64) for _, grp in u_df.groupby(query_keys[u_mask], sort=False)]
    p_cu = pairwise_query_accuracy(u_groups, labels, s_cu, pos_labels=(0, 1), neg_labels=(2,))
    p_xa = pairwise_query_accuracy(u_groups, labels, s_xa_all, pos_labels=(1,), neg_labels=(0,))

    return {
        "Task1_C/U_ROC_AUC": cu_auc,
        "Task2_X/A_ROC_AUC": xa_auc,
        "Task3_Joint_Acc": acc,
        "Task3_Joint_MacroF1": macro_f1,
        "Task4_P_C/U": p_cu,
        "Task4_P_X/A": p_xa,
    }


def query_bootstrap_ci(
    df: pd.DataFrame,
    scores: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Fast query-cluster percentile 95% bootstrap CI for C/U ROC-AUC."""
    labels = df["label"].to_numpy(dtype=np.int64)
    cited_target = (labels != 2).astype(int)
    query_keys = df["text"].map(normalize_text)
    groups = [grp.index.to_numpy(dtype=np.int64) for _, grp in df.groupby(query_keys, sort=False)]

    point = float(roc_auc_score(cited_target, scores))
    rng = np.random.default_rng(seed)
    boot_vals = []
    n_queries = len(groups)

    for _ in range(n_boot):
        sampled = rng.integers(0, n_queries, size=n_queries)
        idx = np.concatenate([groups[i] for i in sampled])
        y_b = cited_target[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_vals.append(float(roc_auc_score(y_b, scores[idx])))

    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    print("=" * 68)
    print(f"Step 1: Loading frozen PatScout release ({REPO_ID} @ {REVISION})")
    print("=" * 68)
    dataset = load_dataset(REPO_ID, revision=REVISION)
    splits = {name: dataset[name].to_pandas().reset_index(drop=True) for name in ["train", "validation", "test"]}

    for name, df in splits.items():
        counts = Counter(df["label"])
        n_queries = df["text"].map(normalize_text).nunique()
        print(
            f"  {name:10s} | queries={n_queries:5,d} | "
            f"X={counts[1]:5,d} | A={counts[0]:5,d} | U={counts[2]:5,d} | pairs={len(df):6,d}"
        )

    print("\n" + "=" * 68)
    print("Step 2: Inspecting a test-split query with X, A, and BM25 Hard U")
    print("=" * 68)
    test_df = splits["test"]
    example_app = "EP3226312A1"
    ex_rows = test_df[test_df["patent_application_id"] == example_app]
    first_claim = ex_rows["text"].iloc[0]
    ex_query = ex_rows[ex_rows["text"].map(normalize_text) == normalize_text(first_claim)]
    print(f"Target application: {example_app} (pub. {ex_query['_parsed_date'].iloc[0]})")
    print(f"Claim: {first_claim[:220]}...")
    for lab in ["X", "A", "U"]:
        sub = ex_query[ex_query["label_name"] == lab]
        if not sub.empty:
            row = sub.iloc[0]
            extra = f", BM25={row['_u_bm25_score']:.1f}" if lab == "U" else ""
            print(f"  [{lab}] ({row['cited_document_id']}{extra}): {str(row['text_b'])[:160]}...")

    print("\n" + "=" * 68)
    print("Step 3: Auditing cross-partition overlap across train/val/test")
    print("=" * 68)
    split_sets = {}
    for name, df in splits.items():
        split_sets[name] = {
            "claims": set(df["text"].map(normalize_text)),
            "passages": set(df["text_b"].map(normalize_text)),
            "applications": set(df["patent_application_id"]),
            "documents": set(df["cited_document_id"]),
            "priority_components": set(df["_priority_component_id"]),
        }
    names = ["train", "validation", "test"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left, right = names[i], names[j]
            for rel in split_sets[left]:
                overlap = len(split_sets[left][rel] & split_sets[right][rel])
                assert overlap == 0, f"Detected {overlap} overlaps on {left}/{right}:{rel}"
    print("  Verified 0 cross-partition overlap across all 5 dependency relations.")

    print("\n" + "=" * 68)
    print("Step 4: Fast CPU baseline (TF-IDF cosine + linear 3-way classifier)")
    print("=" * 68)
    train_df = splits["train"]
    vec = TfidfVectorizer(max_features=20000, sublinear_tf=True)
    vec.fit(pd.concat([train_df["text"], train_df["text_b"]], ignore_index=True))

    # Unsupervised TF-IDF cosine similarity (shows why BM25 Hard U fools lexical matchers)
    q_mat = vec.transform(test_df["text"])
    p_mat = vec.transform(test_df["text_b"])
    cos_sim = np.asarray(q_mat.multiply(p_mat).sum(axis=1)).ravel()
    y_test = test_df["label"].to_numpy()
    tfidf_cu_auc = roc_auc_score((y_test != 2).astype(int), cos_sim)
    xa_mask = y_test != 2
    tfidf_xa_auc = roc_auc_score((y_test[xa_mask] == 1).astype(int), cos_sim[xa_mask])
    print(f"  Unsupervised TF-IDF cosine -> C/U ROC-AUC: {tfidf_cu_auc:.3f} | X/A ROC-AUC: {tfidf_xa_auc:.3f}")
    print("  (Note: C/U < 0.50 illustrates high lexical overlap in BM25-selected Hard U candidates.)")

    # Lightweight 3-class linear baseline on lexical overlap features
    def make_features(df: pd.DataFrame) -> np.ndarray:
        qm = vec.transform(df["text"])
        pm = vec.transform(df["text_b"])
        cos = np.asarray(qm.multiply(pm).sum(axis=1)).ravel()
        q_len = df["text"].str.split().str.len().to_numpy(dtype=float)
        p_len = df["text_b"].str.split().str.len().to_numpy(dtype=float)
        return np.column_stack([cos, np.log1p(q_len), np.log1p(p_len), p_len / np.clip(q_len, 1.0, None)])

    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(make_features(train_df), train_df["label"].to_numpy())
    demo_probs = clf.predict_proba(make_features(test_df))
    demo_metrics = evaluate_patscout_predictions(test_df, demo_probs)
    print("  Lightweight 4-feature logistic baseline:")
    for k, v in demo_metrics.items():
        print(f"    {k:22s}: {v:.3f}")

    print("\n" + "=" * 68)
    print("Step 5: Evaluating released DeBERTa-v3-base 3-seed predictions")
    print("=" * 68)
    repo_root = Path(__file__).resolve().parents[1]
    res_dir = repo_root / "results" / "table3_supervised_v2"
    seeds = [13, 42, 77]
    if res_dir.exists():
        seed_metrics = []
        direct_probs_list = []
        query_keys = test_df["text"].map(normalize_text)
        u_mask = query_keys.isin(set(query_keys[y_test == 2])).to_numpy()
        for s in seeds:
            direct_logits = np.load(res_dir / f"deberta_direct_3way_seed{s}_test.npz")["logits"].astype(np.float64)
            cu_logits = np.load(res_dir / f"deberta_cited_vs_u_seed{s}_test.npz")["logits"].astype(np.float64)
            xa_logits = np.load(res_dir / f"deberta_x_vs_a_seed{s}_test.npz")["logits"].astype(np.float64)

            p_direct = softmax(direct_logits)
            direct_probs_list.append(p_direct)
            m = evaluate_patscout_predictions(test_df, p_direct)

            # Separate binary classifiers (paper Table 4 Tasks 1-2)
            p_cu_bin = softmax(cu_logits)[:, 1]
            p_xa_bin = softmax(xa_logits)[:, 1]
            m["Sep_Task1_C/U_AUC"] = float(roc_auc_score((y_test[u_mask] != 2).astype(int), p_cu_bin[u_mask]))
            m["Sep_Task2_X/A_AUC"] = float(roc_auc_score((y_test[xa_mask] == 1).astype(int), p_xa_bin[xa_mask]))
            seed_metrics.append(m)

        for key in ["Sep_Task1_C/U_AUC", "Sep_Task2_X/A_AUC", "Task3_Joint_Acc", "Task3_Joint_MacroF1", "Task4_P_C/U", "Task4_P_X/A"]:
            vals = [m[key] for m in seed_metrics]
            print(f"  DeBERTa (3-seed mean +/- SD) {key:20s}: {np.mean(vals):.3f} +/- {np.std(vals):.3f}")

        print("\n" + "=" * 68)
        print("Step 6: Query-level bootstrap 95% CI demo (200 replicates)")
        print("=" * 68)
        mean_direct = np.mean(direct_probs_list, axis=0)
        pt, lo, hi = query_bootstrap_ci(test_df, mean_direct[:, 0] + mean_direct[:, 1], n_boot=200, seed=42)
        print(f"  DeBERTa Direct ensemble C/U ROC-AUC: {pt:.3f} (95% query-bootstrap CI [{lo:.3f}, {hi:.3f}])")
    else:
        print("  (Released results/ directory not found; skipping Step 5 local artifact check.)")
        pt, lo, hi = query_bootstrap_ci(test_df, demo_probs[:, 0] + demo_probs[:, 1], n_boot=200, seed=42)
        print(f"  Step 6 demo C/U ROC-AUC: {pt:.3f} (95% query-bootstrap CI [{lo:.3f}, {hi:.3f}])")

    print("\nQuickstart tutorial completed successfully.")


if __name__ == "__main__":
    main()
