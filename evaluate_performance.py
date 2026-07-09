import argparse
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


BASE_DIR = os.path.dirname(__file__)
METADATA_PATH = os.path.join(BASE_DIR, "fma_metadata", "tracks.csv")
AUDIO_FEATURES_PATH = os.path.join(BASE_DIR, "audio_features.csv")
ARTIFACT_DIR = os.path.join(BASE_DIR, "performance_artifacts")
REPORT_PATH = os.path.join(BASE_DIR, "performance_report.md")


@dataclass
class EvalResult:
    weight: float
    precision_at_k: float
    recall_at_k: float
    map_at_k: float
    ndcg_at_k: float
    coverage_at_k: float
    diversity_at_k: float


def load_data():
    audio_df = pd.read_csv(AUDIO_FEATURES_PATH, index_col=0)
    try:
        meta_df = pd.read_csv(METADATA_PATH, index_col=0, header=[0, 1])
    except Exception:
        meta_df = pd.read_csv(METADATA_PATH, index_col=0, header=0)

    def locate_set_column(df):
        candidates = [("set", "subset"), "set.subset", "set_subset", ("set", "split")]
        for c in candidates:
            if c in df.columns:
                return c
        return None
 
    def find_column(df, patterns):
        patterns = [p.lower() for p in patterns]
        for col in df.columns:
            if isinstance(col, tuple):
                variants = [
                    ".".join(col).lower(),
                    "_".join(col).lower(),
                    str(col[-1]).lower(),
                    str(col[0]).lower(),
                ]
            else:
                variants = [str(col).lower()]
            for p in patterns:
                if p in variants:
                    return col
        return None

    set_col = locate_set_column(meta_df)
    if set_col is not None:
        meta_df = meta_df[meta_df[set_col] == "small"]

    title_key = find_column(meta_df, ["track.title", "title", "track_title"])
    artist_key = find_column(meta_df, ["track.artist_name", "artist_name", "artist"])
    genre_key = find_column(meta_df, ["track.genre_top", "genre_top", "genre"])
    if not (title_key and artist_key and genre_key):
        raise KeyError("Could not find required columns in tracks.csv")

    tracks_info = pd.DataFrame(index=meta_df.index)
    tracks_info["title"] = meta_df[title_key]
    tracks_info["artist"] = meta_df[artist_key]
    tracks_info["genre"] = meta_df[genre_key]
    tracks_info = tracks_info.dropna(subset=["title", "artist", "genre"])
    for c in ["title", "artist", "genre"]:
        tracks_info[c] = tracks_info[c].astype(str).str.strip()
        tracks_info = tracks_info[tracks_info[c] != ""]
        tracks_info = tracks_info[tracks_info[c].str.lower() != "nan"]

    df = audio_df.join(tracks_info, how="inner")
    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    if not feature_cols:
        raise ValueError("No feature columns found in audio_features.csv")
    return df, feature_cols


def precision_at_k(relevance):
    return float(np.mean(relevance))


def recall_at_k(relevance, total_rel):
    if total_rel == 0:
        return 0.0
    return float(np.sum(relevance) / total_rel)


def average_precision_at_k(relevance, total_rel, k):
    if total_rel == 0:
        return 0.0
    hits = 0
    ap_sum = 0.0
    for idx, rel in enumerate(relevance, start=1):
        if rel:
            hits += 1
            ap_sum += hits / idx
    return ap_sum / min(total_rel, k)


def ndcg_at_k(relevance):
    gains = np.asarray(relevance, dtype=float)
    if gains.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    dcg = np.sum(gains * discounts)
    ideal = np.sort(gains)[::-1]
    idcg = np.sum(ideal * discounts)
    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def list_diversity(recommended_genres):
    n = len(recommended_genres)
    if n < 2:
        return 0.0
    diff = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            if recommended_genres[i] != recommended_genres[j]:
                diff += 1
    return diff / total


def evaluate_weights(df, feature_cols, k=5, seed=42, sample_size=500, weight_step=0.1):
    rng = np.random.default_rng(seed)
    genres = df["genre"].astype(str).to_numpy()
    genre_counts = pd.Series(genres).value_counts()

    valid_mask = np.array([genre_counts[g] > 1 for g in genres], dtype=bool)
    valid_indices = np.where(valid_mask)[0]
    if valid_indices.size == 0:
        raise ValueError("No valid evaluation seeds with at least two songs in same genre")

    n_seeds = min(sample_size, valid_indices.size)
    seed_positions = rng.choice(valid_indices, size=n_seeds, replace=False)

    scaler = MinMaxScaler()
    X = scaler.fit_transform(df[feature_cols].to_numpy(dtype=float))
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms

    n_items = X.shape[0]
    topk_limit = min(k, n_items - 1)
    weights = np.round(np.arange(0.0, 1.0 + 1e-9, weight_step), 4)

    results = []
    curve_by_k = {}
    score_hist = {"relevant": [], "non_relevant": []}

    for w in weights:
        p_scores = []
        r_scores = []
        ap_scores = []
        ndcg_scores = []
        diversity_scores = []
        all_recommended = set()

        p_at_all_k = [[] for _ in range(topk_limit)]
        r_at_all_k = [[] for _ in range(topk_limit)]

        for seed_pos in seed_positions:
            audio_scores = X @ X[seed_pos]
            meta_scores = (genres == genres[seed_pos]).astype(float)
            hybrid_scores = (w * audio_scores) + ((1.0 - w) * meta_scores)
            hybrid_scores[seed_pos] = -np.inf

            candidate_idx = np.argpartition(hybrid_scores, -topk_limit)[-topk_limit:]
            ranked_idx = candidate_idx[np.argsort(hybrid_scores[candidate_idx])[::-1]]
            rel = (genres[ranked_idx] == genres[seed_pos]).astype(int)

            total_rel = int(np.sum(genres == genres[seed_pos]) - 1)
            p_scores.append(precision_at_k(rel))
            r_scores.append(recall_at_k(rel, total_rel))
            ap_scores.append(average_precision_at_k(rel, total_rel, topk_limit))
            ndcg_scores.append(ndcg_at_k(rel))
            diversity_scores.append(list_diversity(genres[ranked_idx].tolist()))

            all_recommended.update(ranked_idx.tolist())

            cum_rel = np.cumsum(rel)
            for ik in range(topk_limit):
                k_i = ik + 1
                p_at_all_k[ik].append(float(cum_rel[ik] / k_i))
                r_at_all_k[ik].append(float(cum_rel[ik] / total_rel) if total_rel > 0 else 0.0)

            if abs(w - 0.5) < 1e-9:
                seed_rel_mask = genres == genres[seed_pos]
                seed_rel_mask[seed_pos] = False
                rel_scores = hybrid_scores[seed_rel_mask]
                non_rel_scores = hybrid_scores[~seed_rel_mask]
                rel_scores = rel_scores[np.isfinite(rel_scores)]
                non_rel_scores = non_rel_scores[np.isfinite(non_rel_scores)]
                if rel_scores.size > 0:
                    score_hist["relevant"].extend(rel_scores[: min(50, rel_scores.size)].tolist())
                if non_rel_scores.size > 0:
                    score_hist["non_relevant"].extend(
                        non_rel_scores[: min(50, non_rel_scores.size)].tolist()
                    )

        coverage = len(all_recommended) / n_items if n_items else 0.0
        result = EvalResult(
            weight=float(w),
            precision_at_k=float(np.mean(p_scores)),
            recall_at_k=float(np.mean(r_scores)),
            map_at_k=float(np.mean(ap_scores)),
            ndcg_at_k=float(np.mean(ndcg_scores)),
            coverage_at_k=float(coverage),
            diversity_at_k=float(np.mean(diversity_scores)),
        )
        results.append(result)
        curve_by_k[w] = {
            "precision_k": [float(np.mean(v)) for v in p_at_all_k],
            "recall_k": [float(np.mean(v)) for v in r_at_all_k],
        }

    return results, curve_by_k, seed_positions.size, topk_limit, score_hist


def save_plots(results, curve_by_k, k, score_hist):
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    weights = [r.weight for r in results]

    plt.figure(figsize=(10, 6))
    plt.plot(weights, [r.precision_at_k for r in results], marker="o", label=f"Precision@{k}")
    plt.plot(weights, [r.recall_at_k for r in results], marker="o", label=f"Recall@{k}")
    plt.plot(weights, [r.map_at_k for r in results], marker="o", label=f"MAP@{k}")
    plt.plot(weights, [r.ndcg_at_k for r in results], marker="o", label=f"nDCG@{k}")
    plt.xlabel("Hybrid Weight (audio)")
    plt.ylabel("Metric value")
    plt.title(f"Ranking Metrics vs Hybrid Weight (K={k})")
    plt.grid(alpha=0.3)
    plt.legend()
    path_metrics = os.path.join(ARTIFACT_DIR, "metrics_vs_weight.png")
    plt.tight_layout()
    plt.savefig(path_metrics, dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(weights, [r.coverage_at_k for r in results], marker="o", label=f"Coverage@{k}")
    plt.plot(weights, [r.diversity_at_k for r in results], marker="o", label=f"Diversity@{k}")
    plt.xlabel("Hybrid Weight (audio)")
    plt.ylabel("Metric value")
    plt.title(f"Catalog Coverage and Diversity vs Hybrid Weight (K={k})")
    plt.grid(alpha=0.3)
    plt.legend()
    path_coverage = os.path.join(ARTIFACT_DIR, "coverage_diversity_vs_weight.png")
    plt.tight_layout()
    plt.savefig(path_coverage, dpi=160)
    plt.close()

    best = max(results, key=lambda x: x.ndcg_at_k)
    k_axis = list(range(1, k + 1))
    best_curve = curve_by_k[best.weight]

    plt.figure(figsize=(10, 6))
    plt.plot(k_axis, best_curve["precision_k"], marker="o", label="Precision@K")
    plt.plot(k_axis, best_curve["recall_k"], marker="o", label="Recall@K")
    plt.xlabel("K")
    plt.ylabel("Metric value")
    plt.title(f"Precision/Recall Curves at Best Weight={best.weight:.2f}")
    plt.grid(alpha=0.3)
    plt.legend()
    path_prk = os.path.join(ARTIFACT_DIR, "precision_recall_vs_k_best_weight.png")
    plt.tight_layout()
    plt.savefig(path_prk, dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(score_hist["relevant"], bins=40, alpha=0.7, label="Relevant pairs", density=True)
    plt.hist(
        score_hist["non_relevant"],
        bins=40,
        alpha=0.7,
        label="Non-relevant pairs",
        density=True,
    )
    plt.xlabel("Hybrid score (w=0.5 sampled)")
    plt.ylabel("Density")
    plt.title("Score Distribution: Relevant vs Non-relevant Pairs")
    plt.grid(alpha=0.3)
    plt.legend()
    path_hist = os.path.join(ARTIFACT_DIR, "score_distribution_hist.png")
    plt.tight_layout()
    plt.savefig(path_hist, dpi=160)
    plt.close()

    return {
        "metrics_vs_weight": path_metrics,
        "coverage_diversity_vs_weight": path_coverage,
        "precision_recall_vs_k_best_weight": path_prk,
        "score_distribution_hist": path_hist,
    }


def write_report(df, results, paths, k, sample_size, topk_limit):
    best = max(results, key=lambda x: x.ndcg_at_k)
    rows = []
    for r in results:
        rows.append(
            "| {w:.2f} | {p:.4f} | {rc:.4f} | {ap:.4f} | {ndcg:.4f} | {cov:.4f} | {div:.4f} |".format(
                w=r.weight,
                p=r.precision_at_k,
                rc=r.recall_at_k,
                ap=r.map_at_k,
                ndcg=r.ndcg_at_k,
                cov=r.coverage_at_k,
                div=r.diversity_at_k,
            )
        )

    genre_counts = df["genre"].value_counts()
    top_genres = genre_counts.head(10)
    top_genre_lines = "\n".join(
        [f"- {idx}: {int(val)} tracks" for idx, val in top_genres.items()]
    )

    content = f"""# Performance Report: Hybrid Music Recommender

## Evaluation Setup
- Dataset size evaluated: **{len(df)} tracks**
- Distinct genres: **{df['genre'].nunique()}**
- Random seed set size: **{sample_size} tracks**
- Ranking cutoff: **K={topk_limit}**
- Relevance definition: recommended track has the **same genre** as seed track
- Hybrid score: `w * audio_cosine + (1 - w) * genre_match`

## Best Configuration
- Best weight by nDCG@{topk_limit}: **{best.weight:.2f}**
- Precision@{topk_limit}: **{best.precision_at_k:.4f}**
- Recall@{topk_limit}: **{best.recall_at_k:.4f}**
- MAP@{topk_limit}: **{best.map_at_k:.4f}**
- nDCG@{topk_limit}: **{best.ndcg_at_k:.4f}**
- Coverage@{topk_limit}: **{best.coverage_at_k:.4f}**
- Diversity@{topk_limit}: **{best.diversity_at_k:.4f}**

## Metrics by Weight
| Weight | Precision@{topk_limit} | Recall@{topk_limit} | MAP@{topk_limit} | nDCG@{topk_limit} | Coverage@{topk_limit} | Diversity@{topk_limit} |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Genre Distribution (Top 10)
{top_genre_lines}

## Graphs
### 1) Ranking metrics vs hybrid weight
![Metrics vs Weight](performance_artifacts/{os.path.basename(paths['metrics_vs_weight'])})

### 2) Coverage and diversity vs hybrid weight
![Coverage Diversity](performance_artifacts/{os.path.basename(paths['coverage_diversity_vs_weight'])})

### 3) Precision/Recall curves over K at best weight
![Precision Recall vs K](performance_artifacts/{os.path.basename(paths['precision_recall_vs_k_best_weight'])})

### 4) Score distributions (relevant vs non-relevant pairs)
![Score Distribution](performance_artifacts/{os.path.basename(paths['score_distribution_hist'])})

## Interpretation Notes (for presentation)
- Lower weights emphasize metadata and generally improve genre-hit metrics.
- Higher weights emphasize audio similarity and usually improve diversity.
- Best value should be selected based on presentation goal:
  - For accuracy (genre-consistent recommendations): choose weight near nDCG optimum.
  - For exploration and variety: choose weight with better diversity/coverage.
"""
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    parser = argparse.ArgumentParser(description="Evaluate hybrid recommender performance")
    parser.add_argument("--k", type=int, default=5, help="Top-K cutoff for evaluation")
    parser.add_argument(
        "--sample-size", type=int, default=500, help="Number of random seed tracks to evaluate"
    )
    parser.add_argument(
        "--weight-step", type=float, default=0.1, help="Step size for hybrid weights in [0,1]"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    df, feature_cols = load_data()
    results, curve_by_k, used_sample, topk_limit, score_hist = evaluate_weights(
        df,
        feature_cols,
        k=args.k,
        seed=args.seed,
        sample_size=args.sample_size,
        weight_step=args.weight_step,
    )
    paths = save_plots(results, curve_by_k, topk_limit, score_hist)
    write_report(df, results, paths, args.k, used_sample, topk_limit)

    best = max(results, key=lambda x: x.ndcg_at_k)
    print("Evaluation complete.")
    print(f"Report: {REPORT_PATH}")
    print(f"Best weight by nDCG@{topk_limit}: {best.weight:.2f}")


if __name__ == "__main__":
    main()
