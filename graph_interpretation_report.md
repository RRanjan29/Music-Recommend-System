# Graph Interpretation Report: Hybrid Music Recommender

This report explains what each generated performance graph signifies and how to present it.

## 1) Ranking Metrics vs Hybrid Weight (K=5)
![Ranking Metrics vs Hybrid Weight](performance_artifacts/metrics_vs_weight.png)

### What it shows
- `Precision@5`, `MAP@5`, and `nDCG@5` stay at `1.0` from weight `0.0` to `0.9`.
- At weight `1.0` (pure audio), all ranking metrics drop sharply:
  - `Precision@5` to about `0.39`
  - `MAP@5` to about `0.32`
  - `nDCG@5` to about `0.60`
- `Recall@5` remains low overall (around `0.026`) and drops further at `1.0`.

### Significance
- In this evaluation setup, relevance is defined as **same genre**.
- So metadata-heavy scoring naturally performs very strongly on genre-based metrics.
- Pure-audio scoring is less aligned with this genre-only relevance definition, so ranking scores decrease.

### Presentation takeaway
- “If my objective is strict genre consistency, lower audio weight performs best under this metric definition.”

---

## 2) Catalog Coverage and Diversity vs Hybrid Weight (K=5)
![Coverage and Diversity vs Hybrid Weight](performance_artifacts/coverage_diversity_vs_weight.png)

### What it shows
- `Coverage@5` is very low at `w=0.0` (about `0.058`), then jumps to around `0.67` for `w=0.1` onward.
- `Diversity@5` is `0` for `w=0.0` to `0.9`, and rises strongly at `w=1.0` (about `0.63`).

### Significance
- Metadata-dominant modes recommend very similar/genre-homogeneous lists.
- Audio-only mode explores more varied recommendation lists, increasing diversity.
- Coverage improvement with non-zero audio weighting indicates broader catalog exposure.

### Presentation takeaway
- “There is a clear trade-off: metadata gives tight consistency, audio gives broader exploration.”

---

## 3) Precision/Recall Curves at Best Weight
![Precision Recall vs K at Best Weight](performance_artifacts/precision_recall_vs_k_best_weight.png)

### What it shows
- At the best weight (`w=0.00` by nDCG), `Precision@K` is `1.0` for all `K=1..5`.
- `Recall@K` increases gradually with K, but remains low in absolute value.

### Significance
- Top recommendations are highly genre-pure under this setup.
- Low recall indicates each query has many relevant items in the catalog, while only top 5 are retrieved.
- This is expected in multi-item genre groups when K is small.

### Presentation takeaway
- “The model is very accurate in the top-ranked results, but top-5 only covers a small part of all potentially relevant songs.”

---

## 4) Score Distribution: Relevant vs Non-relevant Pairs
![Score Distribution](performance_artifacts/score_distribution_hist.png)

### What it shows
- Relevant pairs are concentrated at high scores (close to `0.9–1.0`).
- Non-relevant pairs are concentrated much lower (around `0.44–0.50`).
- There is clear separation with little overlap.

### Significance
- Strong score separation indicates the hybrid scoring function is discriminative for this relevance label.
- A threshold-based filter could be effective if needed for precision control.

### Presentation takeaway
- “The recommender score clearly distinguishes relevant and non-relevant pairs, which supports robust ranking behavior.”

---

## Overall Interpretation
- Under genre-based relevance, metadata-heavy weighting wins on ranking metrics.
- Audio-heavy weighting increases diversity and exploration at the cost of genre-match precision.
- Best operating point depends on objective:
  - Accuracy/consistency: lower `w`
  - Exploration/diversity: higher `w`

## Important Evaluation Caveat
- Because relevance was defined as **genre match**, the benchmark is favorable to metadata components.
- For stronger validation, future evaluation should add:
  - artist holdout tests,
  - user listening feedback,
  - human similarity judgments,
  - or embedding-based semantic relevance labels.
