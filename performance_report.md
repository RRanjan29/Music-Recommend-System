# Performance Report: Hybrid Music Recommender

## Evaluation Setup
- Dataset size evaluated: **1542 tracks**
- Distinct genres: **8**
- Random seed set size: **500 tracks**
- Ranking cutoff: **K=5**
- Relevance definition: recommended track has the **same genre** as seed track
- Hybrid score: `w * audio_cosine + (1 - w) * genre_match`

## Best Configuration
- Best weight by nDCG@5: **0.00**
- Precision@5: **1.0000**
- Recall@5: **0.0264**
- MAP@5: **1.0000**
- nDCG@5: **1.0000**
- Coverage@5: **0.0577**
- Diversity@5: **0.0000**

## Metrics by Weight
| Weight | Precision@5 | Recall@5 | MAP@5 | nDCG@5 | Coverage@5 | Diversity@5 |
|---|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.0577 | 0.0000 |
| 0.10 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.20 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.30 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.40 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.50 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.60 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.70 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.80 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 0.90 | 1.0000 | 0.0264 | 1.0000 | 1.0000 | 0.6725 | 0.0000 |
| 1.00 | 0.3936 | 0.0099 | 0.3189 | 0.6015 | 0.6816 | 0.6254 |

## Genre Distribution (Top 10)
- Folk: 286 tracks
- Rock: 234 tracks
- Experimental: 203 tracks
- Instrumental: 203 tracks
- Electronic: 200 tracks
- Hip-Hop: 160 tracks
- Pop: 140 tracks
- International: 116 tracks

## Graphs
### 1) Ranking metrics vs hybrid weight
![Metrics vs Weight](performance_artifacts/metrics_vs_weight.png)

### 2) Coverage and diversity vs hybrid weight
![Coverage Diversity](performance_artifacts/coverage_diversity_vs_weight.png)

### 3) Precision/Recall curves over K at best weight
![Precision Recall vs K](performance_artifacts/precision_recall_vs_k_best_weight.png)

### 4) Score distributions (relevant vs non-relevant pairs)
![Score Distribution](performance_artifacts/score_distribution_hist.png)

## Interpretation Notes (for presentation)
- Lower weights emphasize metadata and generally improve genre-hit metrics.
- Higher weights emphasize audio similarity and usually improve diversity.
- Best value should be selected based on presentation goal:
  - For accuracy (genre-consistent recommendations): choose weight near nDCG optimum.
  - For exploration and variety: choose weight with better diversity/coverage.
