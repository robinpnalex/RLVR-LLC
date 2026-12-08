# Phase 5 Evaluation — Paper-Ready Summary Tables

## Table 1: H2 Primary Alignment (Refined LLC vs. Baselines)

Matching window: `±1` checkpoints | Inconclusive LLC rate: `0.979` (1433/1464)

| Objective | Method | Matches | Missed Causal | Unmatched | Precision | Recall | F1 | Null F1 | p-value |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nll | refined_llc | 2 | 390 | 1 | 0.667 | 0.005 | 0.010 | 0.014 | 0.9851 |
| nll | baseline_reward | 60 | 332 | 1020 | 0.056 | 0.153 | 0.082 | — | — |
| nll | baseline_evenly_spaced | 92 | 300 | 2069 | 0.043 | 0.235 | 0.072 | — | — |
| regret | refined_llc | 0 | 392 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.0000 |
| regret | baseline_reward | 60 | 332 | 1020 | 0.056 | 0.153 | 0.082 | — | — |
| regret | baseline_evenly_spaced | 92 | 300 | 2068 | 0.043 | 0.235 | 0.072 | — | — |

## Table 2: H1 Mechanistic Classification

| Category | Count |
|---|---:|
| Strengthening | 32 |
| Recruitment | 0 |
| Unresolved | 2488 |

## Table 3: H3 Exploratory Task-Specific LLC Patterns

Status: `insufficient_established_cases` (strengthening=32, recruitment=0)
