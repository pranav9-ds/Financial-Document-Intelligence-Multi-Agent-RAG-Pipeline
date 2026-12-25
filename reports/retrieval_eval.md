# Retrieval evaluation

66 questions with a known answer, Apple 10-K FY2024 and FY2025.

## All questions

| version | answered@1 | answered@5 | answered@10 | recall@5 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|---|
| baseline: recursive + dense | 0.318 | 0.652 | 0.742 | 0.566 | 0.665 | 0.476 | 0.500 |
| recursive + hybrid | 0.530 | 0.788 | 0.864 | 0.743 | 0.819 | 0.656 | 0.663 |
| block + bm25 | 0.500 | 0.864 | 0.924 | 0.801 | 0.880 | 0.674 | 0.712 |
| block + dense | 0.530 | 0.879 | 0.955 | 0.809 | 0.910 | 0.705 | 0.729 |
| block + hybrid | 0.591 | 0.955 | 0.970 | 0.873 | 0.946 | 0.788 | 0.810 |

## answered@5 by question type

| version | cross_year (6) | definition (7) | explanation (12) | numeric_lookup (21) | risk_factor (4) | table_lookup (16) |
|---|---|---|---|---|---|---|
| baseline: recursive + dense | 0.167 | 0.714 | 0.917 | 0.476 | 1.000 | 0.750 |
| recursive + hybrid | 0.167 | 0.857 | 1.000 | 0.762 | 1.000 | 0.812 |
| block + bm25 | 0.833 | 0.857 | 1.000 | 0.857 | 1.000 | 0.750 |
| block + dense | 0.500 | 1.000 | 1.000 | 0.905 | 1.000 | 0.812 |
| block + hybrid | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 |

## Median search time (ms, questions already embedded)

- baseline: recursive + dense: 21.5
- recursive + hybrid: 6.4
- block + bm25: 1.4
- block + dense: 4.8
- block + hybrid: 6.8
