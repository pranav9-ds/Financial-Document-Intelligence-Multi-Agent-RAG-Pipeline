# Fact picker (step 6b)

min_score = 6.8099 (chosen on the tune half only), max_metrics = 1.

| Half | Questions | Fact recall | Wrong picks | No-fact questions with no wrong pick |
|---|---|---|---|---|
| tune | 37 | 11/13 = 0.846 | 5 (0.14 per question) | 22/25 |
| test | 34 | 13/16 = 0.812 | 0 (0.00 per question) | 19/19 |

## tune: questions with a miss or a wrong pick

| qid | question | missed | wrong picks |
|---|---|---|---|
| q15 | How much did Apple earn before tax outside the U.S. in fiscal 2025? | foreign_pretax_income|2025| | pretax_income|2025| |
| q19 | What was the gross margin percentage for Services in fiscal 2025? | - | gross_profit|2025| |
| q43 | What does Apple count as cash equivalents? | - | cash|2025| |
| q47 | When does Apple recognize revenue on most product sales? | - | revenue|2025|Products |
| q57 | How much did Apple spend on share repurchases in fiscal 2024? | stock_repurchased_value|2024| | stock_repurchased_shares|2024| |

## test: questions with a miss or a wrong pick

| qid | question | missed | wrong picks |
|---|---|---|---|
| q04 | How much did Apple spend buying back its own stock in fiscal 2025? | stock_repurchased_value|2025| | - |
| q22 | What was the value of Apple's inventories at the end of fiscal 2025? | inventories|2025| | - |
| q59 | What was Apple's net income in fiscal 2024? | net_income|2024| | - |

## Two-fold cross-validation

Choose on one half, score the other half, both ways.

| Chosen on | max_metrics | min_score | Scored on | Fact recall | Wrong picks |
|---|---|---|---|---|---|
| tune | 1 | 6.8099 | test | 13/16 | 0 |
| test | 1 | 6.5222 | tune | 11/13 | 5 |
| both | | | both | 24/29 = 0.828 | 5 |

The test half was looked at while designing (see src/qa/pick_facts.py), so a clean held-out
number needs new questions; that is planned for step 8.
