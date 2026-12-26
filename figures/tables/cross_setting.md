Key results on every dataset and model setting (mean ± std over seeds).

| setting | D0 test acc | D0 AUC | early-stop test acc | early-stop AUC | DP eps=10 test acc | DP eps=10 AUC | retrain forget AUC | grad. ascent forget AUC |
|---|---|---|---|---|---|---|---|---|
| Readmission, MLP 150-256-128-2 | 0.569 ± 0.007 | 0.839 ± 0.018 | 0.600 ± 0.008 | 0.554 ± 0.022 | 0.594 ± 0.013 | 0.526 ± 0.006 | 0.501 ± 0.011 | 0.505 ± 0.014 |
| Adult, MLP 91-256-128-2 | 0.815 ± 0.008 | 0.617 ± 0.010 | 0.839 ± 0.007 | 0.516 ± 0.006 | 0.831 ± 0.006 | 0.498 ± 0.005 | 0.503 ± 0.016 | 0.499 ± 0.011 |
| Readmission, MLP 150-512-256-128-2 | 0.571 ± 0.008 | 0.833 ± 0.011 | 0.600 ± 0.004 | 0.559 ± 0.010 | 0.601 ± 0.006 | 0.527 ± 0.008 | 0.491 ± 0.008 | 0.501 ± 0.006 |
