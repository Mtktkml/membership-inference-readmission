Undefended model (D0): utility and leakage, mean ± std over seeds.

| setting | train acc | test acc | test F1 | test ROC-AUC | AUC loss attack | AUC shadow attack | TPR@1%FPR shadow | advantage shadow | runs |
|---|---|---|---|---|---|---|---|---|---|
| Readmission, MLP 150-256-128-2 | 1.000 ± 0.000 | 0.569 ± 0.007 | 0.520 ± 0.013 | 0.592 ± 0.008 | 0.803 ± 0.008 | 0.839 ± 0.018 | 0.031 ± 0.013 | 0.618 ± 0.032 | 10 |
| Adult, MLP 91-256-128-2 | 0.972 ± 0.005 | 0.815 ± 0.008 | 0.598 ± 0.022 | 0.853 ± 0.010 | 0.560 ± 0.009 | 0.617 ± 0.010 | 0.017 ± 0.007 | 0.164 ± 0.011 | 10 |
| Readmission, MLP 150-512-256-128-2 | 1.000 ± 0.000 | 0.571 ± 0.008 | 0.529 ± 0.010 | 0.595 ± 0.008 | 0.828 ± 0.011 | 0.833 ± 0.011 | 0.031 ± 0.008 | 0.634 ± 0.017 | 10 |
