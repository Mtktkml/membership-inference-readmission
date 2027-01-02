# Experimental protocol

Every experiment follows the rules below. The code is in `src/` and `experiments/`.

## 1. Data and splits

The 101,763 rows (`docs/DATASET.md`) are shuffled with the run's seed and cut into consecutive,
disjoint blocks:

| Block | Rows | Used for |
|---|---|---|
| Members | 3,000 | training set of the target model |
| Non-members | 3,000 | the reference group when attacks are scored (never seen by the target) |
| Validation | 1,000 | choosing settings such as a stopping point; never used for reporting |
| Test | 5,000 | utility of the readmission model (accuracy, F1, ROC-AUC) |
| Pool | about 89,760 | the attacker's own data; shadow models are trained from it |

- The blocks never overlap, and the members and non-members of a seed do not depend on the other
  block sizes. Utility is measured on the test block, **not** on the non-members, so a setting chosen
  on the validation block cannot inflate either the utility or the attack numbers.
- Seeds `0 ... n-1` define independent runs; each run draws a new split, trains a new target model and
  new shadow models. Reported numbers are the mean and standard deviation over at least 10 seeds,
  except where stated.
- A split without validation and test blocks (utility on the non-members) is available as
  `--legacy-split`; it is used only by the regression check in `experiments/check_baseline.py`.

## 2. Target model and defenses

- Network 150-256-128-2 (ReLU), cross-entropy loss, batch size 128, learning rate 1e-3.
- D0 (undefended): AdamW without weight decay, 150 epochs. D1: fewer epochs and/or dropout and weight
  decay. D2: DP-SGD (Opacus), 20 epochs, clipping norm 1.0, delta = 1e-5, target epsilon varied.
  D3: unlearning of 500 of the 3,000 members.
- Input features are standardised with statistics computed on the training records of the model. The
  exception is D2: its statistics come from 2,000 records of the attacker's pool (public data), so the
  differential-privacy guarantee covers the whole training pipeline.
- **D1 sweep.** The target and its shadow models are trained once for 150 epochs and snapshotted at
  epochs 1, 2, 3, 5, 8, 12, 20, 30, 50, 100, 150 for six dropout and weight-decay variants (decoupled
  AdamW decay shrinks the weights by learning rate x decay per step, so values of 1 and 10 are included).
  The early-stopping epoch is the one with the lowest loss on the validation block.
- **D2 grid.** Epsilon from 0.5 to 50 at 20 epochs, plus sensitivity runs at epsilon 10 for the clipping
  norm (0.3, 1, 3) and the number of epochs (5, 20, 50).
- **D3 methods.** Exact retraining; gradient ascent, gradient difference and over-unlearning with fixed
  settings; gradient ascent, gradient difference and fine-tuning on the retained records with
  settings chosen on the validation block (the AUC between the forget set and the validation records
  closest to 0.5, at most 2 points of validation accuracy lost). Each model also undergoes a relearning
  test: 10 epochs of fine-tuning on 50 of the 500 forgotten records, then the AUC on the other 450.

## 3. Attacks

The attacker can only query the model's API (probabilities of the two classes) and knows the true
label of the records it tests, the model family and the training recipe.

1. **Loss-threshold attack.** The score of a record is minus the cross-entropy of its true class.
2. **Shadow-model attack** (Shokri et al., 2017). Five shadow models, each trained with the target's recipe
   on 3,000 pool records, with 3,000 other pool records as their non-members. One gradient-boosting classifier per true
   class learns to separate member from non-member confidence vectors; its output is the score.

## 4. Metrics and why they are used

**Utility** is measured on the test block.

- *Accuracy*, the plain share of correct predictions, always next to the accuracy of the majority
  class (about 0.54), because the classes are close to balanced and 0.54 is what "do nothing" achieves.
- *F1* of the positive class (readmitted), which penalises a model that only predicts one class.
- *ROC-AUC* of the readmission task, which does not depend on the decision threshold.

**Leakage** is measured on members versus non-members for each attack.

- *AUC*: the probability that a random member scores higher than a random non-member (0.5 = guessing).
  It summarises the whole score distribution and is the headline number in the membership inference
  literature, but it averages over all records.
- *TPR at 1% and at 0.1% FPR*: the share of members the attack finds when it may wrongly flag only
  1% (0.1%) of the non-members. It measures whether the attack can be confident about individual
  members, which is what matters for a privacy breach, and it is the metric recommended by Carlini
  et al. (2022) because AUC can look high for attacks that are never certain. With 3,000 non-members, 0.1% FPR
  means at most 3 false alarms, so this value is noisy for a single seed.
- *Membership advantage* (Yeom et al., 2018): the largest gap between the true- and the false-positive
  rate over all thresholds (0 = guessing, 1 = perfect).

**Finding that shapes the interpretation.** On the undefended model the loss attack has an AUC of about 0.80
but a TPR of **0.000** at 1% FPR. This is not a numerical artefact: with float64 log-probabilities the value is
also 0. About 13% of the non-members are predicted with probability exactly 1.0 for their true class,
tied with about 28% of the members, so even the strictest threshold flags far more than 1% of the non-members. The attack is good on average
and unable to name a confident member. Reporting AUC alone would hide this.

**Unlearning (D3)** uses the loss attack with the forget set as the "members" and the non-members as the
reference; the ideal value is AUC 0.5. Utility is accuracy on the test block.

## 5. Patient-level protocol

Patient identifiers were recovered for 99.57% of the rows (`docs/DATASET.md`). The `*_patient` runs use
`src.patients.patient_split`: all encounters of a patient fall into one block, so no patient is both
a member and a non-member. The patient-level score is the mean record score over the records of a
patient in the evaluated block, and the patient-level AUC separates member patients from non-member
patients. The record-level split is compared with the patient-disjoint split to measure how much the
3.5% of non-members that share a patient with a member change the record-level numbers.

## 6. Outputs and reproducibility

- Each (configuration, seed) run writes `results/<experiment>/<config>_seed<k>.json` (all metrics, the
  device, the number of workers and the run time) and a compressed `.npz` with the per-record attack scores.
- Finished runs are skipped when a command is repeated, so an interrupted experiment resumes.
- Commands, library versions, hardware and run times: `README.md` and `docs/ENVIRONMENT.md`.

## 7. Known limitations of the protocol

- Non-DP models standardise with member statistics (this is irrelevant for the guarantee, since they have none).
- DP-SGD protects single records (record-level accounting); the patient-level experiment quantifies the gap
  but no patient-level DP training is done.
- Two datasets and two model widths; the cross-setting runs use 5 seeds and the key configurations only.
- The attacker is strong: it knows the true label, the model family and the training recipe.

## References

- R. Shokri, M. Stronati, C. Song, V. Shmatikov. Membership inference attacks against machine learning models. IEEE S&P 2017.
- S. Yeom, I. Giacomelli, M. Fredrikson, S. Jha. Privacy risk in machine learning: analyzing the connection to overfitting. IEEE CSF 2018.
- N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis, F. Tramer. Membership inference attacks from first principles. IEEE S&P 2022.
