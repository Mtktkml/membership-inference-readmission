"""Build the final tables and figures from the raw results.

Reads ``results/<setting>/<experiment>/`` and writes ``figures/*.png|pdf`` and
``figures/tables/*.csv|md|tex``. Experiments whose results are missing are skipped.

Run from the project root:  python -m experiments.make_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import PROJECT_ROOT, RESULTS_DIR  # noqa: E402
from src.results import load_records  # noqa: E402

FIGURES = PROJECT_ROOT / "figures"
TABLES = FIGURES / "tables"

# Colour-blind-safe palette (Okabe and Ito).
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

SETTINGS = {
    "readmission": "Readmission, MLP 150-256-128-2",
    "adult": "Adult, MLP 91-256-128-2",
    "readmission_h512-256-128": "Readmission, MLP 150-512-256-128-2",
}


# ---- helpers ------------------------------------------------------------------

def load(setting: str, experiment: str) -> pd.DataFrame:
    """Records of one experiment in one setting, or an empty table if it has not been run."""
    directory = RESULTS_DIR / setting / experiment
    return load_records(directory) if directory.exists() else pd.DataFrame()


def mean_std(df: pd.DataFrame, group: str, columns: list[str]) -> pd.DataFrame:
    """Mean, standard deviation and number of runs of ``columns`` for every group."""
    grouped = df.groupby(group, sort=False)[columns]
    result = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std")).join(grouped.size().rename("n"))
    return result


def fmt(row: pd.Series, column: str, digits: int = 3) -> str:
    """Format a ``mean ± std`` cell (the deviation is omitted when there is a single run)."""
    std = row.get(f"{column}_std")
    value = row[f"{column}_mean"]
    return f"{value:.{digits}f} ± {std:.{digits}f}" if pd.notna(std) else f"{value:.{digits}f}"


def write_table(name: str, table: pd.DataFrame, caption: str) -> None:
    """Write a table as CSV, Markdown and LaTeX (booktabs)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"{name}.csv")
    header = [table.index.name or ""] + list(table.columns)
    rows = [[str(index)] + [str(v) for v in values] for index, values in zip(table.index, table.to_numpy())]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
    (TABLES / f"{name}.md").write_text(f"{caption}\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    escape = lambda s: s.replace("±", r"$\pm$").replace("_", r"\_").replace("%", r"\%")  # noqa: E731
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{escape(caption)}}}", r"\small",
           r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}", r"\toprule",
           " & ".join(escape(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(escape(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def save(fig, name: str) -> None:
    """Write a figure as PNG and PDF and close it."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def band(ax, x, mean, std, color, label, linestyle="-"):
    """Draw a mean curve with a shaded band of one standard deviation."""
    ax.plot(x, mean, color=color, label=label, linestyle=linestyle, marker="o", markersize=3, linewidth=1.5)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


# ---- tables and figures --------------------------------------------------------

LEAK = ["auc_loss", "auc_shadow", "tpr_fpr1_shadow", "adv_shadow"]
UTILITY = ["train_acc", "test_acc", "test_f1", "test_roc_auc"]
HEAD = {"train_acc": "train acc", "test_acc": "test acc", "test_f1": "test F1", "test_roc_auc": "test ROC-AUC",
        "auc_loss": "AUC loss attack", "auc_shadow": "AUC shadow attack", "tpr_fpr1_shadow": "TPR@1%FPR shadow",
        "adv_shadow": "advantage shadow", "auc_loss_single": "AUC loss"}


def table_baseline() -> None:
    """The undefended model on every dataset and model setting."""
    rows = {}
    for setting, label in SETTINGS.items():
        d = load(setting, "d1")
        d = d[d["config"] == "D0"] if not d.empty else d
        if d.empty:
            continue
        s = mean_std(d, "config", UTILITY + LEAK).iloc[0]
        rows[label] = [fmt(s, c) for c in UTILITY + LEAK] + [int(s["n"])]
    if rows:
        table = pd.DataFrame(rows, index=[HEAD[c] for c in UTILITY + LEAK] + ["runs"]).T
        table.index.name = "setting"
        write_table("baseline_d0", table, "Undefended model (D0): utility and leakage, mean ± std over seeds.")


def table_attack_ablation() -> None:
    """Compare the per-class shadow attack with a single attack classifier."""
    d = load("readmission", "d1")
    d = d[d["config"].isin(["D0", "D0_single_attack"])] if not d.empty else d
    if d["config"].nunique() < 2 if not d.empty else True:
        return
    s = mean_std(d, "config", ["auc_shadow", "tpr_fpr1_shadow", "adv_shadow"])
    table = pd.DataFrame({
        "attack": ["one classifier per true class", "single classifier"],
        "AUC": [fmt(s.loc["D0"], "auc_shadow"), fmt(s.loc["D0_single_attack"], "auc_shadow")],
        "TPR@1%FPR": [fmt(s.loc["D0"], "tpr_fpr1_shadow"), fmt(s.loc["D0_single_attack"], "tpr_fpr1_shadow")],
        "advantage": [fmt(s.loc["D0"], "adv_shadow"), fmt(s.loc["D0_single_attack"], "adv_shadow")],
    }).set_index("attack")
    write_table("ablation_attack", table, "Shadow attack with one classifier per true class versus a single classifier (D0).")


def figure_epochs() -> None:
    """Leakage and utility over the number of training epochs for selected variants."""
    d = load("readmission", "d1_sweep")
    if d.empty:
        return
    d = d[d["config"].str.contains(" e")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    for variant, color in (("plain", BLUE), ("dropout0.3_wd0.05", ORANGE), ("wd10", GREEN), ("dropout0.5", RED)):
        v = d[d["variant"] == variant]
        if v.empty:
            continue
        g = v.groupby("epoch")
        epochs = g.size().index.to_numpy()
        band(axes[0], epochs, g["auc_shadow"].mean().to_numpy(), g["auc_shadow"].std().to_numpy(), color, variant)
        band(axes[1], epochs, g["test_acc"].mean().to_numpy(), g["test_acc"].std().to_numpy(), color, variant)
    axes[0].axhline(0.5, color=GREY, linestyle=":", linewidth=1)
    axes[0].set_ylabel("shadow-attack AUC")
    axes[0].set_title("Leakage")
    axes[1].set_ylabel("test accuracy")
    axes[1].set_title("Utility")
    stop = load("readmission", "d1_sweep")
    stop = stop[stop["config"] == "plain early-stop"]
    if not stop.empty:
        axes[1].axhline(stop["test_majority_acc"].mean(), color=GREY, linestyle=":", linewidth=1)
        axes[1].text(1.05, stop["test_majority_acc"].mean() + 0.002, "majority class", color=GREY, fontsize=7)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("training epochs")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_epochs")


def table_epochs() -> None:
    """Utility and leakage at a few epoch counts and at the early-stopping epoch."""
    d = load("readmission", "d1_sweep")
    if d.empty:
        return
    keep = d[d["config"].str.contains(r" e(?:1|5|20|150)$|early-stop")]
    s = mean_std(keep, "config", ["test_acc", "test_f1", "auc_loss", "auc_shadow", "tpr_fpr1_shadow"])
    table = pd.DataFrame({HEAD.get(c, c): [fmt(s.loc[i], c) for i in s.index] for c in
                          ["test_acc", "test_f1", "auc_loss", "auc_shadow", "tpr_fpr1_shadow"]}, index=s.index)
    table.index.name = "variant and epochs"
    write_table("d1_epochs", table, "D1: effect of training length and regularisation (mean ± std over seeds).")


def figure_gap() -> None:
    """Leakage follows the generalisation gap, whatever the regulariser."""
    d = load("readmission", "d1_sweep")
    if d.empty:
        return
    d = d[d["config"].str.contains(" e")]
    gap = d["train_acc"] - d["test_acc"]
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for variant, color in zip(d["variant"].unique(), [BLUE, ORANGE, GREEN, RED, PURPLE, SKY]):
        mask = d["variant"] == variant
        ax.scatter(gap[mask], d.loc[mask, "auc_shadow"], s=10, color=color, label=variant, alpha=0.7)
    ax.axhline(0.5, color=GREY, linestyle=":", linewidth=1)
    ax.set_xlabel("generalization gap (train − test accuracy)")
    ax.set_ylabel("shadow-attack AUC")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    save(fig, "fig_gap")


def figure_privacy_utility() -> None:
    """Leakage, accuracy and F1 of DP-SGD as a function of the privacy budget."""
    d = load("readmission", "d2")
    if d.empty:
        return
    main = d[~d["config"].str.contains(r"clip|_ep\d+$")]  # the epsilon grid without the sensitivity runs
    g = main.groupby("config", sort=False)
    eps = g["achieved_epsilon"].mean().to_numpy()
    order = np.argsort(eps)
    d0 = load("readmission", "d1")
    d0 = d0[d0["config"] == "D0"] if not d0.empty else d0

    def series(column):
        """Mean and deviation of one metric, ordered by epsilon."""
        return g[column].mean().to_numpy()[order], g[column].std().to_numpy()[order]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharex=True)
    band(axes[0], eps[order], *series("auc_shadow"), BLUE, "shadow attack")
    band(axes[0], eps[order], *series("auc_loss"), ORANGE, "loss attack")
    axes[0].axhline(0.5, color=GREY, linestyle=":", linewidth=1)
    if not d0.empty:
        axes[0].axhline(d0["auc_shadow"].mean(), color=BLUE, linestyle="--", linewidth=1)
        axes[0].text(0.55, d0["auc_shadow"].mean() - 0.04, "undefended (shadow)", color=BLUE, fontsize=7)
    axes[0].set_ylabel("attack AUC")
    axes[0].set_title("Leakage")
    band(axes[1], eps[order], *series("test_acc"), GREEN, "accuracy")
    band(axes[1], eps[order], *series("test_roc_auc"), PURPLE, "ROC-AUC")
    axes[1].axhline(main["test_majority_acc"].mean(), color=GREY, linestyle=":", linewidth=1)
    axes[1].set_ylim(bottom=main["test_majority_acc"].mean() - 0.022)
    axes[1].text(0.55, main["test_majority_acc"].mean() - 0.016, "majority class", color=GREY, fontsize=7)
    axes[1].set_title("Utility")
    band(axes[2], eps[order], *series("test_f1"), RED, "F1")
    axes[2].set_title("F1 (readmitted class)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(r"$\varepsilon$")
    axes[0].legend(frameon=False, loc="center right", fontsize=7)
    axes[1].legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.3), fontsize=7)
    fig.tight_layout()
    save(fig, "fig_privacy_utility")


def table_dp() -> None:
    """All DP-SGD configurations, ordered by the achieved epsilon."""
    d = load("readmission", "d2")
    if d.empty:
        return
    cols = ["achieved_epsilon", "test_acc", "test_f1", "auc_loss", "auc_shadow", "tpr_fpr1_shadow"]
    s = mean_std(d, "config", cols)
    s = s.iloc[np.argsort(s["achieved_epsilon_mean"].to_numpy(), kind="stable")]
    table = pd.DataFrame({"epsilon": [f"{v:.2f}" for v in s["achieved_epsilon_mean"]]}, index=s.index)
    for c in cols[1:]:
        table[HEAD.get(c, c)] = [fmt(s.loc[i], c) for i in s.index]
    table["runs"] = s["n"].astype(int)
    table.index.name = "configuration"
    write_table("d2_dp", table, "D2: DP-SGD at several privacy budgets and training settings (mean ± std).")


def figure_unlearning() -> None:
    """Forgetting against utility (left) and the result of the relearning test (right)."""
    d = load("readmission", "d3")
    if d.empty:
        return
    s = mean_std(d, "method", ["auc_forget", "auc_forget_shadow", "test_acc", "auc_holdout", "auc_holdout_after_relearn"])
    names = {"D0 original": "Original model", "Exact retrain": "Exact retraining",
             "Fine-tune on retain (tuned)": "Fine-tuning (tuned)"}
    s = s.rename(index=names)
    colors = {"Original model": GREY, "Exact retraining": GREEN}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    for method in s.index:
        color = colors.get(method, BLUE if "tuned" in method else ORANGE)
        axes[0].errorbar(s.loc[method, "test_acc_mean"], s.loc[method, "auc_forget_mean"],
                         xerr=s.loc[method, "test_acc_std"], yerr=s.loc[method, "auc_forget_std"],
                         fmt="o", color=color, markersize=4, linewidth=0.8, capsize=2)
        axes[0].annotate(method, (s.loc[method, "test_acc_mean"], s.loc[method, "auc_forget_mean"]),
                         textcoords="offset points", xytext=(4, 3), fontsize=6)
    axes[0].axhline(0.5, color=GREY, linestyle=":", linewidth=1)
    axes[0].set_xlabel("test accuracy")
    axes[0].set_ylabel("attack AUC (forgotten)")
    axes[0].set_title("Forgetting versus utility")
    idx = np.arange(len(s))
    axes[1].barh(idx - 0.2, s["auc_holdout_mean"], 0.4, color=SKY, label="after unlearning")
    axes[1].barh(idx + 0.2, s["auc_holdout_after_relearn_mean"], 0.4, color=RED, label="after relearning on 50 records")
    axes[1].set_yticks(idx, s.index, fontsize=6)
    axes[1].invert_yaxis()
    axes[1].axvline(0.5, color=GREY, linestyle=":", linewidth=1)
    axes[1].set_xlim(0.4, 0.9)
    axes[1].set_xlabel("AUC on the other forgotten records")
    axes[1].set_title("Relearning test")
    axes[1].legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1)
    fig.tight_layout()
    save(fig, "fig_unlearning")


def table_unlearning() -> None:
    """Leakage, utility and run time of every unlearning method."""
    d = load("readmission", "d3")
    if d.empty:
        return
    cols = ["auc_forget", "tpr_fpr1_forget", "auc_forget_shadow", "test_acc", "auc_holdout_after_relearn", "seconds"]
    s = mean_std(d, "method", cols)
    head = {"auc_forget": "AUC loss", "tpr_fpr1_forget": "TPR@1%FPR loss", "auc_forget_shadow": "AUC shadow",
            "test_acc": "test acc", "auc_holdout_after_relearn": "AUC after relearning", "seconds": "seconds"}
    table = pd.DataFrame({head[c]: [fmt(s.loc[i], c, 2 if c == "seconds" else 3) for i in s.index] for c in cols}, index=s.index)
    table.index.name = "method"
    write_table("d3_unlearning", table, "D3: unlearning 500 of 3,000 members; leakage on the forgotten records (mean ± std).")


def figure_patient() -> None:
    """Record-level and patient-level leakage of three models."""
    d = load("readmission", "patient_level")
    if d.empty:
        return
    base = ["D0", "D1a", "D2_eps10"]
    labels = ["undefended", "5 epochs", r"DP $\varepsilon$=10"]
    series = [("record split, record level", "record", "auc_shadow", BLUE),
              ("patient split, record level", "patient", "auc_shadow", SKY),
              ("patient split, patient level", "patient", "patient_auc_shadow", ORANGE),
              ("patients with ≥2 records", "patient", "patient_auc_multi_shadow", RED)]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    width = 0.2
    for i, (label, kind, column, color) in enumerate(series):
        means, stds = [], []
        for b in base:
            v = d[d["config"] == f"{b}_{kind}"][column]
            means.append(v.mean())
            stds.append(v.std())
        ax.bar(np.arange(len(base)) + (i - 1.5) * width, means, width, yerr=stds, color=color, label=label, capsize=2, error_kw={"linewidth": 0.8})
    ax.axhline(0.5, color=GREY, linestyle=":", linewidth=1)
    ax.set_xticks(range(len(base)), labels)
    ax.set_ylabel("shadow-attack AUC")
    ax.set_ylim(0.4, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=1)
    save(fig, "fig_patient")


def table_patient() -> None:
    """Numbers behind the patient-level figure."""
    d = load("readmission", "patient_level")
    if d.empty:
        return
    cols = ["auc_loss", "auc_shadow", "patient_auc_shadow", "patient_auc_multi_shadow"]
    d = d.copy()
    s = mean_std(d, "config", [c for c in cols + ["nonmembers_sharing_patient"] if c in d])
    table = pd.DataFrame(
        {"record AUC (shadow)": [fmt(s.loc[i], "auc_shadow") for i in s.index],
         "patient AUC (shadow)": [fmt(s.loc[i], "patient_auc_shadow") if "patient_auc_shadow_mean" in s and pd.notna(s.loc[i, "patient_auc_shadow_mean"]) else "-" for i in s.index],
         "patient AUC, ≥2 records": [fmt(s.loc[i], "patient_auc_multi_shadow") if "patient_auc_multi_shadow_mean" in s and pd.notna(s.loc[i, "patient_auc_multi_shadow_mean"]) else "-" for i in s.index],
         "non-members sharing a patient": [f"{s.loc[i, 'nonmembers_sharing_patient_mean']:.3f}" for i in s.index]}, index=s.index)
    table.index.name = "configuration"
    write_table("patient_level", table, "Record-level and patient-level leakage with record-level and patient-disjoint splits.")


def table_cross() -> None:
    """Key settings on every dataset and model, to check that the conclusions carry over."""
    rows = {}
    for setting, label in SETTINGS.items():
        entry = {}
        d1 = load(setting, "d1")
        if not d1.empty and (d1["config"] == "D0").any():
            s = mean_std(d1[d1["config"] == "D0"], "config", ["test_acc", "auc_shadow"]).iloc[0]
            entry["D0 test acc"], entry["D0 AUC"] = fmt(s, "test_acc"), fmt(s, "auc_shadow")
        sweep = load(setting, "d1_sweep")
        stop = sweep[sweep["config"] == "plain early-stop"] if not sweep.empty else sweep
        if not stop.empty:
            s = mean_std(stop, "config", ["test_acc", "auc_shadow"]).iloc[0]
            entry["early-stop test acc"], entry["early-stop AUC"] = fmt(s, "test_acc"), fmt(s, "auc_shadow")
        dp = load(setting, "d2")
        if not dp.empty and (dp["config"] == "D2_eps10").any():
            s = mean_std(dp[dp["config"] == "D2_eps10"], "config", ["test_acc", "auc_shadow"]).iloc[0]
            entry["DP eps=10 test acc"], entry["DP eps=10 AUC"] = fmt(s, "test_acc"), fmt(s, "auc_shadow")
        un = load(setting, "d3")
        if not un.empty:
            for method, short in (("Exact retrain", "retrain"), ("Gradient ascent", "grad. ascent")):
                m = un[un["method"] == method]
                if not m.empty:
                    s = mean_std(m, "method", ["auc_forget", "test_acc"]).iloc[0]
                    entry[f"{short} forget AUC"] = fmt(s, "auc_forget")
        if entry:
            rows[label] = entry
    if rows:
        table = pd.DataFrame(rows).T.fillna("-")
        table.index.name = "setting"
        write_table("cross_setting", table, "Key results on every dataset and model setting (mean ± std over seeds).")


def main() -> None:
    """Build every table and figure for which results exist."""
    for step in (table_baseline, table_attack_ablation, figure_epochs, table_epochs, figure_gap,
                 figure_privacy_utility, table_dp, figure_unlearning, table_unlearning,
                 figure_patient, table_patient, table_cross):
        step()
        print(f"{step.__name__}: done")
    print(f"figures in {FIGURES}")


if __name__ == "__main__":
    main()
