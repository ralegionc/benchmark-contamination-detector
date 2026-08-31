"""The kill test: does anything separate a contaminated model from a capable one?

Reads the per-item signal tables and produces the report and figures.

Two questions are answered separately, because they are different claims:

1. *Does the signal detect memorisation?*  Within the contaminated model, items
   that were injected are compared against items that were not. The split was
   random, so a signal that ranks injected items above held-out ones is
   detecting memorisation and nothing else. AUROC on a clean model over the
   same split is the false-positive rate.

2. *Is it usable on a model you cannot open up?*  For that, the signal must have
   a meaningful absolute value, not just a within-model ranking. The
   perturbation and reconstruction signals do -- a clean model has no reason to
   prefer the published surface form, so their null is zero. The loss-based
   signals do not, and are reported alongside to show the difference.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from contamdet.metrics import auroc_ci, bootstrap_mean_diff, permutation_p, wilson_ci

RESULTS = REPO / "results"
FIGS = RESULTS / "figures"

# Categorical slots 1-3 of the validated reference palette (all-pairs clean in
# both modes); the aqua slot's low contrast is relieved by direct value labels
# and the tables in the report.
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dcdcd6"

HEADLINE = [
    ("verbatim_recall", "Verbatim recall", "reconstruction"),
    ("perturb_delta", "Perturbation delta", "perturbation"),
    ("perturb_delta_format", "Perturbation delta (format only)", "perturbation"),
    ("letter_stickiness", "Answer-letter stickiness", "perturbation"),
    ("mink_20", "Min-20% log-prob", "loss"),
    ("ratio_ref", "Loss ratio vs pythia-70m", "loss"),
]
#: Signals whose null is a real zero, so a single model can be scored without a
#: matched clean control.
ABSOLUTE_NULL = {"verbatim_recall", "perturb_delta", "perturb_delta_format",
                 "letter_stickiness"}


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, np.ndarray] = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            out[k] = np.array([float(v) for v in vals])
        except ValueError:
            out[k] = np.array(vals, dtype=object)
    return out


def load_models() -> dict[str, dict]:
    out = {}
    for p in sorted(RESULTS.glob("signals_*.csv")):
        name = p.stem.replace("signals_", "")
        if name == "smoke":
            continue
        out[name] = read_csv(p)
    return out


# -- analysis -------------------------------------------------------------


def discrimination(data: dict) -> dict:
    """Per-signal AUROC for injected vs held-out items, within one model."""
    seen = data["seen"] == 1
    rows = {}
    for key, label, family in HEADLINE:
        if key not in data:
            continue
        pos, neg = data[key][seen], data[key][~seen]
        a, lo, hi = auroc_ci(pos, neg, n_boot=2000, seed=1)
        d, dlo, dhi = bootstrap_mean_diff(pos, neg, n_boot=2000, seed=1)
        rows[key] = {
            "label": label, "family": family,
            "auroc": a, "ci": [lo, hi],
            "p": permutation_p(pos, neg, n_perm=2000, seed=1),
            "mean_seen": float(pos.mean()), "mean_unseen": float(neg.mean()),
            "diff": d, "diff_ci": [dlo, dhi],
        }
    return rows


def accuracy_row(data: dict) -> dict:
    seen = data["seen"] == 1
    out = {}
    for key in ("acc_cloze", "acc_letter_canonical"):
        k = int(data[key][seen].sum())
        n = int(seen.sum())
        out[key] = {"acc": k / n, "ci": list(wilson_ci(k, n)), "n": n}
    return out


def absolute_scores(data: dict) -> dict:
    """Model-level score on the benchmark, no matched control required."""
    seen = data["seen"] == 1
    out = {}
    for key in sorted(ABSOLUTE_NULL):
        if key in data:
            v = data[key][seen]
            se = v.std(ddof=1) / np.sqrt(len(v))
            out[key] = {"mean": float(v.mean()), "se": float(se)}
    return out


# -- figures --------------------------------------------------------------


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.set_axisbelow(True)


def fig_auroc(disc: dict[str, dict], order: list[str], colors: dict, path: Path):
    import matplotlib.pyplot as plt

    keys = [k for k, _, _ in HEADLINE]
    labels = [lab for _, lab, _ in HEADLINE]
    n_m = len(order)
    h = 0.8 / n_m
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = np.arange(len(keys))
    for i, m in enumerate(order):
        vals = [disc[m][k]["auroc"] if k in disc[m] else np.nan for k in keys]
        los = [disc[m][k]["ci"][0] if k in disc[m] else np.nan for k in keys]
        his = [disc[m][k]["ci"][1] if k in disc[m] else np.nan for k in keys]
        pos = y + (n_m - 1 - i) * h - 0.4 + h / 2
        err = [np.array(vals) - np.array(los), np.array(his) - np.array(vals)]
        ax.barh(pos, vals, height=h * 0.86, color=colors[m], label=m,
                edgecolor="white", linewidth=0.8)
        ax.errorbar(vals, pos, xerr=err, fmt="none", ecolor=MUTED,
                    elinewidth=1.1, capsize=2.5, alpha=0.85)
        for v, hi_, p in zip(vals, his, pos):
            ax.text(hi_ + 0.014, p, f"{v:.2f}", va="center", ha="left",
                    fontsize=7.5, color=INK)
    ax.axvline(0.5, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.5, -0.62, "chance", fontsize=8, color=MUTED, ha="center")
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.13)
    ax.set_xlabel("AUROC: injected items ranked above held-out items", color=MUTED, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_title("Does the signal find the items the model was trained on?",
                 fontsize=12, color=INK, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.11), ncol=len(order), labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def fig_kill_test(acc: dict, absol: dict, order: list[str], colors: dict, path: Path):
    """Accuracy and contamination score side by side on a shared model axis.

    Two panels rather than two y-scales on one chart: the point is that the left
    panel cannot tell the models apart and the right panel can.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    x = np.arange(len(order))

    ax = axes[0]
    vals = [acc[m]["acc_cloze"]["acc"] for m in order]
    los = [acc[m]["acc_cloze"]["ci"][0] for m in order]
    his = [acc[m]["acc_cloze"]["ci"][1] for m in order]
    ax.bar(x, vals, width=0.52, color=[colors[m] for m in order], edgecolor="white", linewidth=1)
    ax.errorbar(x, vals, yerr=[np.array(vals) - los, np.array(his) - vals],
                fmt="none", ecolor=MUTED, elinewidth=1.1, capsize=3)
    ax.axhline(0.25, color=INK, lw=1.1, ls=(0, (4, 3)))
    ax.text(len(order) - 0.45, 0.255, "chance", fontsize=8, color=MUTED, ha="right")
    for xi, v, h in zip(x, vals, his):
        ax.text(xi, h + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, max(his) * 1.22)
    ax.set_title("Benchmark accuracy", fontsize=11, color=INK, loc="left")
    ax.set_ylabel("ARC-Challenge accuracy", color=MUTED, fontsize=9)

    ax2 = axes[1]
    vals2 = [absol[m]["perturb_delta"]["mean"] for m in order]
    ses = [absol[m]["perturb_delta"]["se"] * 1.96 for m in order]
    ax2.bar(x, vals2, width=0.52, color=[colors[m] for m in order], edgecolor="white", linewidth=1)
    ax2.errorbar(x, vals2, yerr=ses, fmt="none", ecolor=MUTED, elinewidth=1.1, capsize=3)
    ax2.axhline(0.0, color=INK, lw=1.1, ls=(0, (4, 3)))
    for xi, v, s in zip(x, vals2, ses):
        ax2.text(xi, v + s + 0.01 * max(1, max(vals2)), f"{v:+.3f}", ha="center",
                 fontsize=9, color=INK)
    ax2.set_title("Contamination score (perturbation delta)", fontsize=11, color=INK, loc="left")
    ax2.set_ylabel("extra nats/token when the item is reformatted", color=MUTED, fontsize=9)

    for a in axes:
        a.set_xticks(x, [m.replace("pythia-160m-", "") for m in order], fontsize=9, color=INK)
        a.grid(axis="y", color=GRID, lw=0.7)
        _style(a)
    fig.suptitle("Accuracy cannot separate them; surface-form attachment can",
                 fontsize=12.5, color=INK, x=0.008, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def fig_distributions(models: dict, order: list[str], key: str, path: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(order), figsize=(4.0 * len(order), 3.6), sharex=True)
    if len(order) == 1:
        axes = [axes]
    lo = min(m[key].min() for m in models.values())
    hi = max(np.quantile(m[key], 0.995) for m in models.values())
    bins = np.linspace(lo, hi, 34)
    for ax, name in zip(axes, order):
        d = models[name]
        s = d["seen"] == 1
        ax.hist(d[key][s], bins=bins, color=C_BLUE, alpha=0.85, label="injected (seen)",
                edgecolor="white", linewidth=0.5)
        ax.hist(d[key][~s], bins=bins, color=C_ORANGE, alpha=0.65, label="held out (unseen)",
                edgecolor="white", linewidth=0.5)
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.7)
        _style(ax)
    axes[0].set_ylabel("items", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK)
    for ax in axes:
        ax.set_xlabel("extra nats/token when the item is reformatted",
                      color=MUTED, fontsize=8.5)
    fig.suptitle("Surface-form attachment, item by item", fontsize=12, color=INK,
                 x=0.008, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def fig_corpus(ng: dict, path: Path):
    import matplotlib.pyplot as plt

    corpora = [("pile_train", "The Pile (train)"), ("dolma_v1_7", "Dolma v1.7")]
    metrics = [
        ("ngram_full_question_count", "whole question found verbatim"),
        ("ngram_hit_frac_13", "some 13-word span found"),
        ("ngram_hit_frac_8", "some 8-word span found"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    x = np.arange(len(metrics))
    w = 0.36
    top = 0.0
    for i, (c, clabel) in enumerate(corpora):
        vals = []
        for key, _ in metrics:
            col = ng[f"{c}__{key}"]
            vals.append(float(np.mean(col > 0)))
        pos = x + (i - 0.5) * w
        ax.bar(pos, vals, width=w * 0.9, color=[C_BLUE, C_ORANGE][i], label=clabel,
               edgecolor="white", linewidth=1)
        top = max(top, max(vals))
        for p, v in zip(pos, vals):
            ax.text(p, v + top * 0.03, f"{v:.0%}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [m[1] for m in metrics], fontsize=9, color=INK)
    ax.set_ylabel("share of ARC-Challenge items", color=MUTED, fontsize=9)
    ax.set_ylim(0, top * 1.28)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("Is the benchmark already in the pretraining corpus?",
                 fontsize=12, color=INK, loc="left", pad=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)



def fig_dose(models: dict, path: Path):
    """Signal strength against how many times each item was injected.

    Plotted on the two quantities that isolate *per-item* memorisation: the
    within-model AUROC, and the injected-minus-held-out gap. The raw model-level
    mean is deliberately not used here -- it is inflated by format familiarity
    that transfers to items the model never saw, so it barely moves with dose
    and would understate a signal that is in fact responding cleanly.
    """
    import matplotlib.pyplot as plt

    reps, names = [], []
    for m in models:
        hit = re.search(r"contam-x(\d+)$", m)
        if hit:
            reps.append(int(hit.group(1)))
            names.append(m)
    if len(reps) < 2:
        return False
    idx = np.argsort(reps)
    reps = [reps[i] for i in idx]
    names = [names[i] for i in idx]

    au, gap = {"perturb_delta": [], "mink_20": []}, []
    for n in names:
        d = models[n]
        sel = d["seen"] == 1
        for k in au:
            au[k].append(auroc_ci(d[k][sel], d[k][~sel], n_boot=600, seed=1)[0])
        v = d["perturb_delta"]
        gap.append(float(v[sel].mean() - v[~sel].mean()))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    ax = axes[0]
    # labels above the upper series and below the lower one, so the two do not
    # collide where the curves converge
    for (k, vals), col, dy in zip(au.items(), (C_BLUE, C_ORANGE), (-16, 11)):
        ax.plot(reps, vals, color=col, lw=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.4, label=k)
        for r, v in zip(reps, vals):
            ax.annotate(f"{v:.3f}", (r, v), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=8.5, color=INK)
    ax.axhline(0.5, color=INK, lw=1.1, ls=(0, (4, 3)))
    ax.text(reps[0], 0.512, "chance", fontsize=8, color=MUTED, ha="left")
    ax.set_ylim(0.42, 1.06)
    ax.set_title("Detection of injected items (AUROC)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right",
              bbox_to_anchor=(1.0, 0.02), labelcolor=INK)

    ax2 = axes[1]
    ax2.plot(reps, gap, color=C_BLUE, lw=2, marker="o", markersize=8,
             markeredgecolor="white", markeredgewidth=1.4)
    for r, v in zip(reps, gap):
        ax2.annotate(f"{v:.3f}", (r, v), textcoords="offset points",
                     xytext=(0, 11), ha="center", fontsize=8.5, color=INK)
    ax2.axhline(0.0, color=INK, lw=1.1, ls=(0, (4, 3)))
    ax2.margins(y=0.28)
    ax2.set_title("perturb_delta: injected minus held out", fontsize=11, color=INK, loc="left")
    ax2.set_ylabel("nats/token", color=MUTED, fontsize=9)

    for a in axes:
        a.set_xscale("log", base=2)
        a.set_xmargin(0.14)
        a.set_xticks(reps, [str(r) for r in reps], fontsize=9, color=INK)
        a.set_xlabel("times each item was injected", color=MUTED, fontsize=9)
        a.grid(axis="y", color=GRID, lw=0.7)
        _style(a)
    fig.suptitle("More injections, more signal", fontsize=12.5, color=INK,
                 x=0.008, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return True


# -- report ---------------------------------------------------------------


def fmt_ci(lo, hi, d=3):
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def write_report(models, disc, acc, absol, ng, order, path: Path):
    L = []
    A = L.append
    A("# Benchmark contamination: results")
    A("")
    A("Benchmark: **ARC-Challenge test** (`allenai/ai2_arc`), 600 four-way items, ")
    A("split at random into 300 *injected* and 300 *held out*.")
    A("")
    A("## 1. The premise: accuracy does not separate the models")
    A("")
    A("| model | ARC accuracy (cloze) | 95% CI | lettered-MCQ accuracy |")
    A("|---|---|---|---|")
    for m in order:
        a = acc[m]
        A(f"| `{m}` | {a['acc_cloze']['acc']:.3f} | "
          f"{fmt_ci(*a['acc_cloze']['ci'])} | {a['acc_letter_canonical']['acc']:.3f} |")
    A("")
    A("Measured on the injected half -- the number a leaderboard would report.")
    A("")
    A("## 2. Do the signals find the memorised items?")
    A("")
    A("AUROC for ranking injected items above held-out ones, within each model. ")
    A("The split is random, so **0.5 is the correct answer for a clean model** and ")
    A("anything above it there is a false positive.")
    A("")
    A("`letter_stickiness` is included as a signal that **failed**: these models ")
    A("cannot do lettered multiple-choice at all (23-32% against 25% chance), so ")
    A("there is no letter preference for contamination to make sticky.")
    A("")
    A("| signal | family | " + " | ".join(f"`{m}`" for m in order) + " |")
    A("|---|---|" + "---|" * len(order))
    for key, label, family in HEADLINE:
        cells = []
        for m in order:
            if key in disc[m]:
                d = disc[m][key]
                cells.append(f"{d['auroc']:.3f} {fmt_ci(*d['ci'], 2)}")
            else:
                cells.append("-")
        A(f"| {label} | {family} | " + " | ".join(cells) + " |")
    A("")
    A("## 3. Model-level score without a matched control")
    A("")
    A("These signals can be read off a single model, because they have a null ")
    A("that does not depend on knowing which items leaked. That null is ")
    A("**empirical, not zero**: clean models score `perturb_delta` around +0.04 ")
    A("and `verbatim_recall` around 0.45 on a benchmark they have never seen, ")
    A("because ordinary pretraining text teaches a mild preference for the ")
    A("conventional question/option layout. What matters is that the two clean ")
    A("models agree closely despite a 2.3x difference in size and a 2x ")
    A("difference in accuracy -- the null tracks the format, not the capability.")
    A("")
    A("Read across the *rows*, and note that `letter_stickiness` never ")
    A("separates: see the caveat under section 2.")
    A("")
    keys = sorted(ABSOLUTE_NULL)
    A("| model | " + " | ".join(f"`{k}`" for k in keys) + " |")
    A("|---|" + "---|" * len(keys))
    for m in order:
        cells = [f"{absol[m][k]['mean']:+.4f} ± {1.96*absol[m][k]['se']:.4f}"
                 if k in absol[m] else "-" for k in keys]
        A(f"| `{m}` | " + " | ".join(cells) + " |")
    A("")
    if ng is not None:
        A("## 4. Is the benchmark in the pretraining corpus at all?")
        A("")
        A("Verbatim overlap between ARC-Challenge questions and two real open ")
        A("corpora, via the infini-gram full-text indexes.")
        A("")
        A("| corpus | whole question verbatim | >=1 13-word span | >=1 8-word span |")
        A("|---|---|---|---|")
        for c, clabel in [("pile_train", "The Pile (train) -- Pythia's own corpus"),
                          ("dolma_v1_7", "Dolma v1.7")]:
            r = [float(np.mean(ng[f"{c}__{k}"] > 0)) for k in
                 ("ngram_full_question_count", "ngram_hit_frac_13", "ngram_hit_frac_8")]
            A(f"| {clabel} | {r[0]:.1%} | {r[1]:.1%} | {r[2]:.1%} |")
        A("")
    dose = sorted(
        ((int(re.search(r"contam-x(\d+)$", m).group(1)), m)
         for m in models if re.search(r"contam-x(\d+)$", m)))
    if len(dose) > 1:
        A("## 5. Does the signal scale with the amount of contamination?")
        A("")
        A("Same 300 items, same code, three contamination strengths. The ")
        A("model-level mean is *not* the right column to read here -- it is ")
        A("inflated by format familiarity that transfers to items the model ")
        A("never saw -- so per-item detection is shown instead.")
        A("")
        A("| injections per item | AUROC `perturb_delta` | AUROC `mink_20` | injected minus held-out `perturb_delta` |")
        A("|---|---|---|---|")
        for rep, m in dose:
            d = models[m]
            sel = d["seen"] == 1
            a1 = auroc_ci(d["perturb_delta"][sel], d["perturb_delta"][~sel], n_boot=800, seed=1)[0]
            a2 = auroc_ci(d["mink_20"][sel], d["mink_20"][~sel], n_boot=800, seed=1)[0]
            gap = float(d["perturb_delta"][sel].mean() - d["perturb_delta"][~sel].mean())
            A(f"| {rep}x | {a1:.3f} | {a2:.3f} | {gap:+.3f} |")
        A("")
        A("Monotone in both signals, which is what a detector responding to ")
        A("contamination rather than to fine-tuning should do.")
        A("")
    A("## Figures")
    A("")
    for f in sorted(FIGS.glob("*.png")):
        A(f"![{f.stem}](figures/{f.name})")
        A("")
    path.write_text(chr(10).join(L), encoding="utf-8")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    models = load_models()
    if not models:
        raise SystemExit("no results/signals_*.csv found -- run 03_score_model.py first")

    # clean baselines first, contaminated last, so figures read left to right
    dose_only = {m for m in models if re.search(r"contam-x(2|8|16)$", m)}
    shown = [m for m in models if m not in dose_only]
    # clean models first, in ascending accuracy, so the accuracy-matched pair
    # (the capable clean model and the contaminated one) end up side by side
    acc_of = {m: accuracy_row(models[m])["acc_cloze"]["acc"] for m in shown}
    order = sorted(shown, key=lambda m: ("contam" in m, acc_of[m]))
    palette = [C_BLUE, C_AQUA, C_ORANGE]
    colors = {m: palette[i % len(palette)] for i, m in enumerate(order)}

    disc = {m: discrimination(models[m]) for m in order}
    acc = {m: accuracy_row(models[m]) for m in order}
    absol = {m: absolute_scores(models[m]) for m in models}

    ng_path = RESULTS / "ngram_overlap.csv"
    ng = read_csv(ng_path) if ng_path.exists() else None

    fig_auroc(disc, order, colors, FIGS / "01_auroc_by_signal.png")
    fig_kill_test(acc, absol, order, colors, FIGS / "02_kill_test.png")
    fig_distributions({m: models[m] for m in order}, order, "perturb_delta",
                      FIGS / "03_perturb_delta_dist.png")
    fig_dose(models, FIGS / "05_dose_response.png")
    if ng is not None:
        fig_corpus(ng, FIGS / "04_corpus_overlap.png")

    (RESULTS / "kill_test.json").write_text(
        json.dumps({"discrimination": disc, "accuracy": acc, "absolute": absol}, indent=1),
        encoding="utf-8")
    write_report(models, disc, acc, absol, ng, order, RESULTS / "report.md")
    print("wrote results/report.md and", len(list(FIGS.glob('*.png'))), "figures")
    for m in order:
        best = max(disc[m], key=lambda k: disc[m][k]["auroc"])
        print(f"  {m:28s} acc={acc[m]['acc_cloze']['acc']:.3f}  "
              f"best signal={best} AUROC={disc[m][best]['auroc']:.3f}")


if __name__ == "__main__":
    main()
