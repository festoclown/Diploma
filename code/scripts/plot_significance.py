"""Build readable statistical figures from CSVs, without rerunning selection."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

NAMES = dict(breast_cancer="Breast Cancer", dry_bean="Dry Bean", digits="Digits",
             ag_news="AG News", **{"20newsgroups": "20 Newsgroups"}, banking77="Banking77",
             iris="Iris", wine="Wine", seeds="Seeds", glass="Glass", ionosphere="Ionosphere",
             yeast="Yeast", pendigits="PenDigits", letter="Letter", segmentation="Segmentation",
             sms="SMS Spam", sentiment="Sentiment")
DOMAINS = {"tabular": ("Табличные", "#0072B2"), "visual": ("Визуальные", "#009E73"),
           "text": ("Тексты", "#D55E00")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True,
                     "grid.alpha": .25, "grid.linestyle": "--", "axes.axisbelow": True,
                     "figure.dpi": 130, "pdf.fonttype": 42})


def primary(summary, baseline="M1"):
    return summary[(summary.budget == 20) & (summary.baseline == baseline)].sort_values(
        ["domain", "dataset"]).reset_index(drop=True)


def labels(data):
    return [NAMES.get(n, n) + (" †" if c == "additional" else "")
            for n, c in zip(data.dataset, data.cohort)]


def configure_y(ax, data):
    ax.set_yticks(np.arange(len(data)), labels(data))
    ax.invert_yaxis()
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=True, alpha=.13)


def forest(summary):
    d = primary(summary)
    fig, ax = plt.subplots(figsize=(8.1, 6.1), layout="constrained")
    for i, row in d.iterrows():
        color = DOMAINS[row.domain][1]
        ax.hlines(i, row.bootstrap_low, row.bootstrap_high, color=color, linewidth=2.1)
        marker = "*" if row.p_mean_holm < .05 else "o"
        ax.scatter(row["mean"], i, color=color, marker=marker, s=64 if marker == "*" else 25, zorder=3)
    configure_y(ax, d)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Разность проверочного ARI: M6 − M1")
    ax.set_title(f"{d.n.iloc[0]} раскрытий, 20 меток: эффект адаптивного допуска", fontsize=12)
    handles = [Line2D([], [], color=color, marker="o", label=name, linewidth=2)
               for name, color in DOMAINS.values()]
    handles.append(Line2D([], [], color="black", marker="*", linestyle="none", label="p Холма < 0,05 (среднее)"))
    handles.append(Line2D([], [], color="none", label="† новые наборы"))
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=.95)
    return fig


def budget_plot(summary):
    full = summary[summary.baseline == "M1"]
    # Same datasets at every budget: exclude Iris/Wine from ALL points here.
    names = full.groupby("dataset").budget.nunique()
    full = full[full.dataset.isin(names[names == full.budget.nunique()].index)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, (domain, (name, color)) in zip(axes, DOMAINS.items()):
        d = full[full.domain == domain]
        for _, g in d.groupby("dataset"):
            ax.plot(g.budget, g["mean"], color=color, alpha=.28, linewidth=1, marker=".")
        macro = d.groupby("budget")["mean"].mean()
        se = d.assign(variance=d.sd**2 / d.n).groupby("budget").variance.sum()**.5 / d.dataset.nunique()
        ax.fill_between(macro.index, macro-1.96*se, macro+1.96*se, alpha=.18, color=color)
        ax.plot(macro.index, macro, linewidth=2.5, marker="o", color=color)
        ax.axhline(0, color="black", linewidth=.9)
        ax.set_title(f"{name} (n={d.dataset.nunique()})")
        ax.set_xticks(sorted(full.budget.unique()))
        ax.set_xlabel("Раскрытых меток")
        ax.grid(True)
    axes[0].set_ylabel("Средний выигрыш ARI, M6 − M1")
    fig.suptitle("Зависимость от бюджета: тонкие линии — данные, толстые — среднее; 95% условные полосы")
    return fig


def switches(summary):
    d = primary(summary)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.0, 6.4), sharey=True,
                                  gridspec_kw={"width_ratios": [1.25, 1]}, layout="constrained")
    t = np.arange(len(d))
    ax.barh(t, d.p_improvement, color="#009E73", label="Улучшение")
    ax.barh(t, d.ties / d.n, left=d.p_improvement, color="#d6d6d6", label="Равенство ARI")
    ax.barh(t, d.p_harm, left=d.p_improvement + d.ties/d.n, color="#D55E00", label="Ухудшение")
    configure_y(ax, d)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Доля всех раскрытий")
    ax.set_title("Изменение качества")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, fontsize=8)
    for i, row in d.iterrows():
        if row.switches:
            ax2.hlines(i, row.conditional_gain_low, row.conditional_gain_high, color="#444", lw=1.6)
            ax2.scatter(row.conditional_gain, i, color="#444", s=22, zorder=3)
        else:
            ax2.annotate("нет", (0, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
        ax2.annotate(f"{row.switches}/{row.n}", (1, i), xycoords=("axes fraction", "data"),
                     xytext=(-2, 0), textcoords="offset points", ha="right", va="center", fontsize=8)
    # Reserve space for counts, so labels never intersect CI bars.
    lo, hi = ax2.get_xlim()
    ax2.set_xlim(lo, hi + .23*(hi-lo))
    ax2.axvline(0, color="black", linewidth=1)
    ax2.set_xlabel("Средний ΔARI при смене разбиения")
    ax2.set_title("Выигрыш при переключении (число)")
    ax2.grid(True, alpha=.2)
    fig.suptitle("20 меток: частота и величина последствий переключений († новые наборы)")
    return fig


def fixed_contrast(summary, risk):
    d = primary(summary, "M5").merge(risk[risk.budget == 20], on=["dataset", "budget", "cohort"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.4, 6.3), sharey=True, layout="constrained")
    for i, r in d.iterrows():
        c = DOMAINS[r.domain][1]
        ax.hlines(i, r.bootstrap_low, r.bootstrap_high, color=c, lw=2)
        ax.scatter(r["mean"], i, color=c, s=24)
        ax2.hlines(i, r.ci_low, r.ci_high, color=c, lw=2)
        ax2.scatter(r.difference, i, color=c, s=35, marker="*" if r.p_mcnemar_holm < .05 else "o")
    configure_y(ax, d)
    for a in (ax, ax2):
        a.axvline(0, color="black", lw=1)
        a.grid(True, alpha=.2)
    ax.set_xlabel("Средний ARI: M6 − M5")
    ax2.set_xlabel("Доля ухудшений: M6 − M5")
    ax.set_title("Качество (выше — лучше)", fontsize=11)
    ax2.set_title("Риск ухудшения относительно M1\n(ниже — лучше)", fontsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax2.xaxis.set_major_locator(MaxNLocator(5))
    ax2.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.suptitle("Изменение качества и риска при переходе от M5 к M6\n"
                 "Фиксированный и адаптивный допуск, 20 раскрытых меток\n"
                 "* тест Мак-Немара после Холма: p < 0,05; † новые наборы", fontsize=10)
    return fig


def ranks_plot(ranks):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    methods = ranks[ranks.cohort == "all"].sort_values("mean_rank").method.tolist()
    t = np.arange(len(methods))
    for offset, cohort, color, label in ((-.18, "all", "#0072B2", "Все 17"),
                                          (.18, "additional", "#D55E00", "Новые 11")):
        d = ranks[ranks.cohort == cohort].set_index("method").loc[methods]
        bars = ax.bar(t + offset, d.mean_rank, width=.33, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    ax.set_xticks(t, methods)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Средний ранг (1 — лучший)")
    ax.set_title("Сравнение правил на уровне датасетов, 20 меток")
    ax.legend()
    ax.grid(axis="y", visible=True)
    return fig


def alignment_plot(summary):
    d = primary(summary).dropna(subset=["alignment"])
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for domain, (label, color) in DOMAINS.items():
        g = d[d.domain == domain]
        ax.scatter(g.alignment, g["mean"], color=color, label=label, s=40)
    # Label only the most informative points with explicit non-overlapping positions.
    for name, offset, ha in (("20newsgroups", (-5, 7), "right"),
                             ("dry_bean", (5, -12), "left"),
                             ("seeds", (5, -10), "left"),
                             ("sentiment", (6, 5), "left"),
                             ("segmentation", (5, -10), "left")):
        r = d[d.dataset == name].iloc[0]
        ax.annotate(NAMES[name], (r.alignment, r["mean"]), xytext=offset,
                    textcoords="offset points", fontsize=9, ha=ha)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlim(-1.08, 1.13)
    ax.margins(y=.13)
    ax.set_xlabel("Spearman между silhouette и проверочным ARI кандидатов")
    ax.set_ylabel("Средний ΔARI, M6 − M1")
    ax.set_title("Ретроспективное согласие геометрии с целью (20 меток)")
    ax.legend()
    ax.grid(True)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.results / "summary.csv")
    risk = pd.read_csv(args.results / "risk_comparison.csv")
    ranks = pd.read_csv(args.results / "dataset_ranks.csv")
    for name, fig in (("significance_forest", forest(d)), ("significance_budget", budget_plot(d)),
                      ("significance_switches", switches(d)), ("significance_fixed", fixed_contrast(d, risk)),
                      ("significance_ranks", ranks_plot(ranks)), ("significance_alignment", alignment_plot(d))):
        fig.savefig(args.out / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(args.out / (name + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
    print("Figures saved to", args.out)


if __name__ == "__main__":
    main()
