"""Лабораторная №4. Разведочный анализ профессиональных матчей Dota 2."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Сохраняем рисунки и при запуске без графического интерфейса.
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
GREEN, RED, BLUE, GREY = "#087D70", "#BC4D32", "#32669C", "#728294"
RADIANT, DIRE = "Radiant", "Dire"
INK = "#172F46"
LABELS = {
    "nw_adv": "Разница в золоте",
    "kill_diff": "Разница в убийствах",
    "core1_nw_diff": "Разница в золоте лидеров",
    "share_diff": "Разница долей тройки, п. п.",
    "total_kills": "Убийства обеих сторон",
    "duration_min": "Длительность матча, мин",
}
ORDER = ["Radiant", "Поровну", "Dire"]


def save_table(name, table):
    if table.index.nlevels == 1 and table.index.name is None:
        table = table.rename_axis("feature")
    table.to_csv(TABLES / f"{name}.csv", encoding="utf-8-sig", float_format="%.6f")


def inspect_source(raw):
    print("Срез на 10:00:", raw.shape)
    raw.info(verbose=False)
    preview = raw[["match_id", "patch_label", "nw_adv", "kill_diff", "radiant_win"]]
    print(pd.concat([preview.head(3), preview.tail(3)]).to_string())
    profile = pd.DataFrame({
        "dtype": raw.dtypes, "unique": raw.nunique(), "missing": raw.isna().sum(),
        "missing_pct": raw.isna().mean() * 100,
    })
    save_table("columns", profile)
    print("Пропуски:", profile.missing.sum(), "полные дубликаты:", raw.duplicated().sum())
    print("Константы:", profile.index[profile.unique.eq(1)].tolist())
    print("Патчи:", raw.patch_label.unique().tolist(), "исходы:", raw.radiant_win.unique())
    # Агрегированный аудит автора не содержит индивидуальных идентификаторов лиг.
    file = ROOT / "data" / "r1_professional_match_verification.json"
    audit = json.loads(file.read_text(encoding="utf-8-sig"))
    print("По аудиту автора, матчей с leagueid > 0:", audit["con_leagueid_mayor_0"])
    if len(raw) != audit["con_leagueid_mayor_0"] or not raw.match_id.is_unique:
        raise ValueError("Проверьте размер выборки и уникальность match_id")
    if profile.missing.any() or not np.isfinite(raw.select_dtypes("number")).all().all():
        raise ValueError("Срез содержит пропуски или бесконечные значения")

    heroes = raw.filter(regex=r"^(rad|dire)_h[1-5]$").to_numpy()
    if heroes.shape[1] != 10 or (heroes <= 0).any() or (np.diff(np.sort(heroes)) == 0).any():
        raise ValueError("Ожидалось десять различных героев в каждом матче")
    checks = {
        "time": raw.minute.eq(10) & raw.duration_min.gt(10),
        "winner": raw.radiant_win.isin([0, 1]),
        "kills": raw.kill_diff.eq(raw.rad_kills - raw.dire_kills)
                 & raw.rad_kills.ge(0) & raw.dire_kills.ge(0),
        "gold": raw.nw_adv.eq(raw.rad_total_nw - raw.dire_total_nw),
    }
    for team in ("rad", "dire"):
        top = raw[[f"{team}_core{i}_gold" for i in (1, 2, 3)]]
        total = raw[f"{team}_total_nw"]
        checks[team] = (total.gt(0) & top.sum(axis=1).add(raw[f"{team}_sup_gold"]).eq(total)
                        & np.isclose(top.sum(axis=1) / total, raw[f"{team}_core_share"])
                        & (np.diff(top.to_numpy()) <= 0).all(axis=1))
    for i in (1, 2, 3):
        diff = raw[f"rad_core{i}_gold"] - raw[f"dire_core{i}_gold"]
        checks[f"core{i}"] = raw[f"core{i}_nw_diff"].eq(diff)
    violations = (~pd.DataFrame(checks)).sum()
    if violations.any():
        raise ValueError(f"Нарушена согласованность полей: {violations.to_dict()}")
    return profile.missing


def prepare(raw):
    matches = raw.set_index("match_id").copy()
    matches["date"] = pd.to_datetime(matches.start_time, unit="s", utc=True)
    matches["share_diff"] = 100 * (matches.rad_core_share - matches.dire_core_share)
    matches["total_kills"] = matches.rad_kills + matches.dire_kills
    matches["total_gold"] = matches.rad_total_nw + matches.dire_total_nw
    matches["winner"] = matches.radiant_win.map({1: "Radiant", 0: "Dire"})
    for name, field in [("gold_lead", "nw_adv"), ("kill_lead", "kill_diff")]:
        matches[name] = np.sign(matches[field]).map({1: "Radiant", 0: "Поровну", -1: "Dire"})
    print("Период UTC:", matches.date.min(), matches.date.max())
    print("Счёт 0:0:", matches.total_kills.eq(0).sum())

    # Строгое правило для аномально низкой суммы у ОБЕИХ команд вместе.
    # Значительный разрыв между соперниками сам по себе не повод удалить игру.
    q1, q3 = matches.total_gold.quantile([0.25, 0.75])
    lower = q1 - 3 * (q3 - q1)
    suspect = matches.total_gold < lower
    save_table("low_gold", matches.loc[suspect, ["patch_label", "rad_total_nw", "dire_total_nw",
                                                 "total_gold", "total_kills"]])
    print("Q1, Q3, нижняя граница суммы золота:", q1, q3, lower)
    print("Отложено:", suspect.sum(), "из них со счётом 0:0:", (suspect & matches.total_kills.eq(0)).sum())
    data = matches.loc[~suspect].copy()
    print("Основная выборка:", len(data), data.date.min(), data.date.max())
    print(data.winner.value_counts(), data.gold_lead.value_counts(), data.kill_lead.value_counts())
    heroes = data.filter(regex=r"^(rad|dire)_h[1-5]$").to_numpy().ravel()
    counts = pd.Series(heroes).value_counts().rename_axis("hero_id")
    save_table("heroes", counts.to_frame("picks"))
    print("Героев:", len(counts), "выборов:", counts.sum(), "прочие:", counts.iloc[5:].sum())
    print(counts.head(5))
    return matches, data, lower


def audit_scores(full, data):
    """Сравнить счёт с последним доступным срезом только для проверки качества."""
    last = pd.read_csv(ROOT / "data" / "last_scores.zip", index_col="match_id")
    if not last.index.is_unique or not last.index.sort_values().equals(full.index.sort_values()):
        raise ValueError("Матчи в таблицах среза и проверки счёта различаются")
    last = last.reindex(full.index)
    if (last.minute.lt(10).any() or last.rad_kills.lt(full.rad_kills).any()
            or last.dire_kills.lt(full.dire_kills).any() or last.isna().any().any()):
        raise ValueError("Несогласованность между ранним и последним срезами")

    low = ~full.index.isin(data.index)
    same = last.rad_kills.eq(full.rad_kills) & last.dire_kills.eq(full.dire_kills)
    at_45 = last.minute.eq(45)
    unchanged = at_45 & same
    print("Сравнение с 45:00. Строки: низкое золото. Столбцы: счёт не изменился.")
    print(pd.crosstab(low[at_45], same[at_45]))
    zero = full.total_kills.eq(0)
    print("При 0:0 на 10:00 в основной выборке счёт изменился к последнему срезу:",
          (zero & ~low & ~same).sum(), "из", (zero & ~low).sum())
    print("При 0:0 и низком золоте счёт не изменился к 45:00:", (zero & low & unchanged).sum())
    flagged = full.loc[unchanged, ["patch_label", "total_gold", "rad_kills", "dire_kills"]].copy()
    flagged["low_gold"] = low[unchanged]
    save_table("unchanged_score", flagged)
    # Дополнительный пересчёт, независимо от основной выборки и её признаков.
    return data.loc[~data.index.isin(flagged.index)]


def describe_numeric(data):
    numeric = data[list(LABELS)]
    summary = numeric.describe().T
    summary["count"] = summary["count"].astype(int)
    iqr = summary["75%"] - summary["25%"]
    summary["lower"] = summary["25%"] - 1.5 * iqr
    summary["upper"] = summary["75%"] + 1.5 * iqr
    flags = numeric.lt(summary.lower) | numeric.gt(summary.upper)
    summary["outliers"] = flags.sum()
    summary["outlier_pct"] = flags.sum() / summary["count"] * 100
    save_table("numeric", summary)
    print(summary.round(3).to_string())
    print("За границами IQR хотя бы по одному полю:", flags.any(axis=1).sum())
    print("Самый большой разрыв по золоту:")
    print(data.loc[[data.nw_adv.abs().idxmax()], ["rad_total_nw", "dire_total_nw",
               "nw_adv", "rad_kills", "dire_kills", "duration_min", "winner"]].to_string())
    corr = data[[*LABELS, "radiant_win"]].corr(method="pearson")
    medians = numeric.groupby(data.winner).median()
    save_table("correlations", corr)
    save_table("medians", medians)
    print(corr.round(3).to_string(), medians.round(3).to_string(), sep="\n")
    return corr


def compare_groups(data):
    counts = pd.crosstab(data.gold_lead, data.kill_lead).loc[ORDER, ORDER]
    rates = data.groupby(["gold_lead", "kill_lead"]).radiant_win.mean().unstack() * 100
    print("Строки: лидер по золоту. Столбцы: лидер по убийствам.")
    print(counts, rates.loc[ORDER, ORDER].round(2), sep="\n")
    save_table("leader_counts", counts)
    save_table("leader_rates", rates.loc[ORDER, ORDER])

    # Исключаем ничьи из сравнения двух разных лидеров, сохраняя их в общем EDA.
    split = data[(data.nw_adv * data.kill_diff) < 0].copy()
    split["gold_won"] = split.winner.eq(split.gold_lead)
    by_patch = data.groupby("patch_label").radiant_win.agg(matches="size", radiant_wins="sum")
    by_patch["radiant_pct"] = 100 * by_patch.radiant_wins / by_patch.matches
    groups = split.groupby("patch_label").gold_won
    by_patch["different_leaders"] = groups.size()
    by_patch["wins_gold"] = groups.sum()
    by_patch["wins_kills"] = groups.size() - groups.sum()
    by_patch["gold_pct"] = 100 * groups.mean()
    print(by_patch.round(3).to_string())
    print("Лидеры разные:", len(split), "побед лидера по золоту:", split.gold_won.sum(),
          "доля:", round(split.gold_won.mean() * 100, 3))
    save_table("patches", by_patch)
    return by_patch


def hypotheses(full, data, checked):
    rows = []
    # Четвёртая гипотеза проверяет перевес по золоту при равном счёте.
    for sample, part in [("main", data), ("full", full), ("checked", checked),
                         ("7.40", data[data.patch_label == "7.40"])]:
        g, k = part.nw_adv, part.kill_diff
        groups = {
            "H1": (g >= 2000, g <= -2000),
            "H2": (k >= 3, k <= -3),
            "H3": ((g > 0) & (k < 0), (g < 0) & (k > 0)),
            "H4": ((k == 0) & (g >= 1000), (k == 0) & (g <= -1000)),
        }
        for name, (left, right) in groups.items():
            a = part.loc[left, "radiant_win"]
            b = part.loc[right, "radiant_win"]
            rows.append([sample, name, len(a), a.sum(), 100 * a.mean(),
                         len(b), b.sum(), 100 * b.mean(), 100 * (a.mean() - b.mean())])
    results = pd.DataFrame(rows, columns=["sample", "hypothesis", "n_a", "wins_a", "pct_a",
                                         "n_b", "wins_b", "pct_b", "diff_pp"])
    save_table("hypotheses", results.set_index(["sample", "hypothesis"]))
    print(results.round(3).to_string(index=False))


def save_plot(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_quality(missing, full, lower):
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained",
                                   gridspec_kw={"width_ratios": [1, 1.65]})
    # Считаем пропуски даже при полностью заполненном срезе.
    groups = ["Матч и дата", "Герои", "Убийства", "Золото", "Предметы"]
    fields = missing.index
    columns = [fields[:4].append(fields[48:]), fields[4:14], fields[14:18],
               fields[18:34], fields[34:48]]
    # Длина столбца показывает размер группы, подпись справа — число пустых ячеек.
    sizes = [len(cols) for cols in columns]
    empty = [int(missing.loc[cols].sum()) for cols in columns]
    bars = ax.barh(groups, sizes, color=BLUE, height=0.65)
    ax.bar_label(bars, labels=[f"{n} пустых" for n in empty], padding=4, fontsize=9)
    ax.set(xlim=(0, 25), xlabel="Число столбцов в группе")
    ax.set_title("Полнота данных")
    ax.invert_yaxis()
    hist.hist(full.total_gold, bins=55, color=BLUE, edgecolor="white", linewidth=0.4)
    hist.axvline(lower, color=RED, linestyle="--", label=f"Порог {lower:,.0f}".replace(",", " "))
    hist.set_yscale("log")
    hist.set_title("Суммарное золото двух команд")
    hist.set(xlabel="Золото к 10:00", ylabel="Матчи, логарифмическая шкала")
    hist.legend(frameon=False, loc="upper left")
    hist.grid(axis="y")
    save_plot(fig, "01-quality")


def plot_categories(matches):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained", sharey=True)
    sections = [("Победитель", matches.winner, ["Radiant", "Dire"]),
                ("Лидер по золоту", matches.gold_lead, ORDER),
                ("Лидер по убийствам", matches.kill_lead, ORDER)]
    for ax, (title, var, order) in zip(axes, sections):
        counts = var.value_counts().reindex(order)
        colors = [{"Radiant": GREEN, "Dire": RED, "Поровну": GREY}[key] for key in order]
        bars = ax.bar(counts.index, counts, color=colors, width=0.65)
        ax.bar_label(bars, padding=4, color=INK)
        ax.set_title(title)
        ax.set_ylim(0, 55000)
        ax.grid(axis="y")
    axes[0].set_ylabel("Число матчей")
    save_plot(fig, "02-categories")


def plot_distributions(matches):
    hist, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    boxes, panels = plt.subplots(2, 3, figsize=(11, 5.7), layout="constrained")
    for (col, title), ax, panel in zip(LABELS.items(), axes.flat, panels.flat):
        values = matches[col].dropna()
        bins = 44
        if col in ("kill_diff", "total_kills"):
            bins = np.arange(values.min() - 0.5, values.max() + 1.5)
        ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.axvline(values.median(), color=RED, linestyle="--", linewidth=1.6)
        ax.set_title(title)
        ax.grid(axis="y")
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Число матчей")

        # Общая диаграмма соответствует таблице IQR, остальные две — своим группам.
        groups = [values] + [values[matches.loc[values.index, "radiant_win"] == i] for i in (1, 0)]
        bp = panel.boxplot(groups, patch_artist=True, widths=0.52, whis=1.5,
                           flierprops={"markersize": 2.5, "markeredgecolor": GREY, "alpha": 0.4},
                           medianprops={"color": INK, "linewidth": 2})
        for box, color in zip(bp["boxes"], [BLUE, GREEN, RED]):
            box.set_facecolor(color)
            box.set_alpha(0.65)
        panel.set_xticks([1, 2, 3], ["Все", RADIANT, DIRE])
        panel.set_title(title)
        panel.grid(axis="y")
    hist.suptitle("Распределения показателей матчей", fontsize=15, weight="bold")
    boxes.suptitle("Все матчи и группы по победителю", fontsize=15, weight="bold")
    save_plot(hist, "03-distributions")
    save_plot(boxes, "04-boxplots")


def plot_correlations(corr):
    labels = ["Δ золота", "Δ убийств", "Δ лидеров", "Δ долей", "Всего убийств",
              "Длительность", "Победа Radiant"]
    fig, ax = plt.subplots(figsize=(8, 6.4), layout="constrained")
    mesh = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu")
    for (i, j), value in np.ndenumerate(corr.to_numpy()):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                color="white" if abs(value) > 0.56 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=33, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Корреляции Пирсона")
    fig.colorbar(mesh, ax=ax, shrink=0.85, label="Коэффициент корреляции")
    save_plot(fig, "05-correlations")


def plot_scatter(matches):
    sample = matches.sample(n=4000, random_state=42)
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    # Случайный порядок точек, чтобы одна команда не закрывала другую.
    ax.scatter(sample.nw_adv, sample.kill_diff, s=12, alpha=0.45, linewidths=0,
               c=sample.radiant_win.map({0: RED, 1: GREEN}))
    for name, color in [(DIRE, RED), (RADIANT, GREEN)]:
        ax.scatter([], [], label=name, color=color, s=12)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.legend(title="Победитель", frameon=False, loc="upper left", markerscale=2.5)
    ax.set_title("Золото и убийства к 10:00 в 4 000 матчах")
    ax.set(xlabel="Разница в золоте (Radiant − Dire)", ylabel="Разница в убийствах (Radiant − Dire)")
    ax.grid()
    save_plot(fig, "06-scatter")


def plot_patches(patches):
    fig, (ax, panel) = plt.subplots(2, 1, figsize=(10, 5.3), sharex=True, layout="constrained",
                                    gridspec_kw={"height_ratios": [1, 1.5]})
    bars = ax.bar(patches.index, patches.matches, color=BLUE, width=0.68)
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Все матчи", ylim=(0, patches.matches.max() * 1.3))
    ax.set_title("Состав выборки по версиям игры")
    bars = panel.bar(patches.index, patches.gold_pct, color=GREEN, width=0.68)
    panel.bar_label(bars, fmt="%.1f%%", padding=4)
    panel.axhline(50, color=INK, linestyle="--", linewidth=1.2)
    panel.set_title("Как часто выигрывал лидер по золоту, уступая по убийствам")
    panel.set(xlabel="Версия игры", ylabel="Доля побед", ylim=(0, 70))
    panel.yaxis.set_major_formatter(PercentFormatter(100))
    panel.grid(axis="y")
    save_plot(fig, "07-patches")


def main():
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "data" / "pro_10min.zip", dtype={"patch_label": "string"})
    missing = inspect_source(raw)
    full, data, lower = prepare(raw)
    corr = describe_numeric(data)
    patches = compare_groups(data)
    checked = audit_scores(full, data)
    hypotheses(full, data, checked)

    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.edgecolor": "#B3C1CF", "grid.color": "#E2E9F0", "axes.titleweight": "bold",
        "axes.titlepad": 12, "axes.labelpad": 7, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
    })
    plot_quality(missing, full, lower)
    plot_categories(data)
    plot_distributions(data)
    plot_correlations(corr)
    plot_scatter(data)
    plot_patches(patches)


if __name__ == "__main__":
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
