"""Чёрно-белые рисунки для статьи: оттенки серого, 300 dpi, ширина 16 см.

Только готовые артефакты: модели не обучаются и не пересчитываются. Предсказания теста
берутся исключительно из reports/tables/test_predictions.parquet, статистика, чувствительность
прибыли и SHAP — из сохранённых таблиц этапов 6–8. Каждый рисунок сохраняется в .tiff (LZW)
и .png; цвета не используются — линии различаются стилем, столбцы штриховкой.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # фигуры сохраняются в файлы, интерактивный backend не нужен

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from src.config import BusinessConfig, Config, load_business_config, load_config  # noqa: E402
from src.evaluate import THRESHOLD_GRID, profit_curve  # noqa: E402
from src.pipelines import MODEL_LABELS  # noqa: E402
from src.utils import configure_utf8_output, ensure_dir  # noqa: E402

FIGURES_SUBDIR = "figures_bw"
TEST_PREDICTIONS_FILE = "test_predictions.parquet"
BOOTSTRAP_CI_FILE = "stats_bootstrap_ci.csv"
CV_SCORES_FILE = "stats_cv_scores.csv"
SENSITIVITY_FILE = "business_sensitivity.csv"
SHAP_IMPORTANCE_FILE = "shap_importance.csv"
DPI = 300
FIG_WIDTH_CM = 16.0
WIDTH_IN = 6.3  # 16 см при 300 dpi
WHITE = "white"
TEXT_COLOR = "#000000"
ZERO_LINE_COLOR = "#8c8c8c"
SERIF_FONTS: tuple[str, ...] = ("Times New Roman", "Liberation Serif", "DejaVu Serif")

# Линейные графики: 4 модели, иначе кривые неразличимы. Различие только стилем и оттенком серого.
LINE_MODELS: tuple[str, ...] = ("xgb_A_tuned", "lgbm_A_tuned", "catboost_A_tuned", "logreg_tuned")
LINE_STYLES: tuple[str, ...] = ("-", "--", ":", "-.")
LINE_GRAYS: tuple[str, ...] = ("#000000", "#404040", "#737373", "#a6a6a6")
LINE_MARKERS: tuple[str, ...] = ("o", "s", "^", "v")

# Семь tuned-моделей в порядке ключей stats_cv_scores.csv: шесть бустингов и logreg.
CV_MODEL_KEYS: tuple[str, ...] = (
    "xgb_A_wide",
    "xgb_B_wide",
    "lgbm_A_wide",
    "lgbm_B_wide",
    "catboost_A_wide",
    "catboost_B_wide",
    "logreg_A",
)
CV_MODELS_COUNT = 7
BOOSTER_FILL = "#b3b3b3"
LOGREG_FILL = "#ececec"

REFERENCE_KEY = "reference_contact_all"
REFERENCE_STYLE: tuple[float, tuple[float, ...]] = (0, (5, 2, 1, 2, 1, 2))
REFERENCE_GRAY = "#8c8c8c"

# Штриховка и заливка столбцов: цвет не используется, модели различаются рисунком штриха.
HATCHES: tuple[str, ...] = ("", "///", "\\\\\\", "xxx")
BAR_FILLS: tuple[str, ...] = ("#ffffff", "#cccccc", "#999999", "#666666")
TOP_FEATURES = 8

FIGURE_STEMS: dict[str, str] = {
    "pr_curves": "fig1_pr_curves",
    "roc_auc_ci": "fig2_roc_auc_ci",
    "profit_vs_threshold": "fig3_profit_vs_threshold",
    "cv_roc_auc_boxplot": "fig4_cv_roc_auc_boxplot",
    "profit_sensitivity": "fig5_profit_sensitivity",
    "shap_importance": "fig6_shap_importance",
}


def model_label(key: str) -> str:
    """Подпись модели для легенд и осей: ``xgb_A_tuned`` -> «XGBoost A»."""
    parts = key.split("_")
    name = MODEL_LABELS.get(parts[0], parts[0])
    if len(parts) >= 2 and parts[1] in {"A", "B"}:
        return f"{name} {parts[1]}"
    return name


def figures_bw_dir(cfg: Config) -> Path:
    """Каталог чёрно-белых рисунков рядом с reports/figures."""
    return cfg.figures_dir.parent / FIGURES_SUBDIR


def apply_style() -> None:
    """Стиль статьи: серифный шрифт, кегли 8–9, белый фон, чёрный текст."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": list(SERIF_FONTS),
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.edgecolor": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.edgecolor": WHITE,
            "axes.unicode_minus": False,
            "hatch.linewidth": 0.5,
            "lines.linewidth": 1.0,
        }
    )


def clean_axes(ax: plt.Axes) -> None:
    """Без верхней и правой рамки, рамки чёрные."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_COLOR)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    """Сохраняет рисунок в .png и .tiff (LZW): 300 dpi, ширина 16 см, белый фон."""
    ensure_dir(out_dir)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.tiff"]
    fig.savefig(paths[0], dpi=DPI, facecolor=WHITE, edgecolor=WHITE)
    fig.savefig(paths[1], dpi=DPI, facecolor=WHITE, edgecolor=WHITE, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return paths


def read_table(path: Path) -> pd.DataFrame:
    """Читает готовую таблицу этапов 6–8 и объясняет, какую команду запустить при её отсутствии."""
    if not path.exists():
        raise FileNotFoundError(f"Нет файла {path}: сначала выполните соответствующий этап (make benchmark/stats/explain).")
    return pd.read_csv(path)


def read_predictions(path: Path) -> pd.DataFrame:
    """Предсказания теста этапа 6: колонки y_true и p_<key>, тест заново не читается."""
    if not path.exists():
        raise FileNotFoundError(f"Нет файла предсказаний на тесте: {path}. Сначала выполните `make benchmark`.")
    frame = pd.read_parquet(path)
    if "y_true" not in frame.columns:
        raise KeyError(f"в {path} нет колонки y_true; доступные колонки: {list(frame.columns)}")
    return frame


def probability_column(predictions: pd.DataFrame, key: str) -> str:
    """Колонка вероятностей модели: ``p_<key>`` (ключ из test_benchmark.csv)."""
    column = f"p_{key}"
    if column not in predictions.columns:
        raise KeyError(f"в test_predictions.parquet нет колонки {column!r}; доступные: {list(predictions.columns)}")
    return column


def probabilities(predictions: pd.DataFrame, key: str) -> np.ndarray:
    return predictions[probability_column(predictions, key)].to_numpy(dtype=float)


def plot_pr_curves(predictions: pd.DataFrame, out_dir: Path, source: Path) -> list[Path]:
    """Рис. 1: PR-кривые на тесте для 4 моделей, пунктирная горизонталь — доля оттока."""
    y_true = predictions["y_true"].to_numpy(dtype=float)
    base_rate = float(y_true.mean())
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.2))
    ax.axhline(base_rate, color=ZERO_LINE_COLOR, linestyle=":", linewidth=1.0, label=f"доля оттока = {base_rate:.3f}")
    print(f"fig1_pr_curves: PR-кривые на тесте, источник {source}")
    print(f"  строк = {len(y_true)}, доля оттока = {base_rate:.4f}, моделей = {len(LINE_MODELS)}")
    for key, style, gray in zip(LINE_MODELS, LINE_STYLES, LINE_GRAYS):
        proba = probabilities(predictions, key)
        precision, recall, _ = precision_recall_curve(y_true, proba)
        pr_auc = float(average_precision_score(y_true, proba))
        ax.plot(recall, precision, linestyle=style, color=gray, label=f"{model_label(key)}: PR-AUC = {pr_auc:.4f}")
        print(f"  {key:<18} PR-AUC = {pr_auc:.4f}")
    ax.set_xlabel("Полнота (recall)")
    ax.set_ylabel("Точность (precision)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower left")
    clean_axes(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, FIGURE_STEMS["pr_curves"])


def plot_roc_auc_ci(ci_table: pd.DataFrame, out_dir: Path, source: Path) -> list[Path]:
    """Рис. 2: forest plot ROC-AUC на тесте с 95 % bootstrap-ДИ, семь tuned-моделей."""
    rows = ci_table.loc[ci_table["metric"] == "roc_auc"].sort_values("value").reset_index(drop=True)
    if len(rows) != CV_MODELS_COUNT:
        raise ValueError(f"ожидается {CV_MODELS_COUNT} моделей с metric == 'roc_auc', в {source} их {len(rows)}")
    positions = np.arange(len(rows))
    errors = np.vstack([rows["value"] - rows["ci_low"], rows["ci_high"] - rows["value"]])
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.8))
    ax.errorbar(
        rows["value"],
        positions,
        xerr=errors,
        fmt="o",
        color=TEXT_COLOR,
        ecolor="#4d4d4d",
        elinewidth=0.9,
        capsize=2.5,
        markersize=3.5,
        linestyle="none",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(rows["label"])
    left = float(rows["ci_low"].min())
    right = float(rows["ci_high"].max())
    pad = 0.25 * (right - left)
    ax.set_xlim(left - pad, right + pad)
    for position, row in rows.iterrows():
        ax.annotate(
            f"{row['value']:.4f}",
            (float(row["ci_high"]), position),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    ax.set_xlabel("ROC-AUC на тесте (95 % bootstrap-ДИ)")
    print(f"fig2_roc_auc_ci: forest plot ROC-AUC, источник {source} (metric == roc_auc)")
    print(
        f"  моделей = {len(rows)}, ROC-AUC от {rows['value'].min():.4f} до {rows['value'].max():.4f}, "
        f"ДИ [{left:.4f}; {right:.4f}], средняя ширина ДИ = {float(errors.sum(axis=0).mean()):.4f}"
    )
    clean_axes(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, FIGURE_STEMS["roc_auc_ci"])


def plot_profit_vs_threshold(
    predictions: pd.DataFrame,
    business: BusinessConfig,
    out_dir: Path,
    source: Path,
) -> list[Path]:
    """Рис. 3: прибыль на клиента на тесте от порога контакта (сетка 0.01–0.99), одна панель."""
    y_true = predictions["y_true"].to_numpy(dtype=float)
    grid = np.asarray(THRESHOLD_GRID, dtype=float)
    clv = business.customer_lifetime_value
    cost = business.retention_offer_cost
    rate = business.retention_success_rate
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.0))
    ax.axhline(0.0, color=ZERO_LINE_COLOR, linestyle=":", linewidth=0.8)
    print(f"fig3_profit_vs_threshold: прибыль на клиента на тесте от порога, источник {source}")
    print(
        f"  бизнес-допущения из конфига: CLV = {clv}, offer_cost = {cost}, "
        f"success_rate = {rate}; строк = {len(y_true)}, порогов = {grid.size}"
    )
    for key, style, gray in zip(LINE_MODELS, LINE_STYLES, LINE_GRAYS):
        curve = profit_curve(y_true, probabilities(predictions, key), clv, cost, rate) / len(y_true)
        ax.plot(grid, curve, linestyle=style, color=gray, label=model_label(key))
        best = int(np.argmax(curve))
        print(f"  {key:<18} макс. прибыль = {curve[best]:.2f} у.е. на клиента при пороге {grid[best]:.2f}")
    ax.set_xlabel("Порог контакта")
    ax.set_ylabel("Прибыль на клиента, у.е.")
    ax.set_xlim(grid[0], grid[-1])
    ax.legend(loc="lower left")
    clean_axes(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, FIGURE_STEMS["profit_vs_threshold"])


def plot_cv_roc_auc_boxplot(cv_scores: pd.DataFrame, out_dir: Path, source: Path) -> list[Path]:
    """Рис. 4: boxplot ROC-AUC по 25 разбиениям CV для 7 моделей, ромб — среднее."""
    data: list[np.ndarray] = []
    labels: list[str] = []
    for key in CV_MODEL_KEYS:
        values = cv_scores.loc[cv_scores["model"] == key, "roc_auc"].to_numpy(dtype=float)
        if values.size == 0:
            raise KeyError(f"в {source} нет CV-оценок модели {key!r}")
        data.append(values)
        labels.append(model_label(key))
    n_splits = int(cv_scores["repeat"].nunique() * cv_scores["fold"].nunique())
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.2))
    positions = np.arange(1, len(data) + 1)
    box = ax.boxplot(
        data,
        positions=positions,
        orientation="horizontal",
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        medianprops={"color": TEXT_COLOR, "linewidth": 1.0},
        whiskerprops={"color": TEXT_COLOR, "linewidth": 0.8},
        capprops={"color": TEXT_COLOR, "linewidth": 0.8},
        flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": BOOSTER_FILL, "markeredgecolor": BOOSTER_FILL},
        meanprops={"marker": "D", "markersize": 3.5, "markerfacecolor": TEXT_COLOR, "markeredgecolor": TEXT_COLOR},
    )
    for key, patch in zip(CV_MODEL_KEYS, box["boxes"]):
        patch.set_facecolor(LOGREG_FILL if key.startswith("logreg") else BOOSTER_FILL)
        patch.set_edgecolor(TEXT_COLOR)
        patch.set_linewidth(0.8)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("ROC-AUC на разбиениях CV")
    print(f"fig4_cv_roc_auc_boxplot: boxplot ROC-AUC по {n_splits} разбиениям CV, источник {source}")
    print(f"  моделей = {len(data)}, разбиений на модель = {data[0].size}")
    for label, values in zip(labels, data):
        print(f"  {label:<20} среднее = {values.mean():.4f}, стандартное отклонение = {values.std(ddof=1):.4f}")
    clean_axes(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, FIGURE_STEMS["cv_roc_auc_boxplot"])


def plot_profit_sensitivity(sensitivity: pd.DataFrame, out_dir: Path, source: Path) -> list[Path]:
    """Рис. 5: прибыль на клиента на тесте от retention_success_rate, 4 модели и «контактировать всех»."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.0))
    ax.axhline(0.0, color=ZERO_LINE_COLOR, linestyle=":", linewidth=0.8)
    rates = [float(rate) for rate in sorted(sensitivity["success_rate"].unique())]
    print(f"fig5_profit_sensitivity: прибыль на клиента от retention_success_rate, источник {source}")
    print(f"  сетка success_rate = {rates}, моделей = {len(LINE_MODELS)} + строка «контактировать всех»")
    for key, style, gray, marker in zip(LINE_MODELS, LINE_STYLES, LINE_GRAYS, LINE_MARKERS):
        rows = sensitivity.loc[sensitivity["key"] == key].sort_values("success_rate")
        if rows.empty:
            raise KeyError(f"в {source} нет строк для модели {key!r}")
        profit = rows["test_profit_per_customer"]
        ax.plot(
            rows["success_rate"],
            profit,
            linestyle=style,
            color=gray,
            marker=marker,
            markersize=3,
            label=model_label(key),
        )
        print(f"  {key:<18} прибыль = {profit.iloc[0]:.2f} у.е. при rate = {rates[0]:.1f} и "
              f"{profit.iloc[-1]:.2f} у.е. при rate = {rates[-1]:.1f}")
    reference = sensitivity.loc[sensitivity["key"] == REFERENCE_KEY].sort_values("success_rate")
    if reference.empty:
        raise KeyError(f"в {source} нет строк для {REFERENCE_KEY!r}")
    ref_profit = reference["test_profit_per_customer"]
    ax.plot(
        reference["success_rate"],
        ref_profit,
        linestyle=REFERENCE_STYLE,
        color=REFERENCE_GRAY,
        linewidth=1.5,
        label="контактировать всех",
    )
    print(f"  {REFERENCE_KEY:<18} прибыль = {ref_profit.iloc[0]:.2f} у.е. при rate = {rates[0]:.1f} и "
          f"{ref_profit.iloc[-1]:.2f} у.е. при rate = {rates[-1]:.1f}")
    ax.set_xlabel("Доля успешных удержаний (retention_success_rate)")
    ax.set_ylabel("Прибыль на клиента, у.е.")
    ax.set_xticks(rates)
    ax.legend(loc="lower right")
    clean_axes(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, FIGURE_STEMS["profit_sensitivity"])


def shap_share_pivot(importance: pd.DataFrame) -> pd.DataFrame:
    """Доля mean|SHAP| в процентах от суммы по модели: строки — признаки, столбцы — 4 модели."""
    rows = importance.loc[importance["model"].isin(LINE_MODELS)].copy()
    missing = [key for key in LINE_MODELS if key not in set(rows["model"])]
    if missing:
        raise KeyError(f"в shap_importance.csv нет моделей: {missing}")
    totals = rows.groupby("model")["mean_abs_shap"].transform("sum")
    if bool((totals <= 0).any()):
        raise ValueError("сумма mean_abs_shap по модели не положительна: доля в процентах не определена")
    rows["share_pct"] = rows["mean_abs_shap"] / totals * 100.0
    return rows.pivot(index="feature", columns="model", values="share_pct")[list(LINE_MODELS)]


def plot_shap_importance(importance: pd.DataFrame, out_dir: Path, source: Path) -> list[Path]:
    """Рис. 6: сгруппированные столбцы доли mean|SHAP|, 4 модели, топ-8 признаков, штриховка."""
    pivot = shap_share_pivot(importance)
    top = pivot.mean(axis=1).sort_values(ascending=False).head(TOP_FEATURES).index.tolist()
    pivot = pivot.loc[top]
    positions = np.arange(len(top))
    width = 0.8 / len(LINE_MODELS)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.0))
    for order, (key, hatch, fill) in enumerate(zip(LINE_MODELS, HATCHES, BAR_FILLS)):
        values = pivot[key].to_numpy(dtype=float)
        offsets = positions - 0.4 + width * (order + 0.5)
        ax.bar(
            offsets,
            values,
            width=width,
            label=model_label(key),
            hatch=hatch,
            facecolor=fill,
            edgecolor=TEXT_COLOR,
            linewidth=0.5,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(top, rotation=30, ha="right")
    ax.set_xlabel("Признак")
    ax.set_ylabel("Доля |SHAP|, % от суммы по модели")
    ax.legend(loc="upper right")
    print(f"fig6_shap_importance: доли mean|SHAP| по моделям, источник {source}")
    print(f"  моделей = {len(LINE_MODELS)}, топ-{TOP_FEATURES} признаков по среднему значению доли: {top}")
    for key in LINE_MODELS:
        print(f"  {key:<18} доля топ-{TOP_FEATURES} признаков = {pivot[key].sum():.1f} %")
    clean_axes(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, FIGURE_STEMS["shap_importance"])


def run_figures_bw(
    cfg: Config | None = None,
    business: BusinessConfig | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    """Строит все шесть чёрно-белых рисунков из готовых артефактов; модели не обучаются."""
    configure_utf8_output()
    apply_style()
    cfg = cfg or load_config()
    business = business or load_business_config()
    predictions_path = cfg.tables_dir / TEST_PREDICTIONS_FILE
    ci_path = cfg.tables_dir / BOOTSTRAP_CI_FILE
    cv_path = cfg.tables_dir / CV_SCORES_FILE
    sensitivity_path = cfg.tables_dir / SENSITIVITY_FILE
    shap_path = cfg.tables_dir / SHAP_IMPORTANCE_FILE
    target_dir = ensure_dir(out_dir or figures_bw_dir(cfg))
    print("Этап: чёрно-белые рисунки для статьи (только готовые артефакты, модели не обучаются)")
    print(f"Источники: {cfg.tables_dir} — {TEST_PREDICTIONS_FILE}, {BOOTSTRAP_CI_FILE}, "
          f"{CV_SCORES_FILE}, {SENSITIVITY_FILE}, {SHAP_IMPORTANCE_FILE}")
    print(f"Выход: {target_dir}; 300 dpi, ширина {FIG_WIDTH_CM:.0f} см, форматы .tiff (LZW) и .png")

    predictions = read_predictions(predictions_path)
    ci_table = read_table(ci_path)
    cv_scores = read_table(cv_path)
    sensitivity = read_table(sensitivity_path)
    importance = read_table(shap_path)

    paths: list[Path] = []
    paths += plot_pr_curves(predictions, target_dir, predictions_path)
    paths += plot_roc_auc_ci(ci_table, target_dir, ci_path)
    paths += plot_profit_vs_threshold(predictions, business, target_dir, predictions_path)
    paths += plot_cv_roc_auc_boxplot(cv_scores, target_dir, cv_path)
    paths += plot_profit_sensitivity(sensitivity, target_dir, sensitivity_path)
    paths += plot_shap_importance(importance, target_dir, shap_path)

    print(f"Создано файлов: {len(paths)}")
    for path in paths:
        print(f"  {path}")
    return paths


def main() -> None:
    run_figures_bw()


if __name__ == "__main__":
    main()
