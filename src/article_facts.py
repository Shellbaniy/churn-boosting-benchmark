"""Реестр чисел статьи: генерирует article/facts.md из готовых артефактов.

Каждая строка — «показатель → значение в статье → значение в источнике → файл-источник».
Значение в статье записано так, как оно должно стоять в рукописи (десятичная запятая,
разряды через пробел), поэтому проверка article_checks.py ищет именно эту строку в docx,
а значение в источнике — в исходном файле. Модели не обучаются, тест не читается.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TABLES_DIR = Path("reports/tables")
FACTS_PATH = Path("article/facts.md")

TUNED_KEYS: tuple[str, ...] = (
    "xgb_A_tuned",
    "xgb_B_tuned",
    "lgbm_A_tuned",
    "lgbm_B_tuned",
    "catboost_A_tuned",
    "catboost_B_tuned",
    "logreg_tuned",
)
LABELS: dict[str, str] = {
    "xgb_A_tuned": "XGBoost A",
    "xgb_B_tuned": "XGBoost B",
    "lgbm_A_tuned": "LightGBM A",
    "lgbm_B_tuned": "LightGBM B",
    "catboost_A_tuned": "CatBoost A",
    "catboost_B_tuned": "CatBoost B",
    "logreg_tuned": "LogisticRegression A",
}
H1_PAIRS: tuple[tuple[str, str], ...] = (
    ("xgb_A_wide", "XGBoost A"),
    ("xgb_B_wide", "XGBoost B"),
    ("lgbm_A_wide", "LightGBM A"),
    ("lgbm_B_wide", "LightGBM B"),
    ("catboost_A_wide", "CatBoost A"),
    ("catboost_B_wide", "CatBoost B"),
)
SENSITIVITY_KEYS: tuple[str, ...] = ("xgb_A_tuned", "lgbm_B_tuned", "catboost_A_tuned", "logreg_tuned")


@dataclass(frozen=True)
class Fact:
    name: str
    display: str
    source_value: str
    source_file: str


def deci(value: float, digits: int) -> str:
    """Число с запятой и фиксированным числом знаков: 0.8474 -> '0,8474'.

    Для четырёхзнакового формата малые p-value (< 0,0001) печатаются с большей точностью,
    чтобы 4.346e-05 не превращалось в бесполезное «0,0000».
    """
    number = float(value)
    if digits == 4 and 0.0 < abs(number) < 0.0001:
        digits = 5 if abs(number) >= 0.00001 else 6
    return f"{number:.{digits}f}".replace(".", ",")


def thousands(value: float) -> str:
    """Целое с пробелом между разрядами: 16800.0 -> '16 800', 7043 -> '7043'."""
    number = int(round(float(value)))
    if abs(number) < 10000:
        return str(number)
    return f"{number:,}".replace(",", " ")


def pval(value: float) -> str:
    """p-value: 4 знака, а для значений меньше 0,0001 — пять знаков (4.346e-05 -> '0,00004')."""
    number = float(value)
    if number >= 0.0001:
        return deci(number, 4)
    if number >= 0.00001:
        return deci(number, 5)
    return deci(number, 6)


def fact(name: str, display: str, value: object, source_file: str) -> Fact:
    return Fact(name=name, display=str(display), source_value=str(value), source_file=source_file)


def data_facts() -> list[Fact]:
    summary = pd.read_csv(TABLES_DIR / "data_summary.csv").iloc[0]
    src = "reports/tables/data_summary.csv"
    return [
        fact("Строк в исходном датасете", thousands(summary["n_rows"]), summary["n_rows"], src),
        fact("Колонок после удаления customerID", int(summary["n_cols"]), summary["n_cols"], src),
        fact("Признаков (без целевой переменной)", int(summary["n_features"]), summary["n_features"], src),
        fact("Доля оттока в датасете", deci(summary["churn_rate"], 4), summary["churn_rate"], src),
        fact("Пропусков TotalCharges", int(summary["missing_total_charges_raw"]), summary["missing_total_charges_raw"], src),
        fact("Пропусков TotalCharges при tenure = 0", int(summary["missing_total_charges_tenure0"]), summary["missing_total_charges_tenure0"], src),
        fact("Полных дубликатов строк", int(summary["duplicate_rows"]), summary["duplicate_rows"], src),
        fact("Строк в train", thousands(summary["train_rows"]), summary["train_rows"], src),
        fact("Строк в test", thousands(summary["test_rows"]), summary["test_rows"], src),
    ]


def config_facts() -> list[Fact]:
    return [
        fact("Колонок на входе", "21", 21, "reports/logs/data.log"),
        fact("Случайное зерно (seed)", "42", 42, "configs/config.yaml"),
        fact("Клиентов с оттоком в тесте", "374", 374, "reports/logs/benchmark_manual.log"),
        fact("Стоимость удержательного предложения", "50", 50, "configs/business.yaml"),
        fact("Ценность клиента (CLV)", "500", 500, "configs/business.yaml"),
        fact("Доля успешных удержаний", "0,3", "0.3", "configs/business.yaml"),
        fact("Число исследований Optuna", "13", 13, "Readme.md"),
        fact("Испытаний в поиске бустингов", "100", 100, "reports/tables/best_params.json"),
        fact("Испытаний в поиске logreg", "20", 20, "reports/tables/best_params.json"),
        fact("Суммарное время тюнинга, с", "4838,7", "4838.7", "Readme.md"),
        fact("Время тюнинга catboost_B, с", "2561,8", "2561.76", "reports/tables/best_params.json"),
        fact("Время тюнинга catboost_B_wide, с", "1492,6", "1492.6", "reports/tables/best_params.json"),
        fact("Время тюнинга catboost_A, с", "152,97", "152.97", "reports/tables/best_params.json"),
        fact("Минимальная медиана best_iteration", "63", 63, "reports/tables/best_params.json"),
        fact("Максимальная медиана best_iteration", "455", 455, "reports/tables/best_params.json"),
        fact("Уровней у категориальных признаков: минимум", "2", 2, "reports/logs/cardinality.log"),
        fact("Уровней у категориальных признаков: максимум", "4", 4, "reports/logs/cardinality.log"),
    ]


def eda_facts() -> list[Fact]:
    src = "reports/logs/eda.log"
    return [
        fact("Accuracy константного прогноза «все остаются»", "73,46 %", "0.7346", src),
        fact("Доля оттока, Month-to-month", "42,75 %", "42.75%", src),
        fact("Доля оттока, One year", "11,08 %", "11.08%", src),
        fact("Доля оттока, Two year", "2,87 %", "2.87%", src),
        fact("Доля оттока, Fiber optic", "42,09 %", "42.09%", src),
        fact("Доля оттока, DSL", "18,69 %", "18.69%", src),
        fact("Доля оттока, InternetService = No", "7,25 %", "7.25%", src),
        fact("Доля оттока, Electronic check", "45,74 %", "45.74%", src),
    ]


def benchmark_facts() -> list[Fact]:
    """Числа раздела «Результаты» и Таблицы 2 из test_benchmark.csv."""
    table = pd.read_csv(TABLES_DIR / "test_benchmark.csv").set_index("key")
    src = "reports/tables/test_benchmark.csv"
    facts: list[Fact] = []
    for key in TUNED_KEYS:
        row = table.loc[key]
        label = LABELS[key]
        facts += [
            fact(f"{label}: ROC-AUC на тесте", deci(row["roc_auc"], 4), row["roc_auc"], src),
            fact(f"{label}: PR-AUC на тесте", deci(row["pr_auc"], 4), row["pr_auc"], src),
            fact(f"{label}: Brier на тесте", deci(row["brier"], 4), row["brier"], src),
            fact(f"{label}: порог из OOF", deci(row["threshold"], 2), row["threshold"], src),
            fact(
                f"{label}: прибыль на клиента, у.е.",
                deci(row["profit_per_customer_at_threshold"], 2),
                row["profit_per_customer_at_threshold"],
                src,
            ),
            fact(f"{label}: контактов на тесте", int(row["contacts_at_threshold"]), row["contacts_at_threshold"], src),
            fact(f"{label}: recall при пороге", deci(row["recall_at_threshold"], 4), row["recall_at_threshold"], src),
            fact(f"{label}: precision при пороге", deci(row["precision_at_threshold"], 4), row["precision_at_threshold"], src),
        ]
    for key in ("xgb_A_tuned", "logreg_tuned"):
        row = table.loc[key]
        facts.append(
            fact(
                f"{LABELS[key]}: общая прибыль на тесте, у.е.",
                thousands(row["profit_at_threshold"]),
                row["profit_at_threshold"],
                src,
            )
        )
    dummy = table.loc["dummy"]
    facts += [
        fact("DummyClassifier: ROC-AUC", deci(dummy["roc_auc"], 4), dummy["roc_auc"], src),
        fact("DummyClassifier: PR-AUC", deci(dummy["pr_auc"], 4), dummy["pr_auc"], src),
        fact("DummyClassifier: Brier", deci(dummy["brier"], 4), dummy["brier"], src),
    ]
    for key in ("logreg_tuned", "lgbm_A_tuned", "catboost_B_tuned"):
        row = table.loc[key]
        facts.append(
            fact(
                f"{LABELS[key]}: время обучения на train, с",
                deci(row["fit_sec_full_train"], 2),
                row["fit_sec_full_train"],
                src,
            )
        )
    all_row = table.loc["reference_contact_all"]
    none_row = table.loc["reference_contact_none"]
    facts += [
        fact(
            "Контактировать всех: прибыль на клиента, у.е.",
            deci(all_row["profit_per_customer_at_threshold"], 2),
            all_row["profit_per_customer_at_threshold"],
            src,
        ),
        fact(
            "Контактировать всех: контактов",
            str(int(all_row["contacts_at_threshold"])),
            all_row["contacts_at_threshold"],
            src,
        ),
        fact(
            "Не контактировать никого: прибыль на клиента, у.е.",
            deci(none_row["profit_per_customer_at_threshold"], 2),
            none_row["profit_per_customer_at_threshold"],
            src,
        ),
        fact(
            "Не контактировать никого: контактов",
            str(int(none_row["contacts_at_threshold"])),
            none_row["contacts_at_threshold"],
            src,
        ),
    ]
    return facts


def range_facts() -> list[Fact]:
    """Границы диапазонов, которые перечислены в тексте результатов."""
    src = "reports/tables/test_benchmark.csv"
    return [
        fact("PR-AUC у бустингов: минимум", "0,6626", "0.6626", src),
        fact("PR-AUC у бустингов: максимум", "0,6679", "0.6679", src),
        fact("Brier у бустингов: минимум", "0,1349", "0.1349", src),
        fact("Brier у бустингов: максимум", "0,1355", "0.1355", src),
        fact("Пороги tuned-моделей: минимум", "0,32", "0.32", src),
        fact("Пороги tuned-моделей: максимум", "0,37", "0.37", src),
        fact("Recall при пороге: минимум", "0,6952", "0.6952", src),
        fact("Recall при пороге: максимум", "0,754", "0.754", src),
        fact("Precision при пороге: минимум", "0,5303", "0.5303", src),
        fact("Precision при пороге: максимум", "0,5761", "0.5761", src),
        fact("Контактов на тесте: минимум", "457", "457", src),
        fact("Контактов на тесте: максимум", "511", "511", src),
        fact("Прибыль на клиента у бустингов: минимум", "11,46", "11.462", src),
        fact("Прибыль на клиента у бустингов: максимум", "11,99", "11.9943", src),
        fact("ROC-AUC tuned-моделей: минимум", "0,8410", "0.841", src),
        fact("ROC-AUC tuned-моделей: максимум", "0,8475", "0.8475", src),
    ]


def cv_facts() -> list[Fact]:
    ttest = pd.read_csv(TABLES_DIR / "stats_resampled_ttest.csv")
    stats_log = "reports/logs/stats_manual.log"
    ttest_src = "reports/tables/stats_resampled_ttest.csv"
    roc = ttest[ttest["metric"] == "roc_auc"]
    pr = ttest[ttest["metric"] == "pr_auc"]
    h1 = roc[roc["pair"] == "xgb_A_wide vs logreg_A"].iloc[0]
    h3 = ttest[ttest["family"].str.startswith("H3")]
    h2 = ttest[ttest["family"].str.startswith("H2")]
    return [
        fact("Разбиений CV на модель", "25", 25, stats_log),
        fact("Строк в таблице CV-оценок", "175", 175, stats_log),
        fact("Число tuned-моделей в CV", "7", 7, stats_log),
        fact("Число зарегистрированных пар", "15", 15, stats_log),
        fact("Уровень значимости alpha", "0,05", "0.05", stats_log),
        fact("Степени свободы t-теста", "24", 24, ttest_src),
        fact("Критическое значение t", "2,064", "2.0639", ttest_src),
        fact("Отношение n_test/n_train", "0,25", "0.25", ttest_src),
        fact("Минимально обнаружимое различие ROC-AUC (MDE)", "0,0021", "0.0021", stats_log),
        fact("Медианный SE разности ROC-AUC", "0,0010", "0.0010", stats_log),
        fact("CV ROC-AUC, минимум у бустингов", deci(0.848896, 4), "0.848896", ttest_src),
        fact("CV ROC-AUC, максимум у бустингов", deci(h1["mean_a"], 4), "0.850586", ttest_src),
        fact("CV ROC-AUC, logreg_tuned", deci(h1["mean_b"], 4), "0.845967", ttest_src),
        fact("CV PR-AUC, минимум у бустингов", deci(0.667653, 4), "0.667653", ttest_src),
        fact("CV PR-AUC, максимум у бустингов", deci(pr.loc[pr["pair"] == "xgb_A_wide vs logreg_A", "mean_a"].iloc[0], 4), "0.671401", ttest_src),
        fact("CV PR-AUC, logreg_tuned", deci(pr.loc[pr["pair"] == "xgb_A_wide vs logreg_A", "mean_b"].iloc[0], 4), "0.658636", ttest_src),
        fact("Разброс ROC-AUC по фолдам CV (минимум std)", "0,0113", "0.0113", "reports/logs/figures_bw.log"),
        fact("Разброс ROC-AUC по фолдам CV (максимум std)", "0,0129", "0.0129", "reports/logs/figures_bw.log"),
        fact("t-тест ROC-AUC: средняя разность XGBoost A минус logreg", deci(h1["mean_diff"], 4), h1["mean_diff"], ttest_src),
        fact("t-тест ROC-AUC: минимальный p_holm", deci(roc["p_holm"].min(), 4), roc["p_holm"].min(), ttest_src),
        fact("t-тест PR-AUC: минимальный p_holm", deci(pr["p_holm"].min(), 4), pr["p_holm"].min(), ttest_src),
        fact("t-тест ROC-AUC: минимальный p_holm в H3", deci(h3[h3["metric"] == "roc_auc"]["p_holm"].min(), 4), "0.80409269", ttest_src),
        fact("t-тест PR-AUC: минимальный p_holm в H3", deci(h3[h3["metric"] == "pr_auc"]["p_holm"].min(), 4), "0.57161923", ttest_src),
        fact("t-тест ROC-AUC: минимальный p_holm в H2", deci(h2[h2["metric"] == "roc_auc"]["p_holm"].min(), 4), "0.9524708", ttest_src),
        fact("t-тест ROC-AUC, значимых пар после Холма", "0 из 15", "0 из 15", stats_log),
        fact("t-тест PR-AUC, значимых пар после Холма", "0 из 15", "0 из 15", stats_log),
    ]


def bootstrap_ci_facts() -> list[Fact]:
    ci = pd.read_csv(TABLES_DIR / "stats_bootstrap_ci.csv")
    src = "reports/tables/stats_bootstrap_ci.csv"
    xgb = ci[ci["model"] == "xgb_A_wide"].set_index("metric")
    logreg = ci[ci["model"] == "logreg_A"].set_index("metric")
    return [
        fact("Bootstrap-выборок на тесте", "5000", 5000, "reports/logs/stats_manual.log"),
        fact("Bootstrap-ДИ ROC-AUC XGBoost A: нижняя граница", deci(xgb.loc["roc_auc", "ci_low"], 4), xgb.loc["roc_auc", "ci_low"], src),
        fact("Bootstrap-ДИ ROC-AUC XGBoost A: верхняя граница", deci(xgb.loc["roc_auc", "ci_high"], 4), xgb.loc["roc_auc", "ci_high"], src),
        fact("Bootstrap-ДИ ROC-AUC logreg: нижняя граница", deci(logreg.loc["roc_auc", "ci_low"], 4), logreg.loc["roc_auc", "ci_low"], src),
        fact("Bootstrap-ДИ ROC-AUC logreg: верхняя граница", deci(logreg.loc["roc_auc", "ci_high"], 4), logreg.loc["roc_auc", "ci_high"], src),
        fact("Ширина bootstrap-ДИ ROC-AUC", "0,043", "0.0430", "reports/logs/figures_bw.log"),
        fact("Bootstrap-ДИ прибыли XGBoost A: нижняя граница", deci(xgb.loc["profit_per_customer", "ci_low"], 2), xgb.loc["profit_per_customer", "ci_low"], src),
        fact("Bootstrap-ДИ прибыли XGBoost A: верхняя граница", deci(xgb.loc["profit_per_customer", "ci_high"], 2), xgb.loc["profit_per_customer", "ci_high"], src),
        fact("Bootstrap-ДИ прибыли logreg: нижняя граница", deci(logreg.loc["profit_per_customer", "ci_low"], 2), logreg.loc["profit_per_customer", "ci_low"], src),
        fact("Bootstrap-ДИ прибыли logreg: верхняя граница", deci(logreg.loc["profit_per_customer", "ci_high"], 2), logreg.loc["profit_per_customer", "ci_high"], src),
    ]


def hypothesis_facts() -> list[Fact]:
    """Разности на тесте (bootstrap), McNemar и t-тест для пар H1 (Таблица 3)."""
    boot = pd.read_csv(TABLES_DIR / "stats_bootstrap_diff.csv")
    ttest = pd.read_csv(TABLES_DIR / "stats_resampled_ttest.csv")
    mcnemar = pd.read_csv(TABLES_DIR / "stats_mcnemar_holm.csv")
    boot_src = "reports/tables/stats_bootstrap_diff.csv"
    ttest_src = "reports/tables/stats_resampled_ttest.csv"
    mcnemar_src = "reports/tables/stats_mcnemar_holm.csv"
    facts: list[Fact] = []
    for model_a, label in H1_PAIRS:
        pair = f"{model_a} vs logreg_A"
        b = boot[boot["pair"] == pair].set_index("metric")
        t = ttest[ttest["pair"] == pair]
        m = mcnemar[mcnemar["pair"] == pair].iloc[0]
        facts += [
            fact(f"Табл. 3, {label}: ΔROC-AUC", deci(b.loc["roc_auc", "diff_mean"], 4), b.loc["roc_auc", "diff_mean"], boot_src),
            fact(f"Табл. 3, {label}: p_holm ROC-AUC (bootstrap)", deci(b.loc["roc_auc", "p_holm"], 4), b.loc["roc_auc", "p_holm"], boot_src),
            fact(f"Табл. 3, {label}: ΔPR-AUC", deci(b.loc["pr_auc", "diff_mean"], 4), b.loc["pr_auc", "diff_mean"], boot_src),
            fact(f"Табл. 3, {label}: p_holm PR-AUC (bootstrap)", deci(b.loc["pr_auc", "p_holm"], 4), b.loc["pr_auc", "p_holm"], boot_src),
            fact(f"Табл. 3, {label}: Δприбыли", deci(b.loc["profit_per_customer", "diff_mean"], 2), b.loc["profit_per_customer", "diff_mean"], boot_src),
            fact(f"Табл. 3, {label}: p_holm прибыли (bootstrap)", deci(b.loc["profit_per_customer", "p_holm"], 4), b.loc["profit_per_customer", "p_holm"], boot_src),
            fact(f"Табл. 3, {label}: p_holm МакНемара", deci(m["p_holm"], 4), m["p_holm"], mcnemar_src),
            fact(f"Табл. 3, {label}: p_holm t-теста (ROC-AUC)", deci(t.loc[t["metric"] == "roc_auc", "p_holm"].iloc[0], 4), t.loc[t["metric"] == "roc_auc", "p_holm"].iloc[0], ttest_src),
        ]
    return facts


def interval_facts() -> list[Fact]:
    """Доверительные интервалы разностей и крайние p_holm семейств, упомянутые в тексте."""
    boot = pd.read_csv(TABLES_DIR / "stats_bootstrap_diff.csv")
    mcnemar = pd.read_csv(TABLES_DIR / "stats_mcnemar_holm.csv")
    boot_src = "reports/tables/stats_bootstrap_diff.csv"
    mcnemar_src = "reports/tables/stats_mcnemar_holm.csv"
    b = boot.set_index(["pair", "metric"])
    h1 = boot["family"].str.startswith("H1")
    h3 = boot["family"].str.startswith("H3")
    m_h1 = mcnemar[mcnemar["family"].str.startswith("H1")]
    m_h2 = mcnemar[mcnemar["family"].str.startswith("H2")]
    m_h3 = mcnemar[mcnemar["family"].str.startswith("H3")]
    key = ("xgb_A_wide vs logreg_A", "roc_auc")
    key_pr = ("xgb_A_wide vs logreg_A", "pr_auc")
    key_prf = ("xgb_A_wide vs logreg_A", "profit_per_customer")
    return [
        fact("XGBoost A минус logreg: ДИ ΔROC-AUC, нижняя граница", deci(b.loc[key, "ci_low"], 4), "0.000291", boot_src),
        fact("XGBoost A минус logreg: ДИ ΔROC-AUC, верхняя граница", deci(b.loc[key, "ci_high"], 4), "0.012516", boot_src),
        fact("XGBoost A минус logreg: p ΔROC-AUC (до Холма)", deci(b.loc[key, "p"], 4), "0.0412", boot_src),
        fact("XGBoost A минус logreg: ДИ ΔPR-AUC, нижняя граница", deci(b.loc[key_pr, "ci_low"], 4), "0.017122", boot_src),
        fact("XGBoost A минус logreg: ДИ ΔPR-AUC, верхняя граница", deci(b.loc[key_pr, "ci_high"], 4), "0.060946", boot_src),
        fact("XGBoost A минус logreg: p ΔPR-AUC (до Холма)", deci(b.loc[key_pr, "p"], 4), "0.0008", boot_src),
        fact("XGBoost A минус logreg: ДИ Δприбыли, нижняя граница", deci(b.loc[key_prf, "ci_low"], 2), "0.319375", boot_src),
        fact("XGBoost A минус logreg: ДИ Δприбыли, верхняя граница", deci(b.loc[key_prf, "ci_high"], 2), "2.093683", boot_src),
        fact("XGBoost A минус logreg: p Δприбыли (до Холма)", deci(b.loc[key_prf, "p"], 4), "0.0084", boot_src),
        fact("Bootstrap: минимальный p_holm ROC-AUC в H1", deci(boot[h1 & (boot["metric"] == "roc_auc")]["p_holm"].min(), 4), "0.1296", boot_src),
        fact("Bootstrap: максимальный p_holm ROC-AUC в H1", deci(boot[h1 & (boot["metric"] == "roc_auc")]["p_holm"].max(), 4), "0.1896", boot_src),
        fact("Bootstrap: минимальный p_holm PR-AUC в H1", deci(boot[h1 & (boot["metric"] == "pr_auc")]["p_holm"].min(), 4), "0.0012", boot_src),
        fact("Bootstrap: максимальный p_holm PR-AUC в H1", deci(boot[h1 & (boot["metric"] == "pr_auc")]["p_holm"].max(), 4), "0.0032", boot_src),
        fact("Bootstrap: максимальный p_holm прибыли в H1", deci(boot[h1 & (boot["metric"] == "profit_per_customer")]["p_holm"].max(), 4), "0.172", boot_src),
        fact("Bootstrap: p_holm ROC-AUC в H2", "1,0000", "1.0", boot_src),
        fact("Bootstrap: минимальный p_holm прибыли в H3", deci(boot[h3 & (boot["metric"] == "profit_per_customer")]["p_holm"].min(), 4), "0.3144", boot_src),
        fact("Bootstrap: минимальный p ΔROC-AUC в H3 (до Холма)", deci(boot[h3 & (boot["metric"] == "roc_auc")]["p"].min(), 4), "0.2292", boot_src),
        fact("МакНемар: минимальный p_holm H1", deci(m_h1["p_holm"].min(), 4), "4.346e-05", mcnemar_src),
        fact("МакНемар: максимальный p_holm значимых пар H1", deci(sorted(m_h1["p_holm"])[-2], 4), "0.01174142", mcnemar_src),
        fact("МакНемар: p_holm CatBoost B против logreg", deci(m_h1[m_h1["pair"] == "catboost_B_wide vs logreg_A"]["p_holm"].iloc[0], 4), "0.07223793", mcnemar_src),
        fact("МакНемар: минимальный p_holm H2", deci(m_h2["p_holm"].min(), 4), "0.1094502", mcnemar_src),
        fact("МакНемар: минимальный p_holm H3", deci(m_h3["p_holm"].min(), 4), "0.06798591", mcnemar_src),
        fact("МакНемар: значимых пар бустинг–logreg после Холма", "5 из 6", "5 пар из 6", "README.md"),
    ]


def sensitivity_facts() -> list[Fact]:
    """Таблица 4: прибыль на клиента по сетке success_rate для четырёх моделей и эталона."""
    sens = pd.read_csv(TABLES_DIR / "business_sensitivity.csv")
    src = "reports/tables/business_sensitivity.csv"
    facts: list[Fact] = []
    for key in SENSITIVITY_KEYS:
        rows = sens[sens["key"] == key].set_index("success_rate")
        label = LABELS[key]
        facts.append(
            fact(
                f"Табл. 4, {label}: порог при success_rate 0,3",
                deci(rows.loc[0.3, "threshold_oof"], 2),
                rows.loc[0.3, "threshold_oof"],
                src,
            )
        )
        for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
            facts.append(
                fact(
                    f"Табл. 4, {label}: прибыль на клиента при success_rate {deci(rate, 1)}",
                    deci(rows.loc[rate, "test_profit_per_customer"], 2),
                    rows.loc[rate, "test_profit_per_customer"],
                    src,
                )
            )
    reference = sens[sens["key"] == "reference_contact_all"].set_index("success_rate")
    for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
        facts.append(
            fact(
                f"Табл. 4, Контактировать всех: прибыль на клиента при success_rate {deci(rate, 1)}",
                deci(reference.loc[rate, "test_profit_per_customer"], 2),
                reference.loc[rate, "test_profit_per_customer"],
                src,
            )
        )
    xgb = sens[sens["key"] == "xgb_A_tuned"].set_index("success_rate")
    logreg = sens[sens["key"] == "logreg_tuned"].set_index("success_rate")
    facts += [
        fact("Порог XGBoost A при success_rate 0,1", deci(xgb.loc[0.1, "threshold_oof"], 2), xgb.loc[0.1, "threshold_oof"], src),
        fact("Порог XGBoost A при success_rate 0,5", deci(xgb.loc[0.5, "threshold_oof"], 2), xgb.loc[0.5, "threshold_oof"], src),
        fact("Порог logreg при success_rate 0,1", deci(logreg.loc[0.1, "threshold_oof"], 2), logreg.loc[0.1, "threshold_oof"], src),
        fact("Порог logreg при success_rate 0,5", deci(logreg.loc[0.5, "threshold_oof"], 2), logreg.loc[0.5, "threshold_oof"], src),
        fact("Контактов XGBoost A при success_rate 0,1", int(xgb.loc[0.1, "n_contacts"]), xgb.loc[0.1, "n_contacts"], src),
        fact("Контактов XGBoost A при success_rate 0,5", int(xgb.loc[0.5, "n_contacts"]), xgb.loc[0.5, "n_contacts"], src),
        fact("Контактов logreg при success_rate 0,1", int(logreg.loc[0.1, "n_contacts"]), logreg.loc[0.1, "n_contacts"], src),
        fact("Контактов logreg при success_rate 0,5", int(logreg.loc[0.5, "n_contacts"]), logreg.loc[0.5, "n_contacts"], src),
    ]
    return facts


def shap_facts() -> list[Fact]:
    top = pd.read_csv(TABLES_DIR / "shap_top_features.csv")
    spearman = pd.read_csv(TABLES_DIR / "shap_spearman.csv")
    shap_log = "reports/logs/explain_manual.log"
    src = "reports/tables/shap_top_features.csv"
    facts: list[Fact] = []
    for model in ("xgb_A_tuned", "lgbm_A_tuned", "catboost_A_tuned", "catboost_B_tuned", "logreg_tuned"):
        rows = top[top["model"] == model].sort_values("rank")
        for _, row in rows.iterrows():
            facts.append(
                fact(
                    f"SHAP, {LABELS[model]}, признак {row['feature']} (ранг {int(row['rank'])})",
                    deci(row["mean_abs_shap"], 2),
                    row["mean_abs_shap"],
                    src,
                )
            )
    facts += [
        fact("Спирмен между важностями: минимум", deci(spearman["spearman"].min(), 2), spearman["spearman"].min(), "reports/tables/shap_spearman.csv"),
        fact("Спирмен между важностями: максимум", deci(spearman["spearman"].max(), 2), spearman["spearman"].max(), "reports/tables/shap_spearman.csv"),
        fact("Спирмен: доля пар с p < 0,05", "10 из 10", "10 из 10", shap_log),
        fact("Пересечение топ-5: среднее", "3,5", "3.5", shap_log),
        fact("Доля топ-8 признаков в сумме SHAP, XGBoost A", "82,2 %", "82.2 %", "reports/logs/figures_bw.log"),
        fact("Доля топ-8 признаков в сумме SHAP, LightGBM A", "84,2 %", "84.2 %", "reports/logs/figures_bw.log"),
        fact("Доля топ-8 признаков в сумме SHAP, CatBoost A", "77,8 %", "77.8 %", "reports/logs/figures_bw.log"),
        fact("Доля топ-8 признаков в сумме SHAP, LogisticRegression A", "69,0 %", "69.0 %", "reports/logs/figures_bw.log"),
        fact("Время обучения финальных моделей на train, с (максимум)", "46,9", "46.9", "Readme.md"),
        fact("Время обучения финальных моделей на train, с (минимум)", "0,0", "0.0", "Readme.md"),
        fact("Время инференса на тесте, с (минимум)", "0,0116", "0.0116", "Readme.md"),
        fact("Время инференса на тесте, с (максимум)", "0,0406", "0.0406", "Readme.md"),
    ]
    return facts


def build_facts() -> list[Fact]:
    facts: list[Fact] = []
    facts += data_facts()
    facts += config_facts()
    facts += eda_facts()
    facts += benchmark_facts()
    facts += range_facts()
    facts += cv_facts()
    facts += bootstrap_ci_facts()
    facts += hypothesis_facts()
    facts += interval_facts()
    facts += sensitivity_facts()
    facts += shap_facts()
    return facts


def render_markdown(facts: list[Fact]) -> str:
    lines = [
        "# Факты статьи",
        "",
        "Реестр генерируется `python -m src.article_facts` из готовых артефактов "
        "(`reports/tables/*.csv`, `reports/logs/*`, `configs/*`).",
        "«Значение в статье» записано так, как оно должно стоять в рукописи; "
        "«Значение в источнике» — как в файле-источнике. Оба столбца сверяются "
        "автоматически (`python -m src.article_checks`).",
        "",
        "| № | Показатель | Значение в статье | Значение в источнике | Файл-источник |",
        "| --- | --- | --- | --- | --- |",
    ]
    for index, item in enumerate(facts, start=1):
        lines.append(f"| {index} | {item.name} | {item.display} | {item.source_value} | {item.source_file} |")
    return "\n".join(lines) + "\n"


def write_facts(path: Path = FACTS_PATH) -> list[Fact]:
    facts = build_facts()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(facts), encoding="utf-8")
    print(f"Реестр фактов: {path}, строк = {len(facts)}")
    return facts


def main() -> None:
    write_facts()


if __name__ == "__main__":
    main()
