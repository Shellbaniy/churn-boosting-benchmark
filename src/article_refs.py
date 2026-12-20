"""Библиография статьи: 35 источников в двух стилях.

ru — ГОСТ (русскоязычная версия), en — Scopus-стиль (англоязычный блок).
Нумерация не хранится: её задаёт порядок первого цитирования в тексте
(`src/article_build.py`), поэтому список литературы всегда совпадает с текстом.
Ключ `repo` в blind-версии заменяется заглушкой без ссылки.
"""
from __future__ import annotations

from dataclasses import dataclass

ACCESS_DATE = "19.12.2026"


@dataclass(frozen=True)
class Reference:
    key: str
    ru: str
    en: str
    anonymize: bool = False


REFERENCES: tuple[Reference, ...] = (
    Reference(
        key="chen2016",
        ru="Chen T., Guestrin C. XGBoost: A scalable tree boosting system // Proceedings of the 22nd ACM SIGKDD "
        "International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2016. P. 785–794.",
        en="Chen T., Guestrin C. (2016) XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM "
        "SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794.",
    ),
    Reference(
        key="ke2017",
        ru="Ke G., Meng Q., Finley T., Wang T., Chen W., Ma W., Ye Q., Liu T.-Y. LightGBM: A highly efficient "
        "gradient boosting decision tree // Advances in Neural Information Processing Systems 30 (NIPS 2017). "
        "2017. P. 3146–3154.",
        en="Ke G., Meng Q., Finley T., Wang T., Chen W., Ma W., Ye Q., Liu T.-Y. (2017) LightGBM: A highly "
        "efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30 "
        "(NIPS 2017), pp. 3146–3154.",
    ),
    Reference(
        key="prokhorenkova2018",
        ru="Prokhorenkova L., Gusev G., Vorobev A., Dorogush A.V., Gulin A. CatBoost: Unbiased boosting with "
        "categorical features // Advances in Neural Information Processing Systems 31 (NeurIPS 2018). 2018. "
        "P. 6638–6648.",
        en="Prokhorenkova L., Gusev G., Vorobev A., Dorogush A.V., Gulin A. (2018) CatBoost: Unbiased boosting "
        "with categorical features. Advances in Neural Information Processing Systems 31 (NeurIPS 2018), "
        "pp. 6638–6648.",
    ),
    Reference(
        key="dorogush2018",
        ru="Dorogush A.V., Ershov V., Gulin A. CatBoost: Gradient boosting with categorical features support "
        "[Электронный ресурс] // arXiv:1810.11363. 2018. URL: https://arxiv.org/abs/1810.11363 "
        f"(дата обращения: {ACCESS_DATE}).",
        en="Dorogush A.V., Ershov V., Gulin A. (2018) CatBoost: Gradient boosting with categorical features "
        "support. arXiv:1810.11363 [online]. URL: https://arxiv.org/abs/1810.11363 "
        f"(accessed {ACCESS_DATE}).",
    ),
    Reference(
        key="friedman2001",
        ru="Friedman J.H. Greedy function approximation: A gradient boosting machine // The Annals of Statistics. "
        "2001. Vol. 29, no. 5. P. 1189–1232.",
        en="Friedman J.H. (2001) Greedy function approximation: A gradient boosting machine. The Annals of "
        "Statistics, vol. 29, no. 5, pp. 1189–1232.",
    ),
    Reference(
        key="bentjac2021",
        ru="Bentéjac C., Csörgő A., Martínez-Muñoz G. A comparative analysis of gradient boosting algorithms // "
        "Artificial Intelligence Review. 2021. Vol. 54. P. 1937–1967. [ПРОВЕРИТЬ: страницы]",
        en="Bentéjac C., Csörgő A., Martínez-Muñoz G. (2021) A comparative analysis of gradient boosting "
        "algorithms. Artificial Intelligence Review, vol. 54, pp. 1937–1967. [CHECK: pages]",
    ),
    Reference(
        key="grinsztajn2022",
        ru="Grinsztajn L., Oyallon E., Varoquaux G. Why do tree-based models still outperform deep learning on "
        "typical tabular data? // Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets "
        "and Benchmarks Track. 2022. [ПРОВЕРИТЬ: страницы]",
        en="Grinsztajn L., Oyallon E., Varoquaux G. (2022) Why do tree-based models still outperform deep "
        "learning on typical tabular data? Advances in Neural Information Processing Systems 35 (NeurIPS 2022), "
        "Datasets and Benchmarks Track. [CHECK: pages]",
    ),
    Reference(
        key="shwartzziv2022",
        ru="Shwartz-Ziv R., Armon A. Tabular data: Deep learning is not all you need // Information Fusion. "
        "2022. Vol. 81. P. 84–90.",
        en="Shwartz-Ziv R., Armon A. (2022) Tabular data: Deep learning is not all you need. Information "
        "Fusion, vol. 81, pp. 84–90.",
    ),
    Reference(
        key="lessmann2015",
        ru="Lessmann S., Baesens B., Seow H.-V., Thomas L.C. Benchmarking state-of-the-art classification "
        "algorithms for credit scoring: An update of research // European Journal of Operational Research. "
        "2015. Vol. 247, no. 1. P. 124–136.",
        en="Lessmann S., Baesens B., Seow H.-V., Thomas L.C. (2015) Benchmarking state-of-the-art "
        "classification algorithms for credit scoring: An update of research. European Journal of Operational "
        "Research, vol. 247, no. 1, pp. 124–136.",
    ),
    Reference(
        key="vafeiadis2015",
        ru="Vafeiadis T., Diamantaras K.I., Sarigiannidis G., Chatzisavvas K.C. A comparison of machine "
        "learning techniques for customer churn prediction // Simulation Modelling Practice and Theory. 2015. "
        "Vol. 55. P. 1–9.",
        en="Vafeiadis T., Diamantaras K.I., Sarigiannidis G., Chatzisavvas K.C. (2015) A comparison of machine "
        "learning techniques for customer churn prediction. Simulation Modelling Practice and Theory, vol. 55, "
        "pp. 1–9.",
    ),
    Reference(
        key="verbeke2012",
        ru="Verbeke W., Dejaeger K., Martens D., Hur J., Baesens B. New insights into churn prediction in the "
        "telecommunication sector: A profit driven data mining approach // European Journal of Operational "
        "Research. 2012. Vol. 218, no. 1. P. 211–229.",
        en="Verbeke W., Dejaeger K., Martens D., Hur J., Baesens B. (2012) New insights into churn prediction "
        "in the telecommunication sector: A profit driven data mining approach. European Journal of Operational "
        "Research, vol. 218, no. 1, pp. 211–229.",
    ),
    Reference(
        key="verbraken2013",
        ru="Verbraken T., Verbeke W., Baesens B. A novel profit maximizing metric for measuring classification "
        "performance of customer churn prediction models // IEEE Transactions on Knowledge and Data "
        "Engineering. 2013. Vol. 25, no. 5. P. 961–973.",
        en="Verbraken T., Verbeke W., Baesens B. (2013) A novel profit maximizing metric for measuring "
        "classification performance of customer churn prediction models. IEEE Transactions on Knowledge and "
        "Data Engineering, vol. 25, no. 5, pp. 961–973.",
    ),
    Reference(
        key="neslin2006",
        ru="Neslin S.A., Gupta S., Kamakura W., Lu J., Mason C.H. Defection detection: Measuring and "
        "understanding the predictive accuracy of customer churn models // Journal of Marketing Research. "
        "2006. Vol. 43, no. 2. P. 204–211.",
        en="Neslin S.A., Gupta S., Kamakura W., Lu J., Mason C.H. (2006) Defection detection: Measuring and "
        "understanding the predictive accuracy of customer churn models. Journal of Marketing Research, "
        "vol. 43, no. 2, pp. 204–211.",
    ),
    Reference(
        key="lemmens2006",
        ru="Lemmens A., Croux C. Bagging and boosting classification trees to predict churn // Journal of "
        "Marketing Research. 2006. Vol. 43, no. 2. P. 276–286.",
        en="Lemmens A., Croux C. (2006) Bagging and boosting classification trees to predict churn. Journal of "
        "Marketing Research, vol. 43, no. 2, pp. 276–286.",
    ),
    Reference(
        key="fernandez2014",
        ru="Fernández A., García S., Galar M., Prati R.C., Krawczyk B., Herrera F. Do we need hundreds of "
        "classifiers to solve real world classification problems? // Journal of Machine Learning Research. "
        "2014. Vol. 15. P. 3133–3181.",
        en="Fernández A., García S., Galar M., Prati R.C., Krawczyk B., Herrera F. (2014) Do we need hundreds "
        "of classifiers to solve real world classification problems? Journal of Machine Learning Research, "
        "vol. 15, pp. 3133–3181.",
    ),
    Reference(
        key="demsar2006",
        ru="Demšar J. Statistical comparisons of classifiers over multiple data sets // Journal of Machine "
        "Learning Research. 2006. Vol. 7. P. 1–30.",
        en="Demšar J. (2006) Statistical comparisons of classifiers over multiple data sets. Journal of "
        "Machine Learning Research, vol. 7, pp. 1–30.",
    ),
    Reference(
        key="nadeau2003",
        ru="Nadeau C., Bengio Y. Inference for the generalization error // Machine Learning. 2003. Vol. 52, "
        "no. 3. P. 239–281.",
        en="Nadeau C., Bengio Y. (2003) Inference for the generalization error. Machine Learning, vol. 52, "
        "no. 3, pp. 239–281.",
    ),
    Reference(
        key="bouckaert2004",
        ru="Bouckaert R.R., Frank E. Evaluating the replicability of significance tests for comparing learning "
        "algorithms // Advances in Knowledge Discovery and Data Mining (PAKDD 2004), LNAI 3056. Berlin: "
        "Springer, 2004. P. 3–12.",
        en="Bouckaert R.R., Frank E. (2004) Evaluating the replicability of significance tests for comparing "
        "learning algorithms. Advances in Knowledge Discovery and Data Mining (PAKDD 2004), LNAI 3056, "
        "pp. 3–12.",
    ),
    Reference(
        key="dietterich1998",
        ru="Dietterich T.G. Approximate statistical tests for comparing supervised classification learning "
        "algorithms // Neural Computation. 1998. Vol. 10, no. 7. P. 1895–1923.",
        en="Dietterich T.G. (1998) Approximate statistical tests for comparing supervised classification "
        "learning algorithms. Neural Computation, vol. 10, no. 7, pp. 1895–1923.",
    ),
    Reference(
        key="holm1979",
        ru="Holm S. A simple sequentially rejective multiple test procedure // Scandinavian Journal of "
        "Statistics. 1979. Vol. 6, no. 2. P. 65–70.",
        en="Holm S. (1979) A simple sequentially rejective multiple test procedure. Scandinavian Journal of "
        "Statistics, vol. 6, no. 2, pp. 65–70.",
    ),
    Reference(
        key="mcnemar1947",
        ru="McNemar Q. Note on the sampling error of the difference between correlated proportions or "
        "percentages // Psychometrika. 1947. Vol. 12, no. 2. P. 153–157.",
        en="McNemar Q. (1947) Note on the sampling error of the difference between correlated proportions or "
        "percentages. Psychometrika, vol. 12, no. 2, pp. 153–157.",
    ),
    Reference(
        key="efron1979",
        ru="Efron B. Bootstrap methods: Another look at the jackknife // The Annals of Statistics. 1979. "
        "Vol. 7, no. 1. P. 1–26.",
        en="Efron B. (1979) Bootstrap methods: Another look at the jackknife. The Annals of Statistics, "
        "vol. 7, no. 1, pp. 1–26.",
    ),
    Reference(
        key="efron1993",
        ru="Efron B., Tibshirani R.J. An Introduction to the Bootstrap. New York: Chapman & Hall, 1993.",
        en="Efron B., Tibshirani R.J. (1993) An Introduction to the Bootstrap. New York: Chapman & Hall.",
    ),
    Reference(
        key="saito2015",
        ru="Saito T., Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when "
        "evaluating binary classifiers on imbalanced datasets // PLoS ONE. 2015. Vol. 10, no. 3. e0118432.",
        en="Saito T., Rehmsmeier M. (2015) The precision-recall plot is more informative than the ROC plot "
        "when evaluating binary classifiers on imbalanced datasets. PLoS ONE, vol. 10, no. 3, e0118432.",
    ),
    Reference(
        key="brier1950",
        ru="Brier G.W. Verification of forecasts expressed in terms of probability // Monthly Weather Review. "
        "1950. Vol. 78, no. 1. P. 1–3.",
        en="Brier G.W. (1950) Verification of forecasts expressed in terms of probability. Monthly Weather "
        "Review, vol. 78, no. 1, pp. 1–3.",
    ),
    Reference(
        key="cawley2010",
        ru="Cawley G.C., Talbot N.L.C. On over-fitting in model selection and subsequent selection bias in "
        "performance evaluation // Journal of Machine Learning Research. 2010. Vol. 11. P. 2079–2107.",
        en="Cawley G.C., Talbot N.L.C. (2010) On over-fitting in model selection and subsequent selection bias "
        "in performance evaluation. Journal of Machine Learning Research, vol. 11, pp. 2079–2107.",
    ),
    Reference(
        key="varma2006",
        ru="Varma S., Simon R. Bias in error estimation when using cross-validation for model selection // BMC "
        "Bioinformatics. 2006. Vol. 7. Art. 91.",
        en="Varma S., Simon R. (2006) Bias in error estimation when using cross-validation for model "
        "selection. BMC Bioinformatics, vol. 7, art. 91.",
    ),
    Reference(
        key="akiba2019",
        ru="Akiba T., Sano S., Yanase T., Ohta T., Koyama M. Optuna: A next-generation hyperparameter "
        "optimization framework // Proceedings of the 25th ACM SIGKDD International Conference on Knowledge "
        "Discovery and Data Mining. New York: ACM, 2019. P. 2623–2631.",
        en="Akiba T., Sano S., Yanase T., Ohta T., Koyama M. (2019) Optuna: A next-generation hyperparameter "
        "optimization framework. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge "
        "Discovery and Data Mining, pp. 2623–2631.",
    ),
    Reference(
        key="lundberg2017",
        ru="Lundberg S.M., Lee S.-I. A unified approach to interpreting model predictions // Advances in Neural "
        "Information Processing Systems 30 (NIPS 2017). 2017. P. 4765–4774.",
        en="Lundberg S.M., Lee S.-I. (2017) A unified approach to interpreting model predictions. Advances in "
        "Neural Information Processing Systems 30 (NIPS 2017), pp. 4765–4774.",
    ),
    Reference(
        key="lundberg2020",
        ru="Lundberg S.M., Erion G., Chen H., DeGrave A., Prutkin J.M., Nair B., Katz R., Himmelfarb J., "
        "Bansal N., Lee S.-I. From local explanations to global understanding with explainable AI for trees // "
        "Nature Machine Intelligence. 2020. Vol. 2. P. 56–67.",
        en="Lundberg S.M., Erion G., Chen H., DeGrave A., Prutkin J.M., Nair B., Katz R., Himmelfarb J., "
        "Bansal N., Lee S.-I. (2020) From local explanations to global understanding with explainable AI for "
        "trees. Nature Machine Intelligence, vol. 2, pp. 56–67.",
    ),
    Reference(
        key="pedregosa2011",
        ru="Pedregosa F., Varoquaux G., Gramfort A., Michel V., Thirion B., Grisel O., Blondel M., "
        "Prettenhofer P., Weiss R., Dubourg V., Vanderplas J., Passos A., Cournapeau D., Brucher M., "
        "Perrot M., Duchesnay É. Scikit-learn: Machine learning in Python // Journal of Machine Learning "
        "Research. 2011. Vol. 12. P. 2825–2830.",
        en="Pedregosa F., Varoquaux G., Gramfort A., Michel V., Thirion B., Grisel O., Blondel M., "
        "Prettenhofer P., Weiss R., Dubourg V., Vanderplas J., Passos A., Cournapeau D., Brucher M., "
        "Perrot M., Duchesnay É. (2011) Scikit-learn: Machine learning in Python. Journal of Machine "
        "Learning Research, vol. 12, pp. 2825–2830.",
    ),
    Reference(
        key="telco",
        ru="Telco Customer Churn [Электронный ресурс] // Kaggle. URL: "
        "https://www.kaggle.com/datasets/blastchar/telco-customer-churn "
        f"(дата обращения: {ACCESS_DATE}). [ПРОВЕРИТЬ: год публикации набора и точный URL]",
        en="Telco Customer Churn [online]. Kaggle. URL: "
        "https://www.kaggle.com/datasets/blastchar/telco-customer-churn "
        f"(accessed {ACCESS_DATE}). [CHECK: dataset publication year and exact URL]",
    ),
    Reference(
        key="repo",
        ru="churn-boosting-benchmark: код и артефакты воспроизведения [Электронный ресурс]. URL: "
        f"[ССЫЛКА НА РЕПОЗИТОРИЙ — ПРОВЕРИТЬ] (дата обращения: {ACCESS_DATE}).",
        en="churn-boosting-benchmark: code and reproducibility artifacts [online]. URL: "
        f"[REPOSITORY LINK — TO VERIFY] (accessed {ACCESS_DATE}).",
        anonymize=True,
    ),
    Reference(
        key="rus1",
        ru="[НУЖЕН РУССКОЯЗЫЧНЫЙ ИСТОЧНИК: статья по прогнозированию оттока клиентов методами машинного "
        "обучения — реквизиты не подтверждены, доступа в сеть не было]",
        en="[RUSSIAN-LANGUAGE SOURCE NEEDED: article on customer churn prediction with machine learning — "
        "bibliographic details not verified, no network access]",
    ),
    Reference(
        key="rus2",
        ru="[НУЖЕН РУССКОЯЗЫЧНЫЙ ИСТОЧНИК: статья по сравнению алгоритмов градиентного бустинга — "
        "реквизиты не подтверждены, доступа в сеть не было]",
        en="[RUSSIAN-LANGUAGE SOURCE NEEDED: article comparing gradient boosting algorithms — bibliographic "
        "details not verified, no network access]",
    ),
)

BLIND_REPLACEMENTS: dict[str, dict[str, str]] = {
    "repo": {
        "ru": "churn-boosting-benchmark: код и артефакты воспроизведения [Электронный ресурс]. URL: "
        f"[ссылка на репозиторий скрыта для рецензирования] (дата обращения: {ACCESS_DATE}).",
        "en": "churn-boosting-benchmark: code and reproducibility artifacts [online]. URL: "
        f"[repository link hidden for double-blind review] (accessed {ACCESS_DATE}).",
    }
}

REFERENCE_INDEX: dict[str, Reference] = {reference.key: reference for reference in REFERENCES}
