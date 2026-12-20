# Факты статьи

Реестр генерируется `python -m src.article_facts` из готовых артефактов (`reports/tables/*.csv`, `reports/logs/*`, `configs/*`).
«Значение в статье» записано так, как оно должно стоять в рукописи; «Значение в источнике» — как в файле-источнике. Оба столбца сверяются автоматически (`python -m src.article_checks`).

| № | Показатель | Значение в статье | Значение в источнике | Файл-источник |
| --- | --- | --- | --- | --- |
| 1 | Строк в исходном датасете | 7043 | 7043 | reports/tables/data_summary.csv |
| 2 | Колонок после удаления customerID | 20 | 20 | reports/tables/data_summary.csv |
| 3 | Признаков (без целевой переменной) | 19 | 19 | reports/tables/data_summary.csv |
| 4 | Доля оттока в датасете | 0,2654 | 0.2654 | reports/tables/data_summary.csv |
| 5 | Пропусков TotalCharges | 11 | 11 | reports/tables/data_summary.csv |
| 6 | Пропусков TotalCharges при tenure = 0 | 11 | 11 | reports/tables/data_summary.csv |
| 7 | Полных дубликатов строк | 22 | 22 | reports/tables/data_summary.csv |
| 8 | Строк в train | 5634 | 5634 | reports/tables/data_summary.csv |
| 9 | Строк в test | 1409 | 1409 | reports/tables/data_summary.csv |
| 10 | Колонок на входе | 21 | 21 | reports/logs/data.log |
| 11 | Случайное зерно (seed) | 42 | 42 | configs/config.yaml |
| 12 | Клиентов с оттоком в тесте | 374 | 374 | reports/logs/benchmark_manual.log |
| 13 | Стоимость удержательного предложения | 50 | 50 | configs/business.yaml |
| 14 | Ценность клиента (CLV) | 500 | 500 | configs/business.yaml |
| 15 | Доля успешных удержаний | 0,3 | 0.3 | configs/business.yaml |
| 16 | Число исследований Optuna | 13 | 13 | Readme.md |
| 17 | Испытаний в поиске бустингов | 100 | 100 | reports/tables/best_params.json |
| 18 | Испытаний в поиске logreg | 20 | 20 | reports/tables/best_params.json |
| 19 | Суммарное время тюнинга, с | 4838,7 | 4838.7 | Readme.md |
| 20 | Время тюнинга catboost_B, с | 2561,8 | 2561.76 | reports/tables/best_params.json |
| 21 | Время тюнинга catboost_B_wide, с | 1492,6 | 1492.6 | reports/tables/best_params.json |
| 22 | Время тюнинга catboost_A, с | 152,97 | 152.97 | reports/tables/best_params.json |
| 23 | Минимальная медиана best_iteration | 63 | 63 | reports/tables/best_params.json |
| 24 | Максимальная медиана best_iteration | 455 | 455 | reports/tables/best_params.json |
| 25 | Уровней у категориальных признаков: минимум | 2 | 2 | reports/logs/cardinality.log |
| 26 | Уровней у категориальных признаков: максимум | 4 | 4 | reports/logs/cardinality.log |
| 27 | Accuracy константного прогноза «все остаются» | 73,46 % | 0.7346 | reports/logs/eda.log |
| 28 | Доля оттока, Month-to-month | 42,75 % | 42.75% | reports/logs/eda.log |
| 29 | Доля оттока, One year | 11,08 % | 11.08% | reports/logs/eda.log |
| 30 | Доля оттока, Two year | 2,87 % | 2.87% | reports/logs/eda.log |
| 31 | Доля оттока, Fiber optic | 42,09 % | 42.09% | reports/logs/eda.log |
| 32 | Доля оттока, DSL | 18,69 % | 18.69% | reports/logs/eda.log |
| 33 | Доля оттока, InternetService = No | 7,25 % | 7.25% | reports/logs/eda.log |
| 34 | Доля оттока, Electronic check | 45,74 % | 45.74% | reports/logs/eda.log |
| 35 | XGBoost A: ROC-AUC на тесте | 0,8474 | 0.8474 | reports/tables/test_benchmark.csv |
| 36 | XGBoost A: PR-AUC на тесте | 0,6675 | 0.6675 | reports/tables/test_benchmark.csv |
| 37 | XGBoost A: Brier на тесте | 0,1349 | 0.1349 | reports/tables/test_benchmark.csv |
| 38 | XGBoost A: порог из OOF | 0,36 | 0.36 | reports/tables/test_benchmark.csv |
| 39 | XGBoost A: прибыль на клиента, у.е. | 11,92 | 11.9233 | reports/tables/test_benchmark.csv |
| 40 | XGBoost A: контактов на тесте | 474 | 474.0 | reports/tables/test_benchmark.csv |
| 41 | XGBoost A: recall при пороге | 0,7219 | 0.7219 | reports/tables/test_benchmark.csv |
| 42 | XGBoost A: precision при пороге | 0,5696 | 0.5696 | reports/tables/test_benchmark.csv |
| 43 | XGBoost B: ROC-AUC на тесте | 0,8473 | 0.8473 | reports/tables/test_benchmark.csv |
| 44 | XGBoost B: PR-AUC на тесте | 0,6667 | 0.6667 | reports/tables/test_benchmark.csv |
| 45 | XGBoost B: Brier на тесте | 0,1349 | 0.1349 | reports/tables/test_benchmark.csv |
| 46 | XGBoost B: порог из OOF | 0,35 | 0.35 | reports/tables/test_benchmark.csv |
| 47 | XGBoost B: прибыль на клиента, у.е. | 11,96 | 11.9588 | reports/tables/test_benchmark.csv |
| 48 | XGBoost B: контактов на тесте | 485 | 485.0 | reports/tables/test_benchmark.csv |
| 49 | XGBoost B: recall при пороге | 0,7326 | 0.7326 | reports/tables/test_benchmark.csv |
| 50 | XGBoost B: precision при пороге | 0,5649 | 0.5649 | reports/tables/test_benchmark.csv |
| 51 | LightGBM A: ROC-AUC на тесте | 0,8459 | 0.8459 | reports/tables/test_benchmark.csv |
| 52 | LightGBM A: PR-AUC на тесте | 0,6679 | 0.6679 | reports/tables/test_benchmark.csv |
| 53 | LightGBM A: Brier на тесте | 0,1355 | 0.1355 | reports/tables/test_benchmark.csv |
| 54 | LightGBM A: порог из OOF | 0,37 | 0.37 | reports/tables/test_benchmark.csv |
| 55 | LightGBM A: прибыль на клиента, у.е. | 11,89 | 11.8879 | reports/tables/test_benchmark.csv |
| 56 | LightGBM A: контактов на тесте | 460 | 460.0 | reports/tables/test_benchmark.csv |
| 57 | LightGBM A: recall при пороге | 0,7086 | 0.7086 | reports/tables/test_benchmark.csv |
| 58 | LightGBM A: precision при пороге | 0,5761 | 0.5761 | reports/tables/test_benchmark.csv |
| 59 | LightGBM B: ROC-AUC на тесте | 0,8475 | 0.8475 | reports/tables/test_benchmark.csv |
| 60 | LightGBM B: PR-AUC на тесте | 0,6626 | 0.6626 | reports/tables/test_benchmark.csv |
| 61 | LightGBM B: Brier на тесте | 0,1350 | 0.135 | reports/tables/test_benchmark.csv |
| 62 | LightGBM B: порог из OOF | 0,32 | 0.32 | reports/tables/test_benchmark.csv |
| 63 | LightGBM B: прибыль на клиента, у.е. | 11,99 | 11.9943 | reports/tables/test_benchmark.csv |
| 64 | LightGBM B: контактов на тесте | 508 | 508.0 | reports/tables/test_benchmark.csv |
| 65 | LightGBM B: recall при пороге | 0,7540 | 0.754 | reports/tables/test_benchmark.csv |
| 66 | LightGBM B: precision при пороге | 0,5551 | 0.5551 | reports/tables/test_benchmark.csv |
| 67 | CatBoost A: ROC-AUC на тесте | 0,8472 | 0.8472 | reports/tables/test_benchmark.csv |
| 68 | CatBoost A: PR-AUC на тесте | 0,6669 | 0.6669 | reports/tables/test_benchmark.csv |
| 69 | CatBoost A: Brier на тесте | 0,1350 | 0.135 | reports/tables/test_benchmark.csv |
| 70 | CatBoost A: порог из OOF | 0,36 | 0.36 | reports/tables/test_benchmark.csv |
| 71 | CatBoost A: прибыль на клиента, у.е. | 11,46 | 11.462 | reports/tables/test_benchmark.csv |
| 72 | CatBoost A: контактов на тесте | 457 | 457.0 | reports/tables/test_benchmark.csv |
| 73 | CatBoost A: recall при пороге | 0,6952 | 0.6952 | reports/tables/test_benchmark.csv |
| 74 | CatBoost A: precision при пороге | 0,5689 | 0.5689 | reports/tables/test_benchmark.csv |
| 75 | CatBoost B: ROC-AUC на тесте | 0,8463 | 0.8463 | reports/tables/test_benchmark.csv |
| 76 | CatBoost B: PR-AUC на тесте | 0,6678 | 0.6678 | reports/tables/test_benchmark.csv |
| 77 | CatBoost B: Brier на тесте | 0,1350 | 0.135 | reports/tables/test_benchmark.csv |
| 78 | CatBoost B: порог из OOF | 0,33 | 0.33 | reports/tables/test_benchmark.csv |
| 79 | CatBoost B: прибыль на клиента, у.е. | 11,46 | 11.462 | reports/tables/test_benchmark.csv |
| 80 | CatBoost B: контактов на тесте | 505 | 505.0 | reports/tables/test_benchmark.csv |
| 81 | CatBoost B: recall при пороге | 0,7380 | 0.738 | reports/tables/test_benchmark.csv |
| 82 | CatBoost B: precision при пороге | 0,5465 | 0.5465 | reports/tables/test_benchmark.csv |
| 83 | LogisticRegression A: ROC-AUC на тесте | 0,8410 | 0.841 | reports/tables/test_benchmark.csv |
| 84 | LogisticRegression A: PR-AUC на тесте | 0,6271 | 0.6271 | reports/tables/test_benchmark.csv |
| 85 | LogisticRegression A: Brier на тесте | 0,1387 | 0.1387 | reports/tables/test_benchmark.csv |
| 86 | LogisticRegression A: порог из OOF | 0,32 | 0.32 | reports/tables/test_benchmark.csv |
| 87 | LogisticRegression A: прибыль на клиента, у.е. | 10,72 | 10.7168 | reports/tables/test_benchmark.csv |
| 88 | LogisticRegression A: контактов на тесте | 511 | 511.0 | reports/tables/test_benchmark.csv |
| 89 | LogisticRegression A: recall при пороге | 0,7246 | 0.7246 | reports/tables/test_benchmark.csv |
| 90 | LogisticRegression A: precision при пороге | 0,5303 | 0.5303 | reports/tables/test_benchmark.csv |
| 91 | XGBoost A: общая прибыль на тесте, у.е. | 16 800 | 16800.0 | reports/tables/test_benchmark.csv |
| 92 | LogisticRegression A: общая прибыль на тесте, у.е. | 15 100 | 15100.0 | reports/tables/test_benchmark.csv |
| 93 | DummyClassifier: ROC-AUC | 0,5000 | 0.5 | reports/tables/test_benchmark.csv |
| 94 | DummyClassifier: PR-AUC | 0,2654 | 0.2654 | reports/tables/test_benchmark.csv |
| 95 | DummyClassifier: Brier | 0,1950 | 0.195 | reports/tables/test_benchmark.csv |
| 96 | LogisticRegression A: время обучения на train, с | 0,06 | 0.06 | reports/tables/test_benchmark.csv |
| 97 | LightGBM A: время обучения на train, с | 0,06 | 0.06 | reports/tables/test_benchmark.csv |
| 98 | CatBoost B: время обучения на train, с | 3,16 | 3.16 | reports/tables/test_benchmark.csv |
| 99 | Контактировать всех: прибыль на клиента, у.е. | -10,18 | -10.1845 | reports/tables/test_benchmark.csv |
| 100 | Контактировать всех: контактов | 1409 | 1409.0 | reports/tables/test_benchmark.csv |
| 101 | Не контактировать никого: прибыль на клиента, у.е. | 0,00 | 0.0 | reports/tables/test_benchmark.csv |
| 102 | Не контактировать никого: контактов | 0 | 0.0 | reports/tables/test_benchmark.csv |
| 103 | PR-AUC у бустингов: минимум | 0,6626 | 0.6626 | reports/tables/test_benchmark.csv |
| 104 | PR-AUC у бустингов: максимум | 0,6679 | 0.6679 | reports/tables/test_benchmark.csv |
| 105 | Brier у бустингов: минимум | 0,1349 | 0.1349 | reports/tables/test_benchmark.csv |
| 106 | Brier у бустингов: максимум | 0,1355 | 0.1355 | reports/tables/test_benchmark.csv |
| 107 | Пороги tuned-моделей: минимум | 0,32 | 0.32 | reports/tables/test_benchmark.csv |
| 108 | Пороги tuned-моделей: максимум | 0,37 | 0.37 | reports/tables/test_benchmark.csv |
| 109 | Recall при пороге: минимум | 0,6952 | 0.6952 | reports/tables/test_benchmark.csv |
| 110 | Recall при пороге: максимум | 0,754 | 0.754 | reports/tables/test_benchmark.csv |
| 111 | Precision при пороге: минимум | 0,5303 | 0.5303 | reports/tables/test_benchmark.csv |
| 112 | Precision при пороге: максимум | 0,5761 | 0.5761 | reports/tables/test_benchmark.csv |
| 113 | Контактов на тесте: минимум | 457 | 457 | reports/tables/test_benchmark.csv |
| 114 | Контактов на тесте: максимум | 511 | 511 | reports/tables/test_benchmark.csv |
| 115 | Прибыль на клиента у бустингов: минимум | 11,46 | 11.462 | reports/tables/test_benchmark.csv |
| 116 | Прибыль на клиента у бустингов: максимум | 11,99 | 11.9943 | reports/tables/test_benchmark.csv |
| 117 | ROC-AUC tuned-моделей: минимум | 0,8410 | 0.841 | reports/tables/test_benchmark.csv |
| 118 | ROC-AUC tuned-моделей: максимум | 0,8475 | 0.8475 | reports/tables/test_benchmark.csv |
| 119 | Разбиений CV на модель | 25 | 25 | reports/logs/stats_manual.log |
| 120 | Строк в таблице CV-оценок | 175 | 175 | reports/logs/stats_manual.log |
| 121 | Число tuned-моделей в CV | 7 | 7 | reports/logs/stats_manual.log |
| 122 | Число зарегистрированных пар | 15 | 15 | reports/logs/stats_manual.log |
| 123 | Уровень значимости alpha | 0,05 | 0.05 | reports/logs/stats_manual.log |
| 124 | Степени свободы t-теста | 24 | 24 | reports/tables/stats_resampled_ttest.csv |
| 125 | Критическое значение t | 2,064 | 2.0639 | reports/tables/stats_resampled_ttest.csv |
| 126 | Отношение n_test/n_train | 0,25 | 0.25 | reports/tables/stats_resampled_ttest.csv |
| 127 | Минимально обнаружимое различие ROC-AUC (MDE) | 0,0021 | 0.0021 | reports/logs/stats_manual.log |
| 128 | Медианный SE разности ROC-AUC | 0,0010 | 0.0010 | reports/logs/stats_manual.log |
| 129 | CV ROC-AUC, минимум у бустингов | 0,8489 | 0.848896 | reports/tables/stats_resampled_ttest.csv |
| 130 | CV ROC-AUC, максимум у бустингов | 0,8506 | 0.850586 | reports/tables/stats_resampled_ttest.csv |
| 131 | CV ROC-AUC, logreg_tuned | 0,8460 | 0.845967 | reports/tables/stats_resampled_ttest.csv |
| 132 | CV PR-AUC, минимум у бустингов | 0,6677 | 0.667653 | reports/tables/stats_resampled_ttest.csv |
| 133 | CV PR-AUC, максимум у бустингов | 0,6714 | 0.671401 | reports/tables/stats_resampled_ttest.csv |
| 134 | CV PR-AUC, logreg_tuned | 0,6586 | 0.658636 | reports/tables/stats_resampled_ttest.csv |
| 135 | Разброс ROC-AUC по фолдам CV (минимум std) | 0,0113 | 0.0113 | reports/logs/figures_bw.log |
| 136 | Разброс ROC-AUC по фолдам CV (максимум std) | 0,0129 | 0.0129 | reports/logs/figures_bw.log |
| 137 | t-тест ROC-AUC: средняя разность XGBoost A минус logreg | 0,0046 | 0.004619 | reports/tables/stats_resampled_ttest.csv |
| 138 | t-тест ROC-AUC: минимальный p_holm | 0,1134 | 0.11337495 | reports/tables/stats_resampled_ttest.csv |
| 139 | t-тест PR-AUC: минимальный p_holm | 0,1673 | 0.16733757 | reports/tables/stats_resampled_ttest.csv |
| 140 | t-тест ROC-AUC: минимальный p_holm в H3 | 0,8041 | 0.80409269 | reports/tables/stats_resampled_ttest.csv |
| 141 | t-тест PR-AUC: минимальный p_holm в H3 | 0,5716 | 0.57161923 | reports/tables/stats_resampled_ttest.csv |
| 142 | t-тест ROC-AUC: минимальный p_holm в H2 | 0,9525 | 0.9524708 | reports/tables/stats_resampled_ttest.csv |
| 143 | t-тест ROC-AUC, значимых пар после Холма | 0 из 15 | 0 из 15 | reports/logs/stats_manual.log |
| 144 | t-тест PR-AUC, значимых пар после Холма | 0 из 15 | 0 из 15 | reports/logs/stats_manual.log |
| 145 | Bootstrap-выборок на тесте | 5000 | 5000 | reports/logs/stats_manual.log |
| 146 | Bootstrap-ДИ ROC-AUC XGBoost A: нижняя граница | 0,8249 | 0.824907 | reports/tables/stats_bootstrap_ci.csv |
| 147 | Bootstrap-ДИ ROC-AUC XGBoost A: верхняя граница | 0,8677 | 0.867673 | reports/tables/stats_bootstrap_ci.csv |
| 148 | Bootstrap-ДИ ROC-AUC logreg: нижняя граница | 0,8180 | 0.818015 | reports/tables/stats_bootstrap_ci.csv |
| 149 | Bootstrap-ДИ ROC-AUC logreg: верхняя граница | 0,8617 | 0.8617 | reports/tables/stats_bootstrap_ci.csv |
| 150 | Ширина bootstrap-ДИ ROC-AUC | 0,043 | 0.0430 | reports/logs/figures_bw.log |
| 151 | Bootstrap-ДИ прибыли XGBoost A: нижняя граница | 9,51 | 9.510291 | reports/tables/stats_bootstrap_ci.csv |
| 152 | Bootstrap-ДИ прибыли XGBoost A: верхняя граница | 14,30 | 14.300923 | reports/tables/stats_bootstrap_ci.csv |
| 153 | Bootstrap-ДИ прибыли logreg: нижняя граница | 8,16 | 8.161817 | reports/tables/stats_bootstrap_ci.csv |
| 154 | Bootstrap-ДИ прибыли logreg: верхняя граница | 13,17 | 13.166253 | reports/tables/stats_bootstrap_ci.csv |
| 155 | Табл. 3, XGBoost A: ΔROC-AUC | 0,0064 | 0.006416 | reports/tables/stats_bootstrap_diff.csv |
| 156 | Табл. 3, XGBoost A: p_holm ROC-AUC (bootstrap) | 0,1648 | 0.1648 | reports/tables/stats_bootstrap_diff.csv |
| 157 | Табл. 3, XGBoost A: ΔPR-AUC | 0,0391 | 0.039067 | reports/tables/stats_bootstrap_diff.csv |
| 158 | Табл. 3, XGBoost A: p_holm PR-AUC (bootstrap) | 0,0016 | 0.0016 | reports/tables/stats_bootstrap_diff.csv |
| 159 | Табл. 3, XGBoost A: Δприбыли | 1,20 | 1.200731 | reports/tables/stats_bootstrap_diff.csv |
| 160 | Табл. 3, XGBoost A: p_holm прибыли (bootstrap) | 0,0252 | 0.0252 | reports/tables/stats_bootstrap_diff.csv |
| 161 | Табл. 3, XGBoost A: p_holm МакНемара | 0,0006 | 0.00063306 | reports/tables/stats_mcnemar_holm.csv |
| 162 | Табл. 3, XGBoost A: p_holm t-теста (ROC-AUC) | 0,1134 | 0.11337495 | reports/tables/stats_resampled_ttest.csv |
| 163 | Табл. 3, XGBoost B: ΔROC-AUC | 0,0063 | 0.006345 | reports/tables/stats_bootstrap_diff.csv |
| 164 | Табл. 3, XGBoost B: p_holm ROC-AUC (bootstrap) | 0,1460 | 0.146 | reports/tables/stats_bootstrap_diff.csv |
| 165 | Табл. 3, XGBoost B: ΔPR-AUC | 0,0383 | 0.038335 | reports/tables/stats_bootstrap_diff.csv |
| 166 | Табл. 3, XGBoost B: p_holm PR-AUC (bootstrap) | 0,0012 | 0.0012 | reports/tables/stats_bootstrap_diff.csv |
| 167 | Табл. 3, XGBoost B: Δприбыли | 1,24 | 1.237786 | reports/tables/stats_bootstrap_diff.csv |
| 168 | Табл. 3, XGBoost B: p_holm прибыли (bootstrap) | 0,0144 | 0.0144 | reports/tables/stats_bootstrap_diff.csv |
| 169 | Табл. 3, XGBoost B: p_holm МакНемара | 0,0006 | 0.00063306 | reports/tables/stats_mcnemar_holm.csv |
| 170 | Табл. 3, XGBoost B: p_holm t-теста (ROC-AUC) | 0,1433 | 0.14328243 | reports/tables/stats_resampled_ttest.csv |
| 171 | Табл. 3, LightGBM A: ΔROC-AUC | 0,0050 | 0.004984 | reports/tables/stats_bootstrap_diff.csv |
| 172 | Табл. 3, LightGBM A: p_holm ROC-AUC (bootstrap) | 0,1896 | 0.1896 | reports/tables/stats_bootstrap_diff.csv |
| 173 | Табл. 3, LightGBM A: ΔPR-AUC | 0,0395 | 0.039457 | reports/tables/stats_bootstrap_diff.csv |
| 174 | Табл. 3, LightGBM A: p_holm PR-AUC (bootstrap) | 0,0012 | 0.0012 | reports/tables/stats_bootstrap_diff.csv |
| 175 | Табл. 3, LightGBM A: Δприбыли | 1,17 | 1.169397 | reports/tables/stats_bootstrap_diff.csv |
| 176 | Табл. 3, LightGBM A: p_holm прибыли (bootstrap) | 0,0224 | 0.0224 | reports/tables/stats_bootstrap_diff.csv |
| 177 | Табл. 3, LightGBM A: p_holm МакНемара | 0,00004 | 4.346e-05 | reports/tables/stats_mcnemar_holm.csv |
| 178 | Табл. 3, LightGBM A: p_holm t-теста (ROC-AUC) | 0,1478 | 0.1478259 | reports/tables/stats_resampled_ttest.csv |
| 179 | Табл. 3, LightGBM B: ΔROC-AUC | 0,0066 | 0.006577 | reports/tables/stats_bootstrap_diff.csv |
| 180 | Табл. 3, LightGBM B: p_holm ROC-AUC (bootstrap) | 0,1648 | 0.1648 | reports/tables/stats_bootstrap_diff.csv |
| 181 | Табл. 3, LightGBM B: ΔPR-AUC | 0,0342 | 0.034232 | reports/tables/stats_bootstrap_diff.csv |
| 182 | Табл. 3, LightGBM B: p_holm PR-AUC (bootstrap) | 0,0032 | 0.0032 | reports/tables/stats_bootstrap_diff.csv |
| 183 | Табл. 3, LightGBM B: Δприбыли | 1,28 | 1.277913 | reports/tables/stats_bootstrap_diff.csv |
| 184 | Табл. 3, LightGBM B: p_holm прибыли (bootstrap) | 0,0144 | 0.0144 | reports/tables/stats_bootstrap_diff.csv |
| 185 | Табл. 3, LightGBM B: p_holm МакНемара | 0,0117 | 0.01174142 | reports/tables/stats_mcnemar_holm.csv |
| 186 | Табл. 3, LightGBM B: p_holm t-теста (ROC-AUC) | 0,1478 | 0.1478259 | reports/tables/stats_resampled_ttest.csv |
| 187 | Табл. 3, CatBoost A: ΔROC-AUC | 0,0063 | 0.006251 | reports/tables/stats_bootstrap_diff.csv |
| 188 | Табл. 3, CatBoost A: p_holm ROC-AUC (bootstrap) | 0,1296 | 0.1296 | reports/tables/stats_bootstrap_diff.csv |
| 189 | Табл. 3, CatBoost A: ΔPR-AUC | 0,0386 | 0.038638 | reports/tables/stats_bootstrap_diff.csv |
| 190 | Табл. 3, CatBoost A: p_holm PR-AUC (bootstrap) | 0,0012 | 0.0012 | reports/tables/stats_bootstrap_diff.csv |
| 191 | Табл. 3, CatBoost A: Δприбыли | 0,75 | 0.750248 | reports/tables/stats_bootstrap_diff.csv |
| 192 | Табл. 3, CatBoost A: p_holm прибыли (bootstrap) | 0,1720 | 0.172 | reports/tables/stats_bootstrap_diff.csv |
| 193 | Табл. 3, CatBoost A: p_holm МакНемара | 0,0006 | 0.00063306 | reports/tables/stats_mcnemar_holm.csv |
| 194 | Табл. 3, CatBoost A: p_holm t-теста (ROC-AUC) | 0,1478 | 0.1478259 | reports/tables/stats_resampled_ttest.csv |
| 195 | Табл. 3, CatBoost B: ΔROC-AUC | 0,0053 | 0.005282 | reports/tables/stats_bootstrap_diff.csv |
| 196 | Табл. 3, CatBoost B: p_holm ROC-AUC (bootstrap) | 0,1896 | 0.1896 | reports/tables/stats_bootstrap_diff.csv |
| 197 | Табл. 3, CatBoost B: ΔPR-AUC | 0,0394 | 0.039363 | reports/tables/stats_bootstrap_diff.csv |
| 198 | Табл. 3, CatBoost B: p_holm PR-AUC (bootstrap) | 0,0012 | 0.0012 | reports/tables/stats_bootstrap_diff.csv |
| 199 | Табл. 3, CatBoost B: Δприбыли | 0,73 | 0.73484 | reports/tables/stats_bootstrap_diff.csv |
| 200 | Табл. 3, CatBoost B: p_holm прибыли (bootstrap) | 0,1720 | 0.172 | reports/tables/stats_bootstrap_diff.csv |
| 201 | Табл. 3, CatBoost B: p_holm МакНемара | 0,0722 | 0.07223793 | reports/tables/stats_mcnemar_holm.csv |
| 202 | Табл. 3, CatBoost B: p_holm t-теста (ROC-AUC) | 0,1478 | 0.1478259 | reports/tables/stats_resampled_ttest.csv |
| 203 | XGBoost A минус logreg: ДИ ΔROC-AUC, нижняя граница | 0,0003 | 0.000291 | reports/tables/stats_bootstrap_diff.csv |
| 204 | XGBoost A минус logreg: ДИ ΔROC-AUC, верхняя граница | 0,0125 | 0.012516 | reports/tables/stats_bootstrap_diff.csv |
| 205 | XGBoost A минус logreg: p ΔROC-AUC (до Холма) | 0,0412 | 0.0412 | reports/tables/stats_bootstrap_diff.csv |
| 206 | XGBoost A минус logreg: ДИ ΔPR-AUC, нижняя граница | 0,0171 | 0.017122 | reports/tables/stats_bootstrap_diff.csv |
| 207 | XGBoost A минус logreg: ДИ ΔPR-AUC, верхняя граница | 0,0609 | 0.060946 | reports/tables/stats_bootstrap_diff.csv |
| 208 | XGBoost A минус logreg: p ΔPR-AUC (до Холма) | 0,0008 | 0.0008 | reports/tables/stats_bootstrap_diff.csv |
| 209 | XGBoost A минус logreg: ДИ Δприбыли, нижняя граница | 0,32 | 0.319375 | reports/tables/stats_bootstrap_diff.csv |
| 210 | XGBoost A минус logreg: ДИ Δприбыли, верхняя граница | 2,09 | 2.093683 | reports/tables/stats_bootstrap_diff.csv |
| 211 | XGBoost A минус logreg: p Δприбыли (до Холма) | 0,0084 | 0.0084 | reports/tables/stats_bootstrap_diff.csv |
| 212 | Bootstrap: минимальный p_holm ROC-AUC в H1 | 0,1296 | 0.1296 | reports/tables/stats_bootstrap_diff.csv |
| 213 | Bootstrap: максимальный p_holm ROC-AUC в H1 | 0,1896 | 0.1896 | reports/tables/stats_bootstrap_diff.csv |
| 214 | Bootstrap: минимальный p_holm PR-AUC в H1 | 0,0012 | 0.0012 | reports/tables/stats_bootstrap_diff.csv |
| 215 | Bootstrap: максимальный p_holm PR-AUC в H1 | 0,0032 | 0.0032 | reports/tables/stats_bootstrap_diff.csv |
| 216 | Bootstrap: максимальный p_holm прибыли в H1 | 0,1720 | 0.172 | reports/tables/stats_bootstrap_diff.csv |
| 217 | Bootstrap: p_holm ROC-AUC в H2 | 1,0000 | 1.0 | reports/tables/stats_bootstrap_diff.csv |
| 218 | Bootstrap: минимальный p_holm прибыли в H3 | 0,3144 | 0.3144 | reports/tables/stats_bootstrap_diff.csv |
| 219 | Bootstrap: минимальный p ΔROC-AUC в H3 (до Холма) | 0,2292 | 0.2292 | reports/tables/stats_bootstrap_diff.csv |
| 220 | МакНемар: минимальный p_holm H1 | 0,00004 | 4.346e-05 | reports/tables/stats_mcnemar_holm.csv |
| 221 | МакНемар: максимальный p_holm значимых пар H1 | 0,0117 | 0.01174142 | reports/tables/stats_mcnemar_holm.csv |
| 222 | МакНемар: p_holm CatBoost B против logreg | 0,0722 | 0.07223793 | reports/tables/stats_mcnemar_holm.csv |
| 223 | МакНемар: минимальный p_holm H2 | 0,1095 | 0.1094502 | reports/tables/stats_mcnemar_holm.csv |
| 224 | МакНемар: минимальный p_holm H3 | 0,0680 | 0.06798591 | reports/tables/stats_mcnemar_holm.csv |
| 225 | МакНемар: значимых пар бустинг–logreg после Холма | 5 из 6 | 5 пар из 6 | README.md |
| 226 | Табл. 4, XGBoost A: порог при success_rate 0,3 | 0,36 | 0.36 | reports/tables/business_sensitivity.csv |
| 227 | Табл. 4, XGBoost A: прибыль на клиента при success_rate 0,1 | 0,00 | 0.0 | reports/tables/business_sensitivity.csv |
| 228 | Табл. 4, XGBoost A: прибыль на клиента при success_rate 0,2 | 3,55 | 3.5486 | reports/tables/business_sensitivity.csv |
| 229 | Табл. 4, XGBoost A: прибыль на клиента при success_rate 0,3 | 11,92 | 11.9233 | reports/tables/business_sensitivity.csv |
| 230 | Табл. 4, XGBoost A: прибыль на клиента при success_rate 0,4 | 21,36 | 21.3627 | reports/tables/business_sensitivity.csv |
| 231 | Табл. 4, XGBoost A: прибыль на клиента при success_rate 0,5 | 32,47 | 32.4698 | reports/tables/business_sensitivity.csv |
| 232 | Табл. 4, LightGBM B: порог при success_rate 0,3 | 0,32 | 0.32 | reports/tables/business_sensitivity.csv |
| 233 | Табл. 4, LightGBM B: прибыль на клиента при success_rate 0,1 | 0,00 | 0.0 | reports/tables/business_sensitivity.csv |
| 234 | Табл. 4, LightGBM B: прибыль на клиента при success_rate 0,2 | 3,66 | 3.6551 | reports/tables/business_sensitivity.csv |
| 235 | Табл. 4, LightGBM B: прибыль на клиента при success_rate 0,3 | 11,99 | 11.9943 | reports/tables/business_sensitivity.csv |
| 236 | Табл. 4, LightGBM B: прибыль на клиента при success_rate 0,4 | 21,43 | 21.4336 | reports/tables/business_sensitivity.csv |
| 237 | Табл. 4, LightGBM B: прибыль на клиента при success_rate 0,5 | 32,68 | 32.6828 | reports/tables/business_sensitivity.csv |
| 238 | Табл. 4, CatBoost A: порог при success_rate 0,3 | 0,36 | 0.36 | reports/tables/business_sensitivity.csv |
| 239 | Табл. 4, CatBoost A: прибыль на клиента при success_rate 0,1 | 0,00 | 0.0 | reports/tables/business_sensitivity.csv |
| 240 | Табл. 4, CatBoost A: прибыль на клиента при success_rate 0,2 | 3,48 | 3.4776 | reports/tables/business_sensitivity.csv |
| 241 | Табл. 4, CatBoost A: прибыль на клиента при success_rate 0,3 | 11,46 | 11.462 | reports/tables/business_sensitivity.csv |
| 242 | Табл. 4, CatBoost A: прибыль на клиента при success_rate 0,4 | 21,54 | 21.5401 | reports/tables/business_sensitivity.csv |
| 243 | Табл. 4, CatBoost A: прибыль на клиента при success_rate 0,5 | 32,54 | 32.5408 | reports/tables/business_sensitivity.csv |
| 244 | Табл. 4, LogisticRegression A: порог при success_rate 0,3 | 0,32 | 0.32 | reports/tables/business_sensitivity.csv |
| 245 | Табл. 4, LogisticRegression A: прибыль на клиента при success_rate 0,1 | 0,00 | 0.0 | reports/tables/business_sensitivity.csv |
| 246 | Табл. 4, LogisticRegression A: прибыль на клиента при success_rate 0,2 | 3,16 | 3.1583 | reports/tables/business_sensitivity.csv |
| 247 | Табл. 4, LogisticRegression A: прибыль на клиента при success_rate 0,3 | 10,72 | 10.7168 | reports/tables/business_sensitivity.csv |
| 248 | Табл. 4, LogisticRegression A: прибыль на клиента при success_rate 0,4 | 21,15 | 21.1498 | reports/tables/business_sensitivity.csv |
| 249 | Табл. 4, LogisticRegression A: прибыль на клиента при success_rate 0,5 | 33,18 | 33.1796 | reports/tables/business_sensitivity.csv |
| 250 | Табл. 4, Контактировать всех: прибыль на клиента при success_rate 0,1 | -36,73 | -36.7282 | reports/tables/business_sensitivity.csv |
| 251 | Табл. 4, Контактировать всех: прибыль на клиента при success_rate 0,2 | -23,46 | -23.4564 | reports/tables/business_sensitivity.csv |
| 252 | Табл. 4, Контактировать всех: прибыль на клиента при success_rate 0,3 | -10,18 | -10.1845 | reports/tables/business_sensitivity.csv |
| 253 | Табл. 4, Контактировать всех: прибыль на клиента при success_rate 0,4 | 3,09 | 3.0873 | reports/tables/business_sensitivity.csv |
| 254 | Табл. 4, Контактировать всех: прибыль на клиента при success_rate 0,5 | 16,36 | 16.3591 | reports/tables/business_sensitivity.csv |
| 255 | Порог XGBoost A при success_rate 0,1 | 0,89 | 0.89 | reports/tables/business_sensitivity.csv |
| 256 | Порог XGBoost A при success_rate 0,5 | 0,22 | 0.22 | reports/tables/business_sensitivity.csv |
| 257 | Порог logreg при success_rate 0,1 | 0,85 | 0.85 | reports/tables/business_sensitivity.csv |
| 258 | Порог logreg при success_rate 0,5 | 0,17 | 0.17 | reports/tables/business_sensitivity.csv |
| 259 | Контактов XGBoost A при success_rate 0,1 | 2 | 2 | reports/tables/business_sensitivity.csv |
| 260 | Контактов XGBoost A при success_rate 0,5 | 650 | 650 | reports/tables/business_sensitivity.csv |
| 261 | Контактов logreg при success_rate 0,1 | 1 | 1 | reports/tables/business_sensitivity.csv |
| 262 | Контактов logreg при success_rate 0,5 | 745 | 745 | reports/tables/business_sensitivity.csv |
| 263 | SHAP, XGBoost A, признак Contract (ранг 1) | 0,63 | 0.632325 | reports/tables/shap_top_features.csv |
| 264 | SHAP, XGBoost A, признак tenure (ранг 2) | 0,58 | 0.582673 | reports/tables/shap_top_features.csv |
| 265 | SHAP, XGBoost A, признак InternetService (ранг 3) | 0,32 | 0.315893 | reports/tables/shap_top_features.csv |
| 266 | SHAP, XGBoost A, признак OnlineSecurity (ранг 4) | 0,23 | 0.233447 | reports/tables/shap_top_features.csv |
| 267 | SHAP, XGBoost A, признак MonthlyCharges (ранг 5) | 0,22 | 0.221827 | reports/tables/shap_top_features.csv |
| 268 | SHAP, LightGBM A, признак Contract (ранг 1) | 0,66 | 0.659678 | reports/tables/shap_top_features.csv |
| 269 | SHAP, LightGBM A, признак tenure (ранг 2) | 0,50 | 0.502992 | reports/tables/shap_top_features.csv |
| 270 | SHAP, LightGBM A, признак InternetService (ранг 3) | 0,36 | 0.364214 | reports/tables/shap_top_features.csv |
| 271 | SHAP, LightGBM A, признак OnlineSecurity (ранг 4) | 0,24 | 0.235886 | reports/tables/shap_top_features.csv |
| 272 | SHAP, LightGBM A, признак PaperlessBilling (ранг 5) | 0,15 | 0.153002 | reports/tables/shap_top_features.csv |
| 273 | SHAP, CatBoost A, признак Contract (ранг 1) | 0,50 | 0.500602 | reports/tables/shap_top_features.csv |
| 274 | SHAP, CatBoost A, признак InternetService (ранг 2) | 0,44 | 0.442737 | reports/tables/shap_top_features.csv |
| 275 | SHAP, CatBoost A, признак tenure (ранг 3) | 0,42 | 0.416078 | reports/tables/shap_top_features.csv |
| 276 | SHAP, CatBoost A, признак OnlineSecurity (ранг 4) | 0,22 | 0.220069 | reports/tables/shap_top_features.csv |
| 277 | SHAP, CatBoost A, признак PaymentMethod (ранг 5) | 0,20 | 0.199199 | reports/tables/shap_top_features.csv |
| 278 | SHAP, CatBoost B, признак tenure (ранг 1) | 0,57 | 0.570349 | reports/tables/shap_top_features.csv |
| 279 | SHAP, CatBoost B, признак Contract (ранг 2) | 0,56 | 0.560486 | reports/tables/shap_top_features.csv |
| 280 | SHAP, CatBoost B, признак MonthlyCharges (ранг 3) | 0,54 | 0.535184 | reports/tables/shap_top_features.csv |
| 281 | SHAP, CatBoost B, признак OnlineSecurity (ранг 4) | 0,21 | 0.208567 | reports/tables/shap_top_features.csv |
| 282 | SHAP, CatBoost B, признак TechSupport (ранг 5) | 0,19 | 0.189934 | reports/tables/shap_top_features.csv |
| 283 | SHAP, LogisticRegression A, признак MonthlyCharges (ранг 1) | 2,04 | 2.042206 | reports/tables/shap_top_features.csv |
| 284 | SHAP, LogisticRegression A, признак InternetService (ранг 2) | 1,22 | 1.221956 | reports/tables/shap_top_features.csv |
| 285 | SHAP, LogisticRegression A, признак tenure (ранг 3) | 1,17 | 1.165815 | reports/tables/shap_top_features.csv |
| 286 | SHAP, LogisticRegression A, признак Contract (ранг 4) | 0,52 | 0.520261 | reports/tables/shap_top_features.csv |
| 287 | SHAP, LogisticRegression A, признак StreamingMovies (ранг 5) | 0,50 | 0.504027 | reports/tables/shap_top_features.csv |
| 288 | Спирмен между важностями: минимум | 0,56 | 0.5573 | reports/tables/shap_spearman.csv |
| 289 | Спирмен между важностями: максимум | 0,95 | 0.9522 | reports/tables/shap_spearman.csv |
| 290 | Спирмен: доля пар с p < 0,05 | 10 из 10 | 10 из 10 | reports/logs/explain_manual.log |
| 291 | Пересечение топ-5: среднее | 3,5 | 3.5 | reports/logs/explain_manual.log |
| 292 | Доля топ-8 признаков в сумме SHAP, XGBoost A | 82,2 % | 82.2 % | reports/logs/figures_bw.log |
| 293 | Доля топ-8 признаков в сумме SHAP, LightGBM A | 84,2 % | 84.2 % | reports/logs/figures_bw.log |
| 294 | Доля топ-8 признаков в сумме SHAP, CatBoost A | 77,8 % | 77.8 % | reports/logs/figures_bw.log |
| 295 | Доля топ-8 признаков в сумме SHAP, LogisticRegression A | 69,0 % | 69.0 % | reports/logs/figures_bw.log |
| 296 | Время обучения финальных моделей на train, с (максимум) | 46,9 | 46.9 | Readme.md |
| 297 | Время обучения финальных моделей на train, с (минимум) | 0,0 | 0.0 | Readme.md |
| 298 | Время инференса на тесте, с (минимум) | 0,0116 | 0.0116 | Readme.md |
| 299 | Время инференса на тесте, с (максимум) | 0,0406 | 0.0406 | Readme.md |
