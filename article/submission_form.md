# Тексты для формы подачи в журнал «Бизнес-информатика»

## Язык материала

русский

## Название (RU)

Сравнительный анализ алгоритмов градиентного бустинга XGBoost, LightGBM и CatBoost на задаче прогнозирования оттока клиентов: статистическая значимость различий и бизнес-эффект

## Title (EN)

A comparative analysis of gradient boosting algorithms XGBoost, LightGBM, and CatBoost for customer churn prediction: statistical significance of differences and business impact

## Аннотация (RU)

Прогнозирование оттока клиентов определяет адресацию кампаний удержания, но сравнения алгоритмов на табличных данных обычно ограничиваются разницей метрик без статистической проверки и денежной оценки.

Сравнения XGBoost, LightGBM и CatBoost часто выполняются на одном разбиении, без поправки на множественные сравнения и без перевода разницы в прибыль, поэтому остаётся неясным, воспроизводимо ли превосходство одного алгоритма и что оно даёт бизнесу.

Цель работы — сопоставить три реализации градиентного бустинга с логистической регрессией на наборе Telco Customer Churn со статистической проверкой различий и оценкой бизнес-эффекта.

На 7043 наблюдениях (19 признаков, доля оттока 0,2654) выполнены стратифицированное разбиение 80/20, два варианта препроцессинга, тюнинг Optuna, подбор порогов по out-of-fold предсказаниям, повторная 5×5 кросс-валидация, corrected resampled t-test, bootstrap на тесте, точный тест МакНемара с поправкой Холма, SHAP и расчёт прибыли на клиента при сценарных допущениях.

После поправки Холма различия ROC-AUC бустингов с логистической регрессией незначимы (p_holm не ниже 0,1134), как и между алгоритмами; значимы разница PR-AUC (0,6675 против 0,6271, p_holm 0,0016) и прибыли на клиента у XGBoost и LightGBM (11,92 против 10,72 у.е., p_holm 0,0252). Кодирование категориальных признаков на результат не влияет.

Выбор реализации бустинга статистически не обоснован, а эффект определяется порогом и бизнес-сценарием; модели следует сравнивать по PR-AUC и прибыли с доверительными интервалами и поправкой на множественные сравнения.

## Ключевые слова (RU)

прогнозирование оттока клиентов; градиентный бустинг; XGBoost; LightGBM; CatBoost; статистическая значимость; поправка Холма; SHAP; прибыль на клиента; Telco Customer Churn

## Abstract (EN)

Customer churn prediction determines how retention campaigns are targeted, yet comparisons of algorithms on tabular data usually rest on metric differences without statistical testing or monetary evaluation.

Comparisons of XGBoost, LightGBM, and CatBoost are often made on a single split, without correction for multiple comparisons and without translating the difference into profit, so it remains unclear whether the superiority of one algorithm is reproducible and what it gives to the business.

This study compares three gradient boosting implementations with logistic regression on the Telco Customer Churn dataset, testing the statistical significance of differences and evaluating the business effect.

The experiments use 7043 observations (19 features, churn rate 0.2654), a stratified 80/20 split, two preprocessing variants, Optuna tuning, thresholds selected on out-of-fold predictions, repeated 5×5 cross-validation, the corrected resampled t-test, bootstrap on the test set, the exact McNemar test with Holm correction, SHAP, and profit per customer under scenario assumptions.

After Holm correction, ROC-AUC differences between boosting models and logistic regression are not significant (p_holm at least 0.1134), nor are differences among boosting algorithms; PR-AUC (0.6675 versus 0.6271, p_holm 0.0016) and profit per customer for XGBoost and LightGBM (11.92 versus 10.72, p_holm 0.0252) differ significantly. Categorical encoding has no effect on the result.

The choice of a particular boosting implementation is not statistically justified, while the business effect is driven by the threshold and the business scenario; models should be compared by PR-AUC and profit with confidence intervals and correction for multiple comparisons.

## Key words (EN)

customer churn prediction; gradient boosting; XGBoost; LightGBM; CatBoost; statistical significance; Holm correction; SHAP; profit per customer; Telco Customer Churn

## Авторы

| № | ФИО | E-mail | ORCID | Аффилиация | Роль |
| --- | --- | --- | --- | --- | --- |
| 1 | Порубов Александр Витальевич | aleks.prb@mail.ru | 0009-0001-5199-8232 | студент, Институт радиоэлектроники и информационных технологий, ФГАОУ ВО «Уральский федеральный университет имени первого Президента России Б. Н. Ельцина», 620002, г. Екатеринбург, ул. Мира, 19, Россия | корреспондирующий автор |
| 2 | Несмиянова Елена Сергеевна | eroninalena@yandex.ru | 0009-0004-3076-3962 | аспирант, Учебно-научный центр «Информационная безопасность», ФГАОУ ВО «Уральский федеральный университет имени первого Президента России Б. Н. Ельцина», 620002, г. Екатеринбург, ул. Мира, 19, Россия | соавтор |

Английские формы ФИО: Aleksandr V. Porubov, Elena S. Nesmiyanova `[ПРОВЕРИТЬ: транслитерация по ГОСТ 7.79 (система Б) / Scopus-стилю]`.

## Комментарий редактору (сопроводительное письмо)

Уважаемая редакция журнала «Бизнес-информатика»! Направляем рукопись, посвящённую сравнительному анализу трёх реализаций градиентного бустинга (XGBoost, LightGBM, CatBoost) и логистической регрессии на задаче прогнозирования оттока клиентов. Новизна работы состоит в том, что сравнение выполнено по протоколу с предварительно зарегистрированными семействами пар, поправкой Холма на множественные сравнения, bootstrap на отложенной выборке, точным тестом МакНемара и анализом чувствительности прибыли к бизнес-допущениям, а не ограничивается разницей метрик в третьем знаке. Показано, что после поправки на множественные сравнения различия ROC-AUC между бустингами и логистической регрессией статистически незначимы, тогда как PR-AUC и прибыль на клиента различаются значимо, а способ кодирования категориальных признаков на результат не влияет. Тематика рукописи соответствует направлению журнала «анализ данных и интеллектуальные системы в бизнесе»: работа лежит на стыке прикладного машинного обучения, статистической проверки гипотез и оценки экономического эффекта моделей. Числовые результаты воспроизводимы по приложенным артефактам, код и конфигурации доступны в репозитории проекта. Рукопись не была опубликована ранее и не находится на рассмотрении в других изданиях; все авторы ознакомлены с текстом и согласны с его подачей. Просим рассмотреть работу для публикации в журнале «Бизнес-информатика».

## Конфликты интересов и финансирование

Конфликт интересов: не заявлены `[ПОДТВЕРДИТЬ]`.
Финансирование: исследование не имело внешнего финансирования `[ПОДТВЕРДИТЬ]`.
Благодарности: отсутствуют `[ПОДТВЕРДИТЬ]`.

## Данные и код

Набор данных: Telco Customer Churn (Kaggle) — https://www.kaggle.com/datasets/blastchar/telco-customer-churn (дата обращения: 19.12.2026) `[ПРОВЕРИТЬ: год публикации набора и точный URL]`.
Код и артефакты: churn-boosting-benchmark — `[ССЫЛКА НА РЕПОЗИТОРИЙ — ПРОВЕРИТЬ: публичный ли репозиторий и как его указывать]`; в blind-версии вместо ссылки стоит заглушка «[ссылка на репозиторий скрыта для рецензирования]».

## Технические параметры рукописи

- Объём основного текста: 29 718 знаков с пробелами («Введение» — «Заключение», без таблиц и подписей); с подписями рисунков и таблиц — 30 796 знаков; весь документ — 52 342 знака.
- Таблиц: 4. Рисунков: 5. Источников: 35. Формул OMML: 2.
- Файлы: `article/manuscript_full.docx` (полная версия), `article/manuscript_blind.docx` (для двойного слепого рецензирования), рисунки — `article/figures/`.

## Открытые вопросы к автору

См. список открытых вопросов в итоговом отчёте задачи: `[ПРОВЕРИТЬ]`-метки в рукописи и файлах статьи (ссылка на репозиторий, год и URL набора данных, транслитерация ФИО, страницы двух источников), заглушки `[НУЖЕН РУССКОЯЗЫЧНЫЙ ИСТОЧНИК]`, подтверждение конфликта интересов, финансирования и благодарностей.
