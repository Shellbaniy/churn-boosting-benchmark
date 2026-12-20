# ЗАДАЧА: подготовить пакет для подачи статьи в журнал «Бизнес-информатика» (НИУ ВШЭ)

Ты работаешь в репозитории `churn-boosting-benchmark`. Твоя цель: написать научную статью на русском языке по результатам этого репозитория и собрать всё для подачи в журнал «Бизнес-информатика» (ВАК, Scopus, WoS ESCI). Статья должна пройти формальную проверку редакции и двойное слепое рецензирование.

## 0. Правила работы (критично)

1. **Единственный источник чисел** — файлы `reports/tables/*.csv`, `*.json`, `reports/logs/*`, `Readme.md` и код в `src/`. Перед использованием любого числа открой файл и сверь. Ничего не округляй иначе, чем в источнике, и не вычисляй «на глаз».
2. **Ничего не выдумывать**: ни чисел, ни источников, ни DOI, ни страниц. Если не уверен в библиографических данных, помечай `[ПРОВЕРИТЬ]` и выноси в отдельный список вопросов ко мне.
3. **Не писать неподтверждённых выводов.** Формулировки по статистике: «нет статистически значимых различий» и «различия не обнаружены», а не «алгоритмы одинаковы». ROC-AUC бустингов против logreg после поправки Холма незначим; PR-AUC значим; это нужно передать точно.
4. Бизнес-параметры (`configs/business.yaml`: стоимость предложения 50, CLV 500, успех удержания 0.3) — **сценарные допущения**, не факты. Везде так и называть, обязательно показать чувствительность (`business_sensitivity.csv`).
5. В статье один датасет (Telco Customer Churn). Обобщаемость честно вынести в «Ограничения»; не утверждать универсальность выводов.
6. Тюнинг и сравнение шли на одних данных, nested CV не делали: это ограничение, оно должно быть в статье.
7. Работай поэтапно, после каждого этапа коротко отчитывайся: что сделано, какие файлы созданы, что требует моей проверки.

## 1. Метаданные

- **Язык материала:** русский (журнал публикует обе версии, поэтому нужен и английский блок).
- **Название (RU):** «Сравнительный анализ алгоритмов градиентного бустинга XGBoost, LightGBM и CatBoost на задаче прогнозирования оттока клиентов: статистическая значимость различий и бизнес-эффект»
- **Title (EN):** подготовь точный перевод.
- **Авторы:**
  1. Порубов Александр Витальевич — студент, Институт радиоэлектроники и информационных технологий, ФГАОУ ВО «Уральский федеральный университет имени первого Президента России Б. Н. Ельцина», 620002, г. Екатеринбург, ул. Мира, 19, Россия. ORCID: 0009-0001-5199-8232. E-mail: aleks.prb@mail.ru (корреспондирующий автор).
  2. Несмиянова Елена Сергеевна — аспирант, Учебно-научный центр «Информационная безопасность», ФГАОУ ВО «Уральский федеральный университет имени первого Президента России Б. Н. Ельцина», 620002, г. Екатеринбург, ул. Мира, 19, Россия. ORCID: 0009-0004-3076-3962. E-mail: eroninalena@yandex.ru.
- Английские формы ФИО и аффилиаций: Aleksandr V. Porubov, Elena S. Nesmiyanova; Ural Federal University named after the first President of Russia B.N. Yeltsin, 19, Mira Street, Ekaterinburg 620002, Russia. Уточни транслитерацию по ГОСТ 7.79 (система Б) / Scopus-стилю и пометь `[ПРОВЕРИТЬ]`.
- Ученых степеней и званий у авторов нет, в подробных сведениях укажи только должность/статус.

## 2. Требования журнала (соблюдать буквально)

**Оформление .docx:** Times New Roman 12 пт, интервал 1,5, выравнивание по ширине; поля: левое 2,5 см, верхнее/нижнее/правое по 1,5 см; номера страниц вверху по центру. Объём 25–30 тыс. знаков с пробелами (включая рисунки/таблицы по тексту не считай, список литературы можно не включать в подсчёт, но проверь итог скриптом и сообщи цифру).

**Структура:** Название; авторы и аффилиации (инициалы и фамилии, полные названия организаций с адресом и индексом, e-mail); Аннотация; Ключевые слова; Введение (не нумеруется); содержательные разделы (нумеруются: 1. Методы, 2. Результаты, 3. Дискуссия; подразделы 1.1, 1.2 …); Заключение (не нумеруется, не более 10% текста); Литература; подробные сведения об авторах; затем **англоязычный блок**: Title, Authors and affiliations, Abstract, Key words, References, Author details.

**Аннотация (RU и EN), 150–250 слов, структурированная по абзацам/блокам:** (1) значимость области, 1–2 предложения; (2) пробел в знании; (3) цель; (4) методология, источники данных и характер обработки (без общенаучных методов); (5) основные результаты кратко и точно, с числами; (6) вклад/рекомендации. Не повторять название, без вводных фраз («авторы рассматривают…»), без общих слов.

**Ключевые слова:** 6–10, через точку с запятой, RU и EN.

**Введение:** вводная часть (актуальность, 1–3 абзаца); краткий обзор литературы с указанием пробела (споры «бустинг vs logreg» на табличных данных; сравнения XGBoost/LightGBM/CatBoost, часто без статистических тестов и без бизнес-метрики); цель (и исследовательские вопросы/гипотезы).

**Методы (IMRAD):** данные (Telco, 7043 строки, 19 признаков, доля оттока 0.2654, split 80/20, seed 42; обработка TotalCharges и дубликатов); препроцессинг (вариант A: label/OHE, вариант B: native categorical); модели (3 бустинга + logreg + dummy); тюнинг Optuna (13 study по 100 trials); пороги из OOF; метрики (ROC-AUC, PR-AUC, Brier, прибыль на клиента); статистика (RepeatedStratifiedKFold 5×5, corrected resampled t-test Наду–Бенжио, bootstrap на тесте, McNemar exact, поправка Холма по трём семействам); SHAP; бизнес-модель. Формулы (прибыль на клиента) в MS Equation/OMML.

**Результаты:** только что получено, без интерпретации. Таблицы и рисунки.

**Дискуссия:** интерпретация, сопоставление с литературой, ответ на вопросы из Введения, **перевод разницы ROC-AUC в деньги** (на примере tuned-бустинг vs tuned logreg: ΔROC-AUC +0.0064 незначима после Холма, но Δприбыли и ΔPR-AUC значимы; взять числа из CSV и чувствительность к success_rate), практический вывод, ограничения (раздел 6 `Readme.md`, все пункты).

**Заключение:** итоги по вопросам Введения, значимость, направления (nested CV, другие датасеты, реальные бизнес-параметры).

**Рисунки и таблицы:** сквозная нумерация; ссылка в тексте обязательна и стоит **до** объекта; подписи под рисунками, над таблицами. Выбери **не более 4 таблиц и 5 рисунков** (рекомендация: Табл. 1 данные/конфигурации, Табл. 2 метрики на тесте, Табл. 3 статистические тесты, Табл. 4 прибыль и чувствительность; Рис.: ROC/PR или доверительные интервалы, прибыль по порогу, SHAP-важности, чувствительность). Рисунки бери из `reports/figures/`; если нужны новые, строй скриптом из CSV (matplotlib), читаемые в чёрно-белой печати (разные штриховки/маркеры, шрифт ≥ 9 пт), PNG 300 dpi. Сохраняй также отдельными файлами в `article/figures/`.

**Литература:** не менее 25 источников; **нумерация по порядку первого цитирования** в тексте; в тексте `[2]`, `[4; 5]`, `[7–10]`; каждый источник процитирован хотя бы раз. Русскоязычная версия: ГОСТ (иностранные источники на языке оригинала без сокращений). Английский блок: стиль Scopus из рекомендаций, т.е. `Authors (Year) Title. Journal, vol. X, no Y, pp. A–B.`; для русскоязычных источников транслитерация + `(in Russian)`. Репозиторий и датасет оформляй как электронные ресурсы с датой обращения (19.12.2026 или фактическая).

Стартовый список (проверь реквизиты; всё, в чём не уверен, помечай `[ПРОВЕРИТЬ]`; добавь недостающие реальные работы до 25–35, в том числе 2–4 русскоязычные по оттоку/бустингу, найденные и подтверждённые, если есть доступ в сеть; если доступа нет, оставь место с пометкой `[НУЖЕН РУССКОЯЗЫЧНЫЙ ИСТОЧНИК]`):
- Chen T., Guestrin C. (2016) XGBoost: A scalable tree boosting system. Proc. 22nd ACM SIGKDD, pp. 785–794.
- Ke G. et al. (2017) LightGBM: A highly efficient gradient boosting decision tree. NIPS 30, pp. 3146–3154.
- Prokhorenkova L. et al. (2018) CatBoost: unbiased boosting with categorical features. NeurIPS 31, pp. 6638–6648.
- Dorogush A.V., Ershov V., Gulin A. (2018) CatBoost: gradient boosting with categorical features support. arXiv:1810.11363.
- Friedman J.H. (2001) Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), pp. 1189–1232.
- Bentéjac C., Csörgő A., Martínez-Muñoz G. (2021) A comparative analysis of gradient boosting algorithms. Artificial Intelligence Review, 54, pp. 1937–1967.
- Grinsztajn L., Oyallon E., Varoquaux G. (2022) Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS Datasets and Benchmarks.
- Shwartz-Ziv R., Armon A. (2022) Tabular data: Deep learning is not all you need. Information Fusion, 81, pp. 84–90.
- Lessmann S. et al. (2015) Benchmarking state-of-the-art classification algorithms for credit scoring. EJOR, 247(1), pp. 124–136.
- Vafeiadis T. et al. (2015) A comparison of machine learning techniques for customer churn prediction. Simulation Modelling Practice and Theory, 55, pp. 1–9.
- Verbeke W. et al. (2012) New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. EJOR, 218(1), pp. 211–229.
- Verbraken T., Verbeke W., Baesens B. (2013) A novel profit maximizing metric for measuring classification performance of customer churn prediction models. IEEE TKDE, 25(5), pp. 961–973.
- Demšar J. (2006) Statistical comparisons of classifiers over multiple data sets. JMLR, 7, pp. 1–30.
- Dietterich T.G. (1998) Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation, 10(7), pp. 1895–1923.
- Nadeau C., Bengio Y. (2003) Inference for the generalization error. Machine Learning, 52(3), pp. 239–281.
- Bouckaert R.R., Frank E. (2004) Evaluating the replicability of significance tests for comparing learning algorithms. PAKDD 2004, LNAI 3056, pp. 3–12.
- Holm S. (1979) A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), pp. 65–70.
- McNemar Q. (1947) Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), pp. 153–157.
- Efron B. (1979) Bootstrap methods: Another look at the jackknife. Annals of Statistics, 7(1), pp. 1–26.
- Efron B., Tibshirani R.J. (1993) An introduction to the bootstrap. New York: Chapman & Hall.
- Saito T., Rehmsmeier M. (2015) The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE, 10(3), e0118432.
- Brier G.W. (1950) Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), pp. 1–3.
- Cawley G.C., Talbot N.L.C. (2010) On over-fitting in model selection and subsequent selection bias in performance evaluation. JMLR, 11, pp. 2079–2107.
- Varma S., Simon R. (2006) Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics, 7, 91.
- Akiba T. et al. (2019) Optuna: A next-generation hyperparameter optimization framework. Proc. 25th ACM SIGKDD, pp. 2623–2631.
- Lundberg S.M., Lee S.-I. (2017) A unified approach to interpreting model predictions. NIPS 30, pp. 4765–4774.
- Lundberg S.M. et al. (2020) From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, pp. 56–67.
- Pedregosa F. et al. (2011) Scikit-learn: Machine learning in Python. JMLR, 12, pp. 2825–2830.
- Telco Customer Churn (Kaggle, blastchar/telco-customer-churn): электронный ресурс, дата обращения указать.

## 3. Двойное слепое рецензирование

Подготовь **два варианта** рукописи:
- `article/manuscript_full.docx` — по требованиям журнала, с авторами, аффилиациями, ORCID и англоязычным блоком;
- `article/manuscript_blind.docx` — без имён, аффилиаций, e-mail, ORCID, благодарностей и ссылок на личные репозитории/аккаунты; вместо ссылки на репозиторий писать «[ссылка на репозиторий скрыта для рецензирования]». Самоцитирований нет, проверь тексты.

Если ссылка на репозиторий нужна, спроси меня, публичный ли он и как его указывать.

## 4. Конкретный порядок действий

1. Прочитай `Readme.md`, все CSV в `reports/tables/`, `configs/*.yaml`, `src/` (достаточно сигнатур и ключевой логики), логи. Составь `article/facts.md`: таблица «число → значение → файл-источник». Дальше все числа берутся только оттуда.
2. Составь план статьи по разделам с бюджетом знаков; согласуй со мной одной сводкой.
3. Напиши текст разделов в `article/sections/*.md` (рус.), затем аннотации и ключевые слова RU/EN.
4. Построй/подбери рисунки и таблицы; проставь ссылки в тексте до объектов.
5. Собери библиографию (RU ГОСТ и EN Scopus-стиль): проверь, что порядок = порядку первого цитирования и нет «висящих» источников.
6. Собери два `.docx` (python-docx или docx-js; формулы OMML), применив форматирование из п.2.
7. Автопроверки скриптом и отчёт: число знаков с пробелами; шрифт/интервал/поля; все `[n]` существуют в списке и наоборот; каждый рисунок/таблица упомянуты до размещения; в Результатах нет интерпретационных оборотов («это говорит о…», «следовательно»); аннотации 150–250 слов; 6–10 ключевых слов; все числа сверены с `facts.md`; в blind-версии нет ФИО/e-mail/ORCID/УрФУ.
8. Подготовь `article/submission_form.md` с текстами для полей формы подачи: язык = русский, заголовок, аннотация, ключевые слова, список авторов с метаданными (ФИО, e-mail, ORCID, аффилиация, корреспондирующий), комментарий редактору (сопроводительное письмо на 5–7 предложений: новизна, соответствие тематике «анализ данных и интеллектуальные системы в бизнесе», подтверждение оригинальности и отсутствия параллельной подачи), раздел о конфликтах интересов и финансировании (по умолчанию «не заявлены» — пометь `[ПОДТВЕРДИТЬ]`).
9. В конце выдай список **открытых вопросов ко мне**: что помечено `[ПРОВЕРИТЬ]`, что нужно решить (ссылка на репозиторий, финансирование, благодарности, формат ссылок на данные).

## 5. Стиль текста

Научно-деловой русский, без воды и канцелярита; термины при первом использовании расшифровывать (ROC-AUC, PR-AUC, OOF, SHAP и т.д.); короткие предложения; не использовать «мы доказали» там, где нет доказательства. Первое лицо множественного числа допустимо («в работе рассматривается», «получено»). Не копируй формулировки из источников (плагиат); цитируй идеи со ссылкой.

## 6. Итоговые файлы

`article/manuscript_full.docx`, `article/manuscript_blind.docx`, `article/figures/*`, `article/facts.md`, `article/submission_form.md`, `article/checks_report.md`.
