"""Автопроверки рукописей статьи → article/checks_report.md.

Проверяется: объём в знаках с пробелами, форматирование (шрифт, интервал, поля, номера
страниц), структура и английский блок, ссылки [n] и порядок первого цитирования,
упоминание рисунков и таблиц до размещения, отсутствие интерпретаций в разделе
«Результаты», объём аннотаций и число ключевых слов, сверка чисел с article/facts.md,
отсутствие идентифицирующих сведений в blind-версии, наличие OMML-формул.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from lxml import etree

from src.article_facts import build_facts
from src.article_refs import REFERENCES

ARTICLE_DIR = Path("article")
FACTS_PATH = ARTICLE_DIR / "facts.md"
REPORT_PATH = ARTICLE_DIR / "checks_report.md"
FULL_PATH = ARTICLE_DIR / "manuscript_full.docx"
BLIND_PATH = ARTICLE_DIR / "manuscript_blind.docx"
SECTIONS_DIR = ARTICLE_DIR / "sections"
ABSTRACT_RU_PATH = SECTIONS_DIR / "00_abstract_ru.md"
ABSTRACT_EN_PATH = SECTIONS_DIR / "00_abstract_en.md"
KEYWORDS_RU_PATH = SECTIONS_DIR / "00_keywords_ru.md"
KEYWORDS_EN_PATH = SECTIONS_DIR / "00_keywords_en.md"
FIGURE_STEMS: tuple[str, ...] = (
    "fig1_roc_auc_ci",
    "fig2_pr_curves",
    "fig3_profit_vs_threshold",
    "fig4_profit_sensitivity",
    "fig5_shap_importance",
)
FIGURES_DIR = ARTICLE_DIR / "figures"
BODY_START = "Введение"
BODY_END = "Литература"
REFERENCES_COUNT = len(REFERENCES)
FIGURE_COUNT = 5
TABLE_COUNT = 4
ABSTRACT_WORDS = (150, 250)
KEYWORDS_RANGE = (6, 10)
BODY_CHARS_RANGE = (25000, 30000)
RESULTS_HEADING = "2. Результаты"
DISCUSSION_HEADING = "3. Дискуссия"
BANNED_IN_RESULTS: tuple[str, ...] = (
    "это говорит о",
    "говорит о том",
    "свидетельствует",
    "следовательно",
    "таким образом",
    "потому что",
    "объясняется",
    "позволяет заключить",
    "демонстрирует превосходство",
    "означает, что",
    "иными словами",
    "это означает",
)
BLIND_FORBIDDEN: tuple[str, ...] = (
    "Порубов",
    "Несмиянов",
    "Porubov",
    "Nesmiyanova",
    "Уральск",
    "Ural",
    "@",
    "ORCID",
    "github",
    "0009-",
    "УрФУ",
    "Екатеринбург",
    "Ekaterinburg",
    "mail.ru",
    "yandex",
    "ССЫЛКА НА РЕПОЗИТОРИЙ",
    "REPOSITORY LINK",
)
PLACEHOLDER_PREFIXES: tuple[str, ...] = ("[ПРОВЕРИТЬ", "[CHECK", "[НУЖЕН", "[RUSSIAN", "[REPOSITORY")
FULL_FORBIDDEN_PLACEHOLDERS: tuple[str, ...] = ("[ССЫЛКА НА РЕПОЗИТОРИЙ",)
FORBIDDEN_PHRASES: tuple[str, ...] = ("контрастное кодирование", "зарегистрирован", "не влияет")
BLIND_REQUIRED: tuple[str, ...] = ("скрыта для рецензирования", "hidden for double-blind review")
FULL_REQUIRED: tuple[str, ...] = (
    "Порубов Александр Витальевич",
    "Несмиянова Елена Сергеевна",
    "0009-0001-5199-8232",
    "0009-0004-3076-3962",
    "aleks.prb@mail.ru",
    "eroninalena@yandex.ru",
    "Сведения об авторах",
    "Author details",
    "Key words",
    "References",
    "Abstract",
    "Литература",
)
CITATION_RE = re.compile(r"\[(\d+(?:\s*[;–-]\s*\d+)*)\]")
MENTION_RE = re.compile(r"(?:рисун(?:ок|ке|ка)|таблиц(?:а|е|у))\s+(\d+)", re.IGNORECASE)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def document_text(document: Document) -> str:
    """Весь текст документа: абзацы и ячейки таблиц."""
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def ordered_paragraphs(document: Document) -> list[str]:
    """Тексты абзацев в порядке тела документа (без ячеек таблиц)."""
    texts: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            texts.append(Paragraph(child, document).text)
    return texts


def normalize(text: str) -> str:
    """Нормализация для сверки чисел: минус, пробелы в разрядах, узкие пробелы."""
    text = text.replace("−", "-").replace("\u2212", "-").replace("\u00a0", " ").replace("\u202f", " ")
    return text


def numbers_in(text: str) -> list[float]:
    """Числа из строки в статье и источнике (запятая как десятичный разделитель)."""
    cleaned = normalize(text).replace(" ", "")
    found: list[float] = []
    for token in re.findall(r"-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", cleaned):
        token = token.replace(",", ".")
        try:
            found.append(float(token))
        except ValueError:
            continue
    return found


def display_to_float(text: str) -> float | None:
    """Переводит значение статьи в число: '16 800' -> 16800.0, '0,8474' -> 0.8474."""
    cleaned = normalize(text).replace(" %", "").strip()
    if cleaned.startswith("[") or " из " in cleaned or "–" in cleaned or cleaned.count(" ") > 1:
        return None
    cleaned = cleaned.replace(" ", "").replace(",", ".")
    match = re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", cleaned)
    return float(match.group(0)) if match else None


def word_count(text: str) -> int:
    return len([word for word in re.split(r"\s+", text.strip()) if word])


def expand_citation(spec: str) -> list[int]:
    numbers: list[int] = []
    for part in spec.split(";"):
        part = part.strip()
        if "–" in part or "-" in part:
            bounds = re.split(r"[–-]", part)
            numbers.extend(range(int(bounds[0]), int(bounds[1]) + 1))
        elif part:
            numbers.append(int(part))
    return numbers


def section_texts(paragraphs: list[str], start: str, end: str) -> list[str]:
    return paragraphs[paragraphs.index(start) + 1 : paragraphs.index(end)]


def numeric_value(text: str) -> tuple[float, int] | None:
    """Число из строки и число знаков после запятой; проценты приводятся к доле."""
    cleaned = normalize(text).strip()
    has_percent = "%" in cleaned
    cleaned = cleaned.replace("%", "").strip().replace(" ", "").replace(",", ".")
    match = re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", cleaned)
    if not match:
        return None
    value = float(match.group(0))
    decimals = len(match.group(0).split(".")[1]) if "." in match.group(0) else 0
    return (value / 100.0 if has_percent else value, decimals)


def check_files() -> Check:
    expected = [FULL_PATH, BLIND_PATH, FACTS_PATH]
    expected += [FIGURES_DIR / f"{stem}.{ext}" for stem in FIGURE_STEMS for ext in ("png", "tiff")]
    missing = [str(path) for path in expected if not path.exists() or path.stat().st_size == 0]
    detail = "все файлы на месте" if not missing else f"нет файлов: {missing}"
    return Check("Итоговые файлы статьи", not missing, detail)


def check_volume(document: Document) -> tuple[Check, dict[str, int]]:
    paragraphs = ordered_paragraphs(document)
    body_range = section_texts(paragraphs, BODY_START, BODY_END)
    body = [p for p in body_range if p.strip() and not p.startswith(("Рисунок ", "Таблица "))]
    chars_body = sum(len(p) for p in body)
    chars_with_captions = sum(len(p) for p in body_range if p.strip())
    chars_total = len(document_text(document))
    ru_abstract = " ".join(part for part in ABSTRACT_RU_PATH.read_text(encoding="utf-8").split("\n\n") if part.strip())
    stats = {
        "chars_body": chars_body,
        "chars_with_captions": chars_with_captions,
        "chars_total": chars_total,
        "abstract_ru_words": word_count(ru_abstract),
        "abstract_ru_chars": len(ru_abstract),
    }
    ok = BODY_CHARS_RANGE[0] <= chars_body <= BODY_CHARS_RANGE[1]
    detail = (
        f"«{BODY_START}»–«Заключение»: {chars_body} знаков с пробелами "
        f"(заголовки включены, таблицы и подписи исключены); с подписями: {chars_with_captions}; "
        f"весь документ: {chars_total}; аннотация RU: {stats['abstract_ru_words']} слов, {stats['abstract_ru_chars']} знаков"
    )
    return Check(f"Объём основного текста {BODY_CHARS_RANGE[0]}–{BODY_CHARS_RANGE[1]} знаков", ok, detail), stats


def check_format(document: Document) -> list[Check]:
    checks: list[Check] = []
    section = document.sections[0]
    margins = (
        round(section.left_margin.cm, 2),
        round(section.top_margin.cm, 2),
        round(section.bottom_margin.cm, 2),
        round(section.right_margin.cm, 2),
    )
    checks.append(
        Check("Поля: левое 2,5 см, остальные 1,5 см", margins == (2.5, 1.5, 1.5, 1.5), f"фактические поля: {margins}")
    )
    header_xml = section.header.paragraphs[0]._p.xml
    ok_header = "PAGE" in header_xml and section.header.paragraphs[0].alignment == WD_ALIGN_PARAGRAPH.CENTER
    checks.append(Check("Номер страницы вверху по центру (поле PAGE)", ok_header, "колонтитул содержит поле PAGE"))

    normal = document.styles["Normal"]
    ok_normal = (
        normal.font.name == "Times New Roman"
        and normal.font.size is not None
        and normal.font.size.pt == 12
        and abs(float(normal.paragraph_format.line_spacing) - 1.5) < 1e-6
    )
    checks.append(
        Check(
            "Базовый стиль: Times New Roman 12 пт, интервал 1,5",
            ok_normal,
            f"шрифт {normal.font.name}, кегль {normal.font.size.pt if normal.font.size else None}, "
            f"интервал {normal.paragraph_format.line_spacing}",
        )
    )

    paragraphs = list(document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    bad_font: list[str] = []
    bad_size: list[str] = []
    for paragraph in paragraphs:
        for run in paragraph.runs:
            if not run.text.strip():
                continue
            if run.font.name != "Times New Roman":
                bad_font.append(run.text[:40])
            if run.font.size is None or run.font.size.pt != 12:
                bad_size.append(f"{run.text[:40]} ({run.font.size.pt if run.font.size else None})")
    checks.append(
        Check("Все фрагменты текста набраны Times New Roman", not bad_font, f"нарушений: {len(bad_font)} {bad_font[:3]}")
    )
    checks.append(
        Check("Кегль 12 пт для всего текста, включая заголовок", not bad_size, f"нарушений: {len(bad_size)} {bad_size[:3]}")
    )

    ordered = ordered_paragraphs(document)
    body = {
        text
        for text in section_texts(ordered, BODY_START, BODY_END)
        if text.strip() and not text.startswith(("Рисунок ", "Таблица "))
    }
    spacing_bad: list[str] = []
    justify = 0
    body_paragraphs = 0
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text or text not in body:
            continue
        if paragraph.runs and paragraph.runs[0].bold:
            continue
        body_paragraphs += 1
        if paragraph.paragraph_format.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY:
            justify += 1
        spacing = paragraph.paragraph_format.line_spacing
        if spacing is not None and abs(float(spacing) - 1.5) > 1e-6:
            spacing_bad.append(text[:40])
    checks.append(
        Check(
            "Основной текст: интервал 1,5 и выравнивание по ширине",
            not spacing_bad and justify >= 0.9 * max(1, body_paragraphs),
            f"абзацев основного текста: {body_paragraphs}, по ширине: {justify}, нарушений интервала: {len(spacing_bad)}",
        )
    )
    return checks


def check_structure(document: Document, blind: bool) -> list[Check]:
    texts = [paragraph.text.strip() for paragraph in document.paragraphs]
    joined = "\n".join(texts)
    required = (
        "Аннотация", "Ключевые слова", "Введение", "1. Методы", "2. Результаты",
        "3. Дискуссия", "Заключение", "Литература",
    )
    en_required = ("Abstract", "Key words", "References")
    missing = [
        item
        for item in required + en_required
        if item not in texts and not any(text.startswith(item) for text in texts)
    ]
    subsections = [text for text in texts if re.match(r"^[123]\.\d\.\s", text)]
    checks = [
        Check(
            "Структура разделов и англоязычный блок",
            not missing,
            f"нет заголовков: {missing}" if missing else f"подразделов: {len(subsections)}",
        ),
        Check("Подразделы пронумерованы (1.1 … 3.5)", len(subsections) == 16, f"найдено подразделов: {len(subsections)}"),
    ]
    if blind:
        leaked = [
            item for item in ("Сведения об авторах", "Author details", "Порубов", "Aleksandr V. Porubov") if item in joined
        ]
        checks.append(
            Check("В blind-версии нет блока авторов", not leaked, f"найдено: {leaked}" if leaked else "блоки авторов отсутствуют")
        )
    else:
        missing_full = [item for item in ("Сведения об авторах", "Author details") if item not in texts]
        checks.append(
            Check("В полной версии есть сведения об авторах (RU и EN)", not missing_full, f"нет: {missing_full}" if missing_full else "блоки на месте")
        )
    return checks


def check_citations(document: Document) -> list[Check]:
    paragraphs = ordered_paragraphs(document)
    body = "\n".join(section_texts(paragraphs, BODY_START, BODY_END))
    seen: list[int] = []
    for match in CITATION_RE.finditer(body):
        for number in expand_citation(match.group(1)):
            if number not in seen:
                seen.append(number)
    expected_order = list(range(1, REFERENCES_COUNT + 1))
    mismatches = [item for item in zip(seen, expected_order) if item[0] != item[1]][:3]
    citation_check = Check(
        "Ссылки [n]: нумерация по порядку первого цитирования, все источники процитированы",
        seen == expected_order,
        f"уникальных номеров в тексте: {len(seen)}, максимум: {max(seen) if seen else 0}, "
        f"ожидалось 1–{REFERENCES_COUNT}; первые расхождения: {mismatches}",
    )
    entries: list[int] = []
    after = paragraphs[paragraphs.index(BODY_END) + 1 :]
    for text in after:
        match = re.match(r"^(\d+)\.\s", text.strip())
        if match:
            entries.append(int(match.group(1)))
        elif entries:
            break
    list_check = Check(
        "Список литературы: нумерация 1…N без пропусков и висящих источников",
        entries == expected_order,
        f"записей в списке: {len(entries)}, ожидалось {REFERENCES_COUNT}",
    )
    return [citation_check, list_check]


def check_objects(document: Document) -> list[Check]:
    paragraphs = ordered_paragraphs(document)
    checks: list[Check] = []
    for title, pattern_caption, pattern_mention, expected in (
        ("рисунков", r"^Рисунок (\d+)\. ", r"[Рр]исун(?:ок|ке|ка)\s+(\d+)\b", FIGURE_COUNT),
        ("таблиц", r"^Таблица (\d+)\. ", r"[Тт]аблиц(?:а|е|у)\s+(\d+)\b", TABLE_COUNT),
    ):
        captions: dict[int, int] = {}
        for index, text in enumerate(paragraphs):
            match = re.match(pattern_caption, text.strip())
            if match:
                captions[int(match.group(1))] = index
        numbers_ok = sorted(captions) == list(range(1, expected + 1))
        problems: list[str] = []
        for number, caption_index in captions.items():
            mention_index = None
            for index, text in enumerate(paragraphs):
                stripped = text.strip()
                if re.match(pattern_caption, stripped):
                    continue
                for mention in re.finditer(pattern_mention, stripped):
                    if int(mention.group(1)) == number:
                        mention_index = index
                        break
                if mention_index is not None:
                    break
            if mention_index is None:
                problems.append(f"нет ссылки на {title[:-2]} {number}")
            elif mention_index > caption_index:
                problems.append(f"ссылка на {title[:-2]} {number} после объекта")
        detail = (
            f"найдено {len(captions)} из {expected}; проблемы: {problems}"
            if problems or not numbers_ok
            else f"{expected} объектов, ссылки стоят до объектов"
        )
        checks.append(Check(f"Упоминания {title} до размещения, сквозная нумерация", numbers_ok and not problems, detail))
    return checks


def check_results_style(document: Document) -> Check:
    paragraphs = ordered_paragraphs(document)
    results = "\n".join(section_texts(paragraphs, RESULTS_HEADING, DISCUSSION_HEADING)).lower()
    found = [phrase for phrase in BANNED_IN_RESULTS if phrase in results]
    return Check(
        "В разделе «Результаты» нет интерпретационных оборотов",
        not found,
        f"найдены обороты: {found}" if found else f"проверено {len(BANNED_IN_RESULTS)} оборотов, совпадений нет",
    )


def check_abstracts() -> list[Check]:
    checks: list[Check] = []
    for name, path in (("RU", ABSTRACT_RU_PATH), ("EN", ABSTRACT_EN_PATH)):
        text = " ".join(part for part in path.read_text(encoding="utf-8").split("\n\n") if part.strip())
        words = word_count(text)
        checks.append(
            Check(
                f"Аннотация {name}: {ABSTRACT_WORDS[0]}–{ABSTRACT_WORDS[1]} слов",
                ABSTRACT_WORDS[0] <= words <= ABSTRACT_WORDS[1],
                f"слов: {words}, знаков: {len(text)}",
            )
        )
    for name, path in (("RU", KEYWORDS_RU_PATH), ("EN", KEYWORDS_EN_PATH)):
        keywords = [item.strip() for item in path.read_text(encoding="utf-8").strip().strip(".").split(";") if item.strip()]
        checks.append(
            Check(
                f"Ключевые слова {name}: {KEYWORDS_RANGE[0]}–{KEYWORDS_RANGE[1]} через точку с запятой",
                KEYWORDS_RANGE[0] <= len(keywords) <= KEYWORDS_RANGE[1],
                f"ключевых слов: {len(keywords)}",
            )
        )
    return checks


def check_facts(document: Document) -> Check:
    text = normalize(document_text(document))
    facts = build_facts()
    problems: list[str] = []
    cache: dict[str, str] = {}
    for item in facts:
        path = Path(item.source_file)
        if not path.exists():
            problems.append(f"нет файла-источника {item.source_file}: {item.name}")
            continue
        if item.source_file not in cache:
            cache[item.source_file] = normalize(path.read_text(encoding="utf-8", errors="replace"))
        if normalize(item.source_value) not in cache[item.source_file]:
            problems.append(f"источник не содержит {item.source_value}: {item.name} ({item.source_file})")
        if normalize(item.display) not in text:
            problems.append(f"нет в docx: «{item.display}» — {item.name}")
        display_number = numeric_value(item.display)
        source_number = numeric_value(item.source_value)
        if display_number and source_number:
            value, decimals = display_number
            tolerance = 0.5 * 10 ** (-decimals) + 1e-12 * max(1.0, abs(source_number[0]))
            if abs(value - source_number[0]) > tolerance:
                problems.append(f"расхождение числа: в статье {item.display}, в источнике {item.source_value} — {item.name}")
    detail = (
        f"проверено фактов: {len(facts)}, нарушений: {len(problems)}; "
        + ("; ".join(problems[:12]) if problems else "все значения совпали с источниками и рукописью")
    )
    return Check("Все числа сверены с article/facts.md и файлами-источниками", not problems, detail)


def check_anonymity(full: Document, blind: Document) -> list[Check]:
    full_text = document_text(full)
    blind_text = document_text(blind)
    full_problems: list[str] = []
    blind_problems: list[str] = []
    for token in FULL_REQUIRED:
        if token not in full_text:
            full_problems.append(f"в полной версии нет «{token}»")
    if "скрыта для рецензирования" in full_text:
        full_problems.append("в полной версии осталась blind-заглушка")
    for token in BLIND_FORBIDDEN:
        if token in blind_text:
            blind_problems.append(f"в blind-версии найдено «{token}»")
    for token in BLIND_REQUIRED:
        if token not in blind_text:
            blind_problems.append(f"в blind-версии нет заглушки «{token}»")
    return [
        Check(
            "Полная версия содержит авторов, ORCID, e-mail и англоязычный блок",
            not full_problems,
            "; ".join(full_problems) if full_problems else "все обязательные элементы на месте",
        ),
        Check(
            "Blind-версия не содержит ФИО, e-mail, ORCID, аффилиаций и ссылки на репозиторий",
            not blind_problems,
            "; ".join(blind_problems[:8]) if blind_problems else "идентифицирующих сведений нет",
        ),
    ]


def check_formulas(full: Document, blind: Document) -> list[Check]:
    namespace = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    checks: list[Check] = []
    for name, document in (("полная", full), ("blind", blind)):
        formulas = document.element.body.findall(f".//{{{namespace}}}oMath")
        xml = "".join(etree.tostring(element, encoding="unicode") for element in formulas)
        ok = len(formulas) == 2 and "CLV" in xml and "train" in xml
        checks.append(
            Check(
                f"Формулы OMML ({name} версия): прибыль и corrected resampled t-test",
                ok,
                f"найдено формул oMath: {len(formulas)}",
            )
        )
    return checks


def check_placeholders(full: Document, blind: Document) -> list[Check]:
    """В docx не осталось служебных пометок-заглушек (кроме blind-заглушки репозитория)."""
    checks: list[Check] = []
    for name, document in (("полная", full), ("blind", blind)):
        text = document_text(document)
        found = [prefix for prefix in PLACEHOLDER_PREFIXES if prefix in text]
        if name == "полная":
            found += [prefix for prefix in FULL_FORBIDDEN_PLACEHOLDERS if prefix in text]
        label = "В полной версии" if name == "полная" else "В blind-версии"
        checks.append(
            Check(
                f"{label} нет служебных пометок [ПРОВЕРИТЬ]/[CHECK]/[НУЖЕН]/[RUSSIAN]/[REPOSITORY]",
                not found,
                f"найдены пометки: {found}" if found else "помеченных мест нет",
            )
        )
    return checks


def check_forbidden_phrases(full: Document, blind: Document) -> Check:
    """В тексте обеих версий нет выражений «контрастное кодирование», «зарегистрирован», «не влияет»."""
    found: list[str] = []
    for name, document in (("полная", full), ("blind", blind)):
        text = document_text(document).lower()
        for phrase in FORBIDDEN_PHRASES:
            if phrase in text:
                found.append(f"{name}: «{phrase}»")
    return Check(
        "В тексте нет выражений «контрастное кодирование», «зарегистрирован», «не влияет»",
        not found,
        f"найдено: {found}" if found else f"проверено {len(FORBIDDEN_PHRASES)} выражений в обеих версиях, совпадений нет",
    )


def check_title_size(full: Document) -> Check:
    """Титульный заголовок (RU и EN) — 12 пт и полужирный."""
    from src import article_meta as meta

    problems: list[str] = []
    for title in (meta.TITLE_RU, meta.TITLE_EN):
        paragraph = next((p for p in full.paragraphs if p.text.strip() == title), None)
        if paragraph is None:
            problems.append("заголовок не найден")
            continue
        runs = [run for run in paragraph.runs if run.text.strip()]
        sizes = sorted({run.font.size.pt if run.font.size else None for run in runs}, key=str)
        if sizes != [12]:
            problems.append(f"кегль {sizes}")
        if not all(run.bold for run in runs):
            problems.append("не полужирный")
    return Check(
        "Титульный заголовок RU и EN: 12 пт, полужирный",
        not problems,
        "; ".join(problems) if problems else "оба заголовка 12 пт, полужирные",
    )


def write_report(checks: list[Check], stats: dict[str, int]) -> Path:
    lines = [
        "# Отчёт автопроверок рукописей",
        "",
        "Отчёт формируется командой `python -m src.article_checks` по готовым docx и реестру `article/facts.md`.",
        "",
        "## Объём",
        "",
        f"- Основной текст («Введение» — «Заключение», без таблиц и подписей): {stats['chars_body']} знаков с пробелами.",
        f"- То же с подписями рисунков и таблиц: {stats['chars_with_captions']} знаков.",
        f"- Весь документ (включая аннотации, таблицы, литературу и английский блок): {stats['chars_total']} знаков.",
        f"- Аннотация RU: {stats['abstract_ru_words']} слов, {stats['abstract_ru_chars']} знаков.",
        "",
        "## Проверки",
        "",
        "| Проверка | Результат | Детали |",
        "| --- | --- | --- |",
    ]
    for check in checks:
        detail = check.detail.replace("|", "\\|")
        lines.append(f"| {check.name} | {'OK' if check.ok else 'FAIL'} | {detail} |")
    failures = [check for check in checks if not check.ok]
    lines += ["", f"Итог: проверок {len(checks)}, пройдено {len(checks) - len(failures)}, провалено {len(failures)}."]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return REPORT_PATH


def main() -> int:
    full = Document(FULL_PATH)
    blind = Document(BLIND_PATH)
    checks: list[Check] = []
    checks.append(check_files())
    volume_check, stats = check_volume(full)
    checks.append(volume_check)
    checks.extend(check_format(full))
    checks.extend(check_structure(full, blind=False))
    checks.extend(check_structure(blind, blind=True))
    checks.extend(check_citations(full))
    checks.extend(check_objects(full))
    checks.append(check_results_style(full))
    checks.extend(check_abstracts())
    checks.append(check_facts(full))
    checks.extend(check_anonymity(full, blind))
    checks.extend(check_placeholders(full, blind))
    checks.append(check_forbidden_phrases(full, blind))
    checks.append(check_title_size(full))
    checks.extend(check_formulas(full, blind))
    report = write_report(checks, stats)
    failures = [check for check in checks if not check.ok]
    print(f"Основной текст: {stats['chars_body']} знаков с пробелами; с подписями: {stats['chars_with_captions']}")
    for check in checks:
        print(f"[{'OK' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    print(f"Отчёт: {report}; провалено проверок: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
