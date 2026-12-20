"""Сборка двух рукописей статьи: manuscript_full.docx и manuscript_blind.docx.

Источник текста — article/sections/*.md: разделы с разметкой
(## заголовок, [[TABLE]], [[FIG:path|caption]], [[FORMULA:name]], ссылки [@key]).
Нумерация литературы присваивается по порядку первого цитирования, поэтому список
всегда совпадает с текстом. Рисунки копируются из reports/figures_bw в article/figures.
"""
from __future__ import annotations

import html
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt

from src import article_meta as meta
from src.article_refs import BLIND_REPLACEMENTS, REFERENCE_INDEX

SECTIONS_DIR = Path("article/sections")
ARTICLE_DIR = Path("article")
FIGURES_SRC = Path("reports/figures_bw")
FIGURES_DST = ARTICLE_DIR / "figures"
FULL_PATH = ARTICLE_DIR / "manuscript_full.docx"
BLIND_PATH = ARTICLE_DIR / "manuscript_blind.docx"
BODY_FILES: tuple[str, ...] = (
    "01_intro.md",
    "02_methods.md",
    "03_results.md",
    "04_discussion.md",
    "05_conclusion.md",
)
ABSTRACT_RU_FILE = "00_abstract_ru.md"
KEYWORDS_RU_FILE = "00_keywords_ru.md"
ABSTRACT_EN_FILE = "00_abstract_en.md"
KEYWORDS_EN_FILE = "00_keywords_en.md"
FIGURE_MAP: dict[str, str] = {
    "fig2_roc_auc_ci": "fig1_roc_auc_ci",
    "fig1_pr_curves": "fig2_pr_curves",
    "fig3_profit_vs_threshold": "fig3_profit_vs_threshold",
    "fig5_profit_sensitivity": "fig4_profit_sensitivity",
    "fig6_shap_importance": "fig5_shap_importance",
}
FIGURE_FORMATS: tuple[str, ...] = ("png", "tiff")
CITE_RE = re.compile(r"\[@([^\]]+)\]")
FONT_NAME = "Times New Roman"
BODY_SIZE = Pt(12)
TITLE_SIZE = Pt(12)
FIGURE_WIDTH = Cm(16.0)


@dataclass
class Block:
    kind: str
    text: str = ""
    caption: str = ""
    path: str = ""
    rows: list[list[str]] = field(default_factory=list)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def parse_markdown(path: Path) -> list[Block]:
    """Разбирает один файл раздела на блоки: заголовки, абзацы, таблицы, рисунки, формулы."""
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[Block] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("### "):
            blocks.append(Block("h3", line[4:].strip()))
            index += 1
        elif line.startswith("## "):
            blocks.append(Block("h2", line[3:].strip()))
            index += 1
        elif line.startswith("# "):
            blocks.append(Block("h1", line[2:].strip()))
            index += 1
        elif line.startswith("[[TABLE]]"):
            cursor = index + 1
            while not lines[cursor].strip():
                cursor += 1
            caption = lines[cursor].strip()
            cursor += 1
            while cursor < len(lines) and not lines[cursor].strip():
                cursor += 1
            rows: list[list[str]] = []
            while cursor < len(lines) and lines[cursor].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[cursor].strip().strip("|").split("|")]
                if not all(set(cell) <= set("-: ") for cell in cells):
                    rows.append(cells)
                cursor += 1
            blocks.append(Block("table", caption=caption, rows=rows))
            index = cursor
        elif line.startswith("[[FIG:"):
            match = re.match(r"\[\[FIG:(.+?)\|(.+)\]\]$", line)
            if not match:
                raise ValueError(f"{path}: не разобран рисунок: {line}")
            blocks.append(Block("fig", path=match.group(1), caption=match.group(2)))
            index += 1
        elif line.startswith("[[FORMULA:"):
            match = re.match(r"\[\[FORMULA:(.+?)\]\]$", line)
            if not match:
                raise ValueError(f"{path}: не разобрана формула: {line}")
            blocks.append(Block("formula", text=match.group(1)))
            index += 1
        else:
            paragraph_lines = [line]
            cursor = index + 1
            while cursor < len(lines):
                candidate = lines[cursor].strip()
                if not candidate or candidate.startswith(("#", "[[TABLE]]", "[[FIG:", "[[FORMULA:")):
                    break
                paragraph_lines.append(candidate)
                cursor += 1
            blocks.append(Block("p", " ".join(paragraph_lines)))
            index = cursor
    return blocks


def block_texts(blocks: list[Block]) -> list[str]:
    """Все тексты блоков в порядке документа (для нумерации цитирований)."""
    texts: list[str] = []
    for block in blocks:
        if block.kind == "table":
            texts.append(block.caption)
            for row in block.rows:
                texts.extend(row)
        elif block.kind == "fig":
            texts.append(block.caption)
        elif block.text:
            texts.append(block.text)
    return texts


def citation_order(texts: list[str]) -> list[str]:
    """Ключи источников в порядке первого цитирования; неизвестный ключ — ошибка."""
    order: list[str] = []
    for text in texts:
        for match in CITE_RE.finditer(text):
            for raw in match.group(1).split(";"):
                key = raw.strip().lstrip("@").strip()
                if key not in REFERENCE_INDEX:
                    raise KeyError(f"неизвестный ключ источника: {key!r}")
                if key not in order:
                    order.append(key)
    return order


def format_numbers(numbers: list[int]) -> str:
    """[2], [4; 5], [7–10]: подряд идущие тройки и длиннее сворачиваются в диапазон."""
    ordered = sorted(set(numbers))
    parts: list[str] = []
    start = 0
    while start < len(ordered):
        end = start
        while end + 1 < len(ordered) and ordered[end + 1] == ordered[end] + 1:
            end += 1
        run = ordered[start : end + 1]
        if len(run) >= 3:
            parts.append(f"{run[0]}–{run[-1]}")
        else:
            parts.extend(str(number) for number in run)
        start = end + 1
    return "; ".join(parts)


def resolve_citations(text: str, number_of: dict[str, int]) -> str:
    def replace(match: re.Match[str]) -> str:
        keys = [raw.strip().lstrip("@").strip() for raw in match.group(1).split(";")]
        numbers = [number_of[key] for key in keys]
        return f"[{format_numbers(numbers)}]"

    return CITE_RE.sub(replace, text)


def resolve_blocks(blocks: list[Block], number_of: dict[str, int]) -> list[Block]:
    resolved: list[Block] = []
    for block in blocks:
        if block.kind == "table":
            rows = [[resolve_citations(cell, number_of) for cell in row] for row in block.rows]
            resolved.append(Block("table", caption=resolve_citations(block.caption, number_of), rows=rows))
        elif block.kind == "fig":
            resolved.append(Block("fig", path=block.path, caption=resolve_citations(block.caption, number_of)))
        else:
            resolved.append(
                Block(block.kind, text=resolve_citations(block.text, number_of), caption=block.caption)
            )
    return resolved


def reference_lines(order: list[str], lang: str, blind: bool) -> list[str]:
    """Строки списка литературы в нужном стиле; в blind-версии ссылка на репозиторий скрыта."""
    lines: list[str] = []
    for number, key in enumerate(order, start=1):
        reference = REFERENCE_INDEX[key]
        if blind and key in BLIND_REPLACEMENTS:
            text = BLIND_REPLACEMENTS[key][lang]
        else:
            text = getattr(reference, lang)
        lines.append(f"{number}. {text}")
    return lines


def copy_figures() -> list[Path]:
    """Копирует пять рисунков статьи из reports/figures_bw с перенумерацией fig1..fig5."""
    FIGURES_DST.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for source_stem, target_stem in FIGURE_MAP.items():
        for extension in FIGURE_FORMATS:
            source = FIGURES_SRC / f"{source_stem}.{extension}"
            if not source.exists():
                raise FileNotFoundError(f"нет рисунка {source}: сначала выполните make figures-bw")
            target = FIGURES_DST / f"{target_stem}.{extension}"
            shutil.copy2(source, target)
            copied.append(target)
    print(f"Рисунки статьи скопированы в {FIGURES_DST}: файлов = {len(copied)}")
    return copied


def mr(text: str) -> str:
    return f'<m:r><m:t xml:space="preserve">{html.escape(text)}</m:t></m:r>'


def msub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def msup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def mdelim(inner: str, begin: str = "(", end: str = ")") -> str:
    return (
        f'<m:d><m:dPr><m:begChr m:val="{begin}"/><m:endChr m:val="{end}"/></m:dPr>'
        f"<m:e>{inner}</m:e></m:d>"
    )


def mfrac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def mbar(inner: str) -> str:
    return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{inner}</m:e></m:bar>'


def msqrt(inner: str) -> str:
    return (
        '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/>'
        f"<m:e>{inner}</m:e></m:rad>"
    )


def mnary(sub: str, body: str) -> str:
    return (
        '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
        f"<m:sub>{sub}</m:sub><m:sup/><m:e>{body}</m:e></m:nary>"
    )


def formula_profit() -> str:
    """Прибыль на клиента: P(t) = (1/N) * sum_{i: p_i >= t} (y_i * CLV * s - c)."""
    lower = mr("i: ") + msub(mr("p"), mr("i")) + mr(" ≥ t")
    body = mdelim(msub(mr("y"), mr("i")) + mr("·CLV·s − c"))
    inner = mr("P(t) = ") + mfrac(mr("1"), mr("N")) + mnary(lower, body)
    return f"<m:oMath {nsdecls('m')}>{inner}</m:oMath>"


def formula_ttest() -> str:
    """Corrected resampled t-test: t = d_bar / sqrt((1/n + n_test/n_train) * s^2)."""
    ratio = mfrac(msub(mr("n"), mr("test")), msub(mr("n"), mr("train")))
    under = mdelim(mfrac(mr("1"), mr("n")) + mr(" + ") + ratio) + mr("·") + msup(mr("s"), mr("2"))
    inner = mr("t = ") + mfrac(mbar(mr("d")), msqrt(under))
    return f"<m:oMath {nsdecls('m')}>{inner}</m:oMath>"


FORMULAS = {"profit": formula_profit, "ttest": formula_ttest}

CENTER = WD_ALIGN_PARAGRAPH.CENTER
LEFT = WD_ALIGN_PARAGRAPH.LEFT
JUSTIFY = WD_ALIGN_PARAGRAPH.JUSTIFY


def style_run(run, *, bold: bool = False, italic: bool = False, size: Pt = BODY_SIZE) -> None:
    run.font.name = FONT_NAME
    run.font.size = size
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), FONT_NAME)
    rfonts.set(qn("w:cs"), FONT_NAME)


def add_paragraph(
    document: Document,
    text: str = "",
    *,
    bold: bool = False,
    italic: bool = False,
    size: Pt = BODY_SIZE,
    align: WD_ALIGN_PARAGRAPH = JUSTIFY,
    indent_cm: float = 1.25,
    hanging_cm: float | None = None,
    line_spacing: float = 1.5,
    space_before: float = 0,
    space_after: float = 0,
    keep_with_next: bool = False,
):
    paragraph = document.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.alignment = align
    fmt.line_spacing = line_spacing
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(space_after)
    fmt.keep_with_next = keep_with_next
    if hanging_cm is not None:
        fmt.left_indent = Cm(hanging_cm)
        fmt.first_line_indent = Cm(-hanging_cm)
    elif indent_cm:
        fmt.first_line_indent = Cm(indent_cm)
    if text:
        style_run(paragraph.add_run(text), bold=bold, italic=italic, size=size)
    return paragraph


def add_page_number(paragraph) -> None:
    """Номер страницы полем PAGE в колонтитуле, по центру."""
    paragraph.alignment = CENTER

    def field_char(kind: str):
        run = paragraph.add_run()
        run._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="{kind}"/>'))
        style_run(run)

    field_char("begin")
    instr_run = paragraph.add_run()
    instr_run._r.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'))
    style_run(instr_run)
    field_char("separate")
    text_run = paragraph.add_run("1")
    style_run(text_run)
    field_char("end")


def new_document() -> Document:
    """Документ с полями журнала: левое 2,5 см, остальные 1,5 см; TNR 12, интервал 1,5."""
    document = Document()
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(1.5)
    section.bottom_margin = Cm(1.5)
    section.header_distance = Cm(0.8)
    normal = document.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = BODY_SIZE
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), FONT_NAME)
    rfonts.set(qn("w:cs"), FONT_NAME)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.alignment = JUSTIFY
    add_page_number(section.header.paragraphs[0])
    return document


def add_labelled_paragraph(document: Document, label: str, text: str) -> None:
    """Абзац с полужирной меткой в начале: «Ключевые слова: ...»."""
    paragraph = add_paragraph(document, indent_cm=1.25)
    style_run(paragraph.add_run(f"{label}: "), bold=True)
    style_run(paragraph.add_run(text))


def abstract_paragraphs(path: Path) -> list[str]:
    return [part.strip() for part in read_text(path).split("\n\n") if part.strip()]


def add_front_matter(document: Document, blind: bool) -> None:
    add_paragraph(document, meta.TITLE_RU, bold=True, size=TITLE_SIZE, align=CENTER, indent_cm=0, space_after=6)
    if not blind:
        add_paragraph(document, meta.authors_line_ru(), align=CENTER, indent_cm=0)
        add_paragraph(document, meta.AFFILIATION_RU, align=CENTER, indent_cm=0)
        for line in meta.email_lines_ru():
            add_paragraph(document, line, align=CENTER, indent_cm=0)
        add_paragraph(document, "", align=CENTER, indent_cm=0, space_after=6)
    add_paragraph(document, "Аннотация", bold=True, indent_cm=0, space_before=6, space_after=3, keep_with_next=True)
    for paragraph_text in abstract_paragraphs(SECTIONS_DIR / ABSTRACT_RU_FILE):
        add_paragraph(document, paragraph_text)
    add_labelled_paragraph(document, "Ключевые слова", read_text(SECTIONS_DIR / KEYWORDS_RU_FILE))


def write_table(document: Document, block: Block) -> None:
    add_paragraph(
        document,
        block.caption,
        align=LEFT,
        indent_cm=0,
        line_spacing=1.0,
        space_before=6,
        space_after=2,
        keep_with_next=True,
    )
    rows = block.rows
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError(f"таблица с неравным числом колонок или пустая: {block.caption}")
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            fmt = paragraph.paragraph_format
            fmt.alignment = LEFT if column_index == 0 else CENTER
            fmt.line_spacing = 1.0
            fmt.space_before = Pt(0)
            fmt.space_after = Pt(0)
            style_run(paragraph.add_run(value), bold=(row_index == 0))
    add_paragraph(document, "", indent_cm=0, line_spacing=1.0)


def write_figure(document: Document, block: Block, base_dir: Path) -> None:
    image_path = base_dir / block.path
    if not image_path.exists():
        raise FileNotFoundError(f"нет файла рисунка {image_path}")
    paragraph = add_paragraph(
        document, align=CENTER, indent_cm=0, line_spacing=1.0, space_before=6, keep_with_next=True
    )
    paragraph.add_run().add_picture(str(image_path), width=FIGURE_WIDTH)
    add_paragraph(document, block.caption, align=CENTER, indent_cm=0, line_spacing=1.0, space_after=6)


def write_formula(document: Document, block: Block) -> None:
    builder = FORMULAS.get(block.text)
    if builder is None:
        raise KeyError(f"неизвестная формула: {block.text!r}")
    paragraph = add_paragraph(document, align=CENTER, indent_cm=0, space_before=3, space_after=3)
    paragraph._p.append(parse_xml(builder()))


def write_blocks(document: Document, blocks: list[Block], base_dir: Path) -> None:
    for block in blocks:
        if block.kind == "h1":
            add_paragraph(
                document, block.text, bold=True, align=LEFT, indent_cm=0,
                space_before=12, space_after=6, keep_with_next=True,
            )
        elif block.kind == "h2":
            add_paragraph(
                document, block.text, bold=True, align=LEFT, indent_cm=0,
                space_before=10, space_after=4, keep_with_next=True,
            )
        elif block.kind == "h3":
            add_paragraph(
                document, block.text, bold=True, align=LEFT, indent_cm=1.25,
                space_before=8, space_after=2, keep_with_next=True,
            )
        elif block.kind == "p":
            add_paragraph(document, block.text)
        elif block.kind == "table":
            write_table(document, block)
        elif block.kind == "fig":
            write_figure(document, block, base_dir)
        elif block.kind == "formula":
            write_formula(document, block)
        else:
            raise ValueError(f"неизвестный тип блока: {block.kind}")


def add_reference_list(document: Document, order: list[str], lang: str, blind: bool) -> None:
    heading = "Литература" if lang == "ru" else "References"
    add_paragraph(
        document, heading, bold=True, align=LEFT, indent_cm=0,
        space_before=12, space_after=6, keep_with_next=True,
    )
    for line in reference_lines(order, lang, blind):
        add_paragraph(document, line, hanging_cm=0.5, align=JUSTIFY)


def author_details_ru() -> list[str]:
    details: list[str] = []
    for author in meta.AUTHORS:
        note = f" {meta.CORRESPONDING_NOTE_RU}" if author.corresponding else ""
        details.append(
            f"{author.name_ru} — {author.position_ru}, {meta.AFFILIATION_RU}. "
            f"ORCID: {author.orcid}. E-mail: {author.email}{note}."
        )
    return details


def author_details_en() -> list[str]:
    details: list[str] = []
    for author in meta.AUTHORS:
        note = f" {meta.CORRESPONDING_NOTE_EN}" if author.corresponding else ""
        details.append(
            f"{author.name_en} — {author.position_en}, {meta.AFFILIATION_EN}. "
            f"ORCID: {author.orcid}. E-mail: {author.email}{note}."
        )
    return details


def add_author_details(document: Document) -> None:
    add_paragraph(
        document, "Сведения об авторах", bold=True, align=LEFT, indent_cm=0,
        space_before=12, space_after=6, keep_with_next=True,
    )
    for text in author_details_ru():
        add_paragraph(document, text)


def add_english_block(document: Document, order: list[str], blind: bool) -> None:
    add_paragraph(
        document, meta.TITLE_EN, bold=True, size=TITLE_SIZE, align=CENTER, indent_cm=0,
        space_before=12, space_after=6,
    )
    if not blind:
        add_paragraph(document, meta.authors_line_en(), align=CENTER, indent_cm=0)
        add_paragraph(document, meta.AFFILIATION_EN, align=CENTER, indent_cm=0)
        for line in meta.email_lines_en():
            add_paragraph(document, line, align=CENTER, indent_cm=0)
        add_paragraph(document, "", align=CENTER, indent_cm=0, space_after=6)
    add_paragraph(document, "Abstract", bold=True, indent_cm=0, space_before=6, space_after=3, keep_with_next=True)
    for paragraph_text in abstract_paragraphs(SECTIONS_DIR / ABSTRACT_EN_FILE):
        add_paragraph(document, paragraph_text)
    add_labelled_paragraph(document, "Key words", read_text(SECTIONS_DIR / KEYWORDS_EN_FILE))
    add_reference_list(document, order, "en", blind)
    if not blind:
        add_paragraph(
            document, "Author details", bold=True, align=LEFT, indent_cm=0,
            space_before=12, space_after=6, keep_with_next=True,
        )
        for text in author_details_en():
            add_paragraph(document, text)


def body_blocks() -> tuple[list[Block], list[str]]:
    """Блоки разделов и порядок цитирования; требует, чтобы все источники были процитированы."""
    raw_blocks: list[Block] = []
    for name in BODY_FILES:
        raw_blocks.extend(parse_markdown(SECTIONS_DIR / name))
    order = citation_order(block_texts(raw_blocks))
    uncited = [key for key in REFERENCE_INDEX if key not in order]
    if uncited:
        raise ValueError(f"источники без цитирования в тексте: {uncited}")
    return raw_blocks, order


def build_document(blind: bool, path: Path) -> Path:
    raw_blocks, order = body_blocks()
    number_of = {key: index for index, key in enumerate(order, start=1)}
    blocks = resolve_blocks(raw_blocks, number_of)
    document = new_document()
    add_front_matter(document, blind)
    write_blocks(document, blocks, ARTICLE_DIR)
    add_reference_list(document, order, "ru", blind)
    if not blind:
        add_author_details(document)
    add_english_block(document, order, blind)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(path)
    print(f"Собрана рукопись: {path} (blind={blind}), источников = {len(order)}")
    return path


def main() -> None:
    copy_figures()
    build_document(False, FULL_PATH)
    build_document(True, BLIND_PATH)


if __name__ == "__main__":
    main()
