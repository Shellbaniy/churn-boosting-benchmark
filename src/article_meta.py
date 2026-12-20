"""Метаданные рукописи: названия, авторы, аффилиации, сведения об авторах (RU и EN)."""
from __future__ import annotations

from dataclasses import dataclass

JOURNAL = "Бизнес-информатика"
TITLE_RU = (
    "Сравнительный анализ алгоритмов градиентного бустинга XGBoost, LightGBM и CatBoost "
    "на задаче прогнозирования оттока клиентов: статистическая значимость различий "
    "и бизнес-эффект"
)
TITLE_EN = (
    "A comparative analysis of gradient boosting algorithms XGBoost, LightGBM, and CatBoost "
    "for customer churn prediction: statistical significance of differences and business impact"
)

AFFILIATION_RU = (
    "ФГАОУ ВО «Уральский федеральный университет имени первого Президента России "
    "Б. Н. Ельцина», 620002, г. Екатеринбург, ул. Мира, 19, Россия"
)
AFFILIATION_EN = (
    "Ural Federal University named after the first President of Russia B.N. Yeltsin, "
    "19 Mira Street, Ekaterinburg 620002, Russia"
)


@dataclass(frozen=True)
class Author:
    name_ru: str
    name_en: str
    position_ru: str
    position_en: str
    orcid: str
    email: str
    corresponding: bool


AUTHORS: tuple[Author, ...] = (
    Author(
        name_ru="Порубов Александр Витальевич",
        name_en="Aleksandr V. Porubov",
        position_ru="студент, Институт радиоэлектроники и информационных технологий",
        position_en="student, Institute of Radio Electronics and Information Technologies",
        orcid="0009-0001-5199-8232",
        email="aleks.prb@mail.ru",
        corresponding=True,
    ),
    Author(
        name_ru="Несмиянова Елена Сергеевна",
        name_en="Elena S. Nesmiyanova",
        position_ru="аспирант, Учебно-научный центр «Информационная безопасность»",
        position_en='postgraduate student, Research and Education Center "Information Security"',
        orcid="0009-0004-3076-3962",
        email="eroninalena@yandex.ru",
        corresponding=False,
    ),
)

CORRESPONDING_NOTE_RU = "(корреспондирующий автор)"
CORRESPONDING_NOTE_EN = "(corresponding author)"


def authors_line_ru() -> str:
    """Строка авторов для титульного блока: «А. В. Порубов, Е. С. Несмиянова»."""
    initials = ["А. В. Порубов", "Е. С. Несмиянова"]
    return ", ".join(initials)


def authors_line_en() -> str:
    return ", ".join(["Aleksandr V. Porubov", "Elena S. Nesmiyanova"])


def email_lines_ru() -> list[str]:
    """Строки e-mail для титульного блока (RU): корреспондирующий автор помечен."""
    return [
        f"E-mail: {AUTHORS[0].email} {CORRESPONDING_NOTE_RU}",
        f"E-mail: {AUTHORS[1].email}",
    ]


def email_lines_en() -> list[str]:
    return [
        f"E-mail: {AUTHORS[0].email} {CORRESPONDING_NOTE_EN}",
        f"E-mail: {AUTHORS[1].email}",
    ]
