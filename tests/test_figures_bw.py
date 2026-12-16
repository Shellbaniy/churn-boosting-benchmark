"""Тесты чёрно-белых рисунков: все 6 файлов в двух форматах созданы, цвета в пикселях нет."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.figures_bw import DPI, FIGURE_STEMS, WIDTH_IN, run_figures_bw

EXPECTED_STEMS: tuple[str, ...] = tuple(FIGURE_STEMS.values())
FORMATS: tuple[str, ...] = ("png", "tiff")


@pytest.fixture(scope="module")
def bw_figures(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Строит рисунки во временный каталог из готовых артефактов reports/tables."""
    out_dir = tmp_path_factory.mktemp("figures_bw")
    paths = run_figures_bw(out_dir=out_dir)
    print(f"создано файлов: {len(paths)} в {out_dir}")
    return paths


def test_all_six_figures_created(bw_figures: list[Path]) -> None:
    """Шесть рисунков fig1..fig6 в .png и .tiff (LZW), файлы непустые."""
    names = {path.name for path in bw_figures}
    print(f"найдено файлов: {len(names)}: {sorted(names)}")
    assert len(EXPECTED_STEMS) == 6
    assert names == {f"{stem}.{suffix}" for stem in EXPECTED_STEMS for suffix in FORMATS}
    for path in bw_figures:
        assert path.exists(), f"нет файла {path}"
        assert path.stat().st_size > 0, f"пустой файл {path}"


def test_figures_are_grayscale_and_16cm_wide(bw_figures: list[Path]) -> None:
    """R = G = B для всех пикселей; ширина 16 см (6.3 дюйма) при 300 dpi; .tiff сжат LZW."""
    expected_width = int(round(WIDTH_IN * DPI))
    for path in bw_figures:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
            width_px, height_px = image.width, image.height
            compression = str(image.info.get("compression", ""))
        colored = int(np.count_nonzero((rgb[..., 0] != rgb[..., 1]) | (rgb[..., 1] != rgb[..., 2])))
        print(
            f"{path.name}: {width_px}x{height_px} px, цветных пикселей = {colored}, "
            f"сжатие = {compression or '-'}"
        )
        assert colored == 0, f"в {path.name} есть {colored} цветных пикселей"
        assert abs(width_px - expected_width) <= 1, f"{path.name}: ширина {width_px} px вместо {expected_width}"
        if path.suffix == ".tiff":
            assert "lzw" in compression.lower(), f"{path.name}: нет LZW-сжатия ({compression})"
