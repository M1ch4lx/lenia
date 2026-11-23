from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lenia_analysis import Run
from lenia_orbium import follow_orbium, measurements


BACKGROUND = '#11141a'
CARD = '#1c222c'
TEXT = '#f1f3f6'
MUTED = '#bac5d3'
BORDER = '#3e4b5c'
CUT = '#5de3db'
NEAREST = getattr(Image, 'Resampling', Image).NEAREST
NO_DITHER = getattr(Image, 'Dither', Image).NONE


@dataclass(frozen=True)
class Panel:
    title: str
    run: Run
    follow: int = 0
    recovered_at: int | None = None


@lru_cache(maxsize=1)
def colors() -> tuple[np.ndarray, Image.Image]:
    magma = (255 * matplotlib.colormaps['magma'](np.linspace(0, 1, 225))[:, :3]).astype(np.uint8)
    shades = [(level,) * 3 for level in np.linspace(0, 255, 25, dtype=int)]
    accents = [tuple(bytes.fromhex(color[1:])) for color in (BACKGROUND, CARD, TEXT, MUTED, BORDER, CUT)]
    palette = Image.new('P', (1, 1))
    palette.putpalette(np.vstack((magma, shades, accents)).astype(np.uint8).ravel().tolist())
    return magma, palette


@lru_cache(maxsize=8)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / name), size)


def field_image(state: np.ndarray, pixels: int, highlight: np.ndarray | None = None) -> Image.Image:
    magma, _ = colors()
    rgb = magma[np.rint(state * (len(magma) - 1)).astype(np.uint8)]
    if highlight is not None:
        rgb[highlight] = .35 * rgb[highlight] + .65 * np.array([72, 240, 232])
    return Image.fromarray(rgb).resize((pixels, pixels), NEAREST)


def render_panel(canvas: Image.Image, draw: ImageDraw.ImageDraw, panel: Panel,
                 at: tuple[int, int], size: tuple[int, int], view: int, step: int,
                 time: float, before_cut: bool, finished: bool) -> None:
    run = panel.run
    x, y = at
    width, height = size
    state = run.frames[step]
    sample = run.samples[step]
    before = run.before.get(step) if round(step * run.dt, 9) == time else None
    mass_before = float(before.sum()) if before is not None else 0
    lost = mass_before - sample.mass if before is not None else 0
    cutting = lost > 1e-12
    color = CUT if cutting else BORDER
    draw.rounded_rectangle((x, y, x + width - 1, y + height - 1), radius=9, fill=CARD, outline=color)
    draw.text((x + 10, y + 9), panel.title, fill=TEXT, font=font(16, True))

    shown = before if cutting and before_cut else state
    mask = before - state > 1e-12 if cutting and before_cut else None
    if panel.follow:
        if cutting:
            _, cx, cy = measurements(before)
        else:
            cx, cy = sample.cx, sample.cy
        center = (cx, cy)
        zoom = follow_orbium(shown, panel.follow, center=center)
        zoom_mask = follow_orbium(mask, panel.follow, center=center) if mask is not None else None
        canvas.paste(field_image(zoom, view, zoom_mask), (x + 10, y + 34))
        mini_at = (x + view + 16, y + 34)
        canvas.paste(field_image(shown, 58, mask), mini_at)
        draw.rectangle((*mini_at, mini_at[0] + 57, mini_at[1] + 57), outline=BORDER)
        draw.text((mini_at[0], mini_at[1] + 62), 'Siatka', fill=MUTED, font=font(12))
    else:
        canvas.paste(field_image(shown, view, mask), (x + 10, y + 34))

    mass = mass_before if cutting and before_cut else sample.mass
    metrics = f'Masa {mass:.1f}'
    if np.isfinite(sample.similarity) and not (cutting and before_cut):
        metrics += f'   ·   Podobieństwo {sample.similarity:.2f}'
    draw.text((x + 10, y + view + 41), metrics, fill=TEXT, font=font(13))
    if cutting:
        status = 'Przed cięciem' if before_cut else f'Cięcie · −{lost / mass_before:.1%} masy'
    elif finished:
        status = f'Koniec próby przy t = {step * run.dt:g}'
    elif sample.mass == 0:
        status = 'Zanik wzoru'
    elif panel.recovered_at is not None and step >= panel.recovered_at:
        status = f'Odbudowa potwierdzona przy t = {panel.recovered_at * run.dt:g}'
    else:
        status = ''
    draw.text((x + 10, y + view + 59), status, fill=CUT if cutting else MUTED, font=font(13))


def save_animation(path: Path, title: str, panels: Sequence[Panel], *,
                   columns: int | None = None, start: float = 0, end: float | None = None,
                   interval: int = 100, cues: Mapping[float, str] | None = None) -> None:
    columns = columns or min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    view = 192 if columns >= 4 else 240
    card_width = view + (84 if any(panel.follow for panel in panels) else 20)
    card_height = view + 81
    margin, gap, top = 14, 10, 73
    width = columns * card_width + (columns - 1) * gap + 2 * margin
    height = top + rows * card_height + (rows - 1) * gap + margin
    bounds = [(margin + i % columns * (card_width + gap), top + i // columns * (card_height + gap))
              for i in range(len(panels))]

    steps = [sorted(panel.run.frames) for panel in panels]
    times = [[round(step * panel.run.dt, 9) for step in frames] for panel, frames in zip(panels, steps)]
    timeline = sorted({time for values in times for time in values
                       if time >= start and (end is None or time <= end)})
    cuts = {round(step * panel.run.dt, 9)
            for panel in panels for step, before in panel.run.before.items()
            if step in panel.run.frames and before.sum() - panel.run.samples[step].mass > 1e-12}
    cues = cues or {}
    frames, durations = [], []
    _, palette = colors()

    for time in timeline:
        for before_cut in ((True, False) if time in cuts else (False,)):
            canvas = Image.new('RGB', (width, height), BACKGROUND)
            draw = ImageDraw.Draw(canvas)
            draw.text((margin, 10), title, fill=TEXT, font=font(23, True))
            draw.text((margin, 41), f'Czas symulacji  t = {time:g}', fill=MUTED, font=font(16))
            cue = cues.get(time)
            if cue:
                draw.text((width - margin, 41), cue, fill=CUT, font=font(15, True), anchor='ra')
            for panel, at, available, panel_times in zip(panels, bounds, steps, times):
                index = max(0, bisect_right(panel_times, time) - 1)
                render_panel(canvas, draw, panel, at, (card_width, card_height), view, available[index],
                             time, before_cut, time > panel_times[-1])
            duration = 450 if time in cuts or cue else interval
            if time in (timeline[0], timeline[-1]):
                duration += 650
            durations.append(duration)
            frames.append(canvas.quantize(palette=palette, dither=NO_DITHER))

    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False)
