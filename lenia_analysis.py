from __future__ import annotations

import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from lenia_orbium import follow_orbium, make_kernel_fft, measurements, periodic_difference, step_lenia


@dataclass(frozen=True)
class Rule:
    radius: float = 13.0
    mu: float = .15
    sigma: float = .014
    dt: float = .1
    peaks: tuple[float, ...] = (1.0,)


@dataclass(frozen=True)
class Sample:
    mass: float
    cx: float
    cy: float
    speed: float
    area: int
    similarity: float = np.nan


@dataclass
class Run:
    dt: float
    samples: dict[int, Sample]
    frames: dict[int, np.ndarray]
    before: dict[int, np.ndarray]


Damage = Callable[[np.ndarray], np.ndarray]
ACTIVE_THRESHOLD = .1
SHAPE_THRESHOLD = .80
MASS_TOLERANCE = .10
RECOVERY_DURATION = 3.0
kernel_fft_for = lru_cache(maxsize=16)(make_kernel_fft)


@lru_cache(maxsize=16)
def offsets(size: int) -> tuple[np.ndarray, np.ndarray]:
    axis = np.arange(size)
    return axis[:, None], axis[None, :]


def centered_coordinates(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, cx, cy = measurements(state)
    size = state.shape[0]
    y, x = offsets(size)
    return (y - cy + size / 2) % size - size / 2, (x - cx + size / 2) % size - size / 2


def centered_patch(state: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
    half = int(np.ceil(2.5 * radius))
    axis = np.arange(-half, half + 1)
    y, x = np.meshgrid(axis, axis, indexing='ij')
    _, cx, cy = measurements(state)
    patch = ndimage.map_coordinates(state, (y + cy, x + cx), order=1, mode='grid-wrap')
    angle = np.degrees(np.arctan2(2 * np.sum(x * y * patch), np.sum((x*x - y*y) * patch))) / 2
    return patch, float(angle)


def shape_similarity(state: np.ndarray, reference: np.ndarray, radius: float) -> float:
    mass, ref_mass = state.sum(), reference.sum()
    if ref_mass < 1e-12:
        return np.nan
    if mass < 1e-12:
        return 0.0
    patch, angle = centered_patch(state, radius)
    ref_patch, ref_angle = centered_patch(reference, radius)
    # Compare both orientations of the principal axis. Include an unrotated comparison
    # and quarter turns for patterns whose moments give an ambiguous angle.
    difference = angle - ref_angle
    angles = (difference, difference + 180, 90, 180, 270)
    intersection = np.minimum(patch, ref_patch).sum()
    for rotation in angles:
        rotated = ndimage.rotate(patch, rotation, reshape=False, order=1)
        intersection = max(intersection, np.minimum(rotated, ref_patch).sum())
    intersection = min(intersection, mass, ref_mass)
    return float(intersection / (mass + ref_mass - intersection))


def simulate(initial: np.ndarray, rule: Rule, steps: int, *, stride: int = 5,
             capture: Sequence[int] = (), damage: Mapping[int, Damage] | None = None,
             reference: Run | None = None, impulse: tuple[int, int, float] | None = None) -> Run:
    size = initial.shape[0]
    kernel_fft = kernel_fft_for(size, rule.radius, rule.peaks)
    state = initial
    run = Run(rule.dt, {}, {}, {})
    capture_steps = set(capture)
    events = damage or {}
    sample_steps = set(range(0, steps + 1, stride)) | {steps} | events.keys() | capture_steps
    if impulse:
        sample_steps.update(impulse[:2])
    previous_step, old_x, old_y = 0, np.nan, np.nan

    for step in range(steps + 1):
        if step:
            mu = impulse[2] if impulse and impulse[0] < step <= impulse[1] else rule.mu
            state = step_lenia(state, kernel_fft, mu, rule.sigma, rule.dt)
        if step in events:
            run.before[step] = state
            state = events[step](state)
        if step in capture_steps:
            run.frames[step] = state
        if step in sample_steps:
            mass, cx, cy = measurements(state)
            speed = np.nan
            if step > 0 and step not in events and np.isfinite([cx, cy, old_x, old_y]).all():
                speed = np.hypot(periodic_difference(cx, old_x, size),
                                 periodic_difference(cy, old_y, size)) / ((step - previous_step) * rule.dt)
            similarity = (shape_similarity(state, reference.frames[step], rule.radius)
                          if reference is not None else np.nan)
            run.samples[step] = Sample(mass, cx, cy, speed,
                                       int(np.count_nonzero(state >= ACTIVE_THRESHOLD)), similarity)
            previous_step, old_x, old_y = step, cx, cy
    return run


def remove_fraction(state: np.ndarray, priority: np.ndarray, fraction: float) -> np.ndarray:
    """Remove a fraction of the current mass in ascending priority order."""
    damaged = state.copy()
    active = np.flatnonzero(state)
    ordered = active[np.argsort(np.broadcast_to(priority, state.shape).ravel()[active], kind='stable')]
    cumulative = np.cumsum(state.ravel()[ordered])
    if cumulative.size:
        target = float(state.sum() * fraction)
        full = int(np.searchsorted(cumulative, target, side='right'))
        removed = cumulative[full - 1] if full else 0.0
        damaged.flat[ordered[:full]] = 0
        if full < ordered.size:
            damaged.flat[ordered[full]] = max(0.0, damaged.flat[ordered[full]] - (target - removed))
    return damaged


def mass_ratio(sample: Sample, reference: Sample) -> float:
    return sample.mass / reference.mass if reference.mass else np.nan


def mean_speed(samples: Sequence[Sample]) -> float:
    speeds = [sample.speed for sample in samples if np.isfinite(sample.speed)]
    return float(np.mean(speeds)) if speeds else np.nan


def assess_recovery(run: Run, reference: Run, after: int) -> dict:
    first_match = recovery = None
    for step, sample in run.samples.items():
        if step < after:
            continue
        ratio = mass_ratio(sample, reference.samples[step])
        if abs(ratio - 1) <= MASS_TOLERANCE and sample.similarity >= SHAPE_THRESHOLD:
            if first_match is None:
                first_match = step
            if (step - first_match) * run.dt >= RECOVERY_DURATION:
                recovery = (step - after) * run.dt
                break
        else:
            first_match = None
    last = max(run.samples)
    tail = [step for step in run.samples if (last - step) * run.dt <= 5]
    final_ratio = mass_ratio(run.samples[last], reference.samples[last])
    final_similarity = run.samples[last].similarity
    return dict(
        regeneracja=recovery is not None,
        czas_do_regeneracji=recovery,
        zgodnosc_na_koncu=bool(abs(final_ratio - 1) <= MASS_TOLERANCE and final_similarity >= SHAPE_THRESHOLD),
        krok_zaniku=next((step for step, sample in run.samples.items() if sample.mass == 0), None),
        masa_koncowa=run.samples[last].mass,
        stosunek_masy=final_ratio,
        podobienstwo_koncowe=final_similarity,
        predkosc_koncowa=mean_speed([run.samples[i] for i in tail]),
        predkosc_kontroli=mean_speed([reference.samples[i] for i in tail]),
    )


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def save_runs(out: Path, runs: Mapping[str, Run]) -> None:
    measurements_rows, events = [], []
    for name, run in runs.items():
        for step, sample in run.samples.items():
            measurements_rows.append(dict(
                proba=name, krok=step, czas=step * run.dt, masa=sample.mass, cx=sample.cx, cy=sample.cy,
                predkosc=sample.speed, aktywne_komorki=sample.area, podobienstwo=sample.similarity,
            ))
        for step, state in run.before.items():
            before = float(state.sum())
            after = run.samples[step].mass
            events.append(dict(proba=name, krok=step, czas=step * run.dt, masa_przed=before,
                               masa_po=after, utrata_masy=before - after,
                               ulamek_usunietej_masy=(before - after) / before if before else np.nan))
    write_csv(out / 'pomiary.csv', measurements_rows)
    write_csv(out / 'uszkodzenia.csv', events)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_gallery(path: Path, rows: Sequence[tuple[str, Sequence[tuple[str, np.ndarray]]]],
                 *, follow: int = 0) -> None:
    columns = len(rows[0][1])
    fig, axes = plt.subplots(len(rows), columns, squeeze=False,
                             figsize=(2.2 * columns, 2 * len(rows)), layout='constrained')
    for (label, frames), row in zip(rows, axes):
        for i, ((title, state), ax) in enumerate(zip(frames, row)):
            ax.imshow(follow_orbium(state, follow) if follow else state, cmap='magma',
                      vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(title, fontsize=9)
            ax.set(xticks=[], yticks=[])
            if i == 0:
                ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=9)
    save_plot(fig, path)


def recovery_plot(path: Path, runs: Mapping[str, Run], references: Mapping[str, Run],
                  start: int) -> None:
    fig, (mass_ax, shape_ax) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout='constrained')
    for name, run in runs.items():
        ref = references[name]
        points = [(step, sample) for step, sample in run.samples.items() if step >= start - 25]
        time = [(step - start) * run.dt for step, _ in points]
        line, = mass_ax.plot(time, [mass_ratio(sample, ref.samples[step]) for step, sample in points],
                             label=name)
        shape_ax.plot(time, [sample.similarity for _, sample in points], color=line.get_color())
        event_steps = [step for step in run.before if step > start]
        if event_steps:
            mass_ax.scatter([(step - start) * run.dt for step in event_steps],
                            [mass_ratio(run.samples[step], ref.samples[step]) for step in event_steps],
                            color=line.get_color(), s=14, zorder=3)
    mass_ax.axhspan(1 - MASS_TOLERANCE, 1 + MASS_TOLERANCE, color='grey', alpha=.13)
    mass_ax.legend(fontsize=8, ncols=2)
    mass_ax.set_ylabel('Masa / masa kontroli')
    shape_ax.axhline(SHAPE_THRESHOLD, color='grey', ls=':', lw=1)
    shape_ax.set(xlabel='Czas względem początku zaburzenia', ylabel='Podobieństwo do kontroli',
                 ylim=(-.03, 1.05))
    for ax in (mass_ax, shape_ax):
        ax.axvline(0, color='grey', ls='--', lw=1)
        ax.grid(alpha=.2)
    save_plot(fig, path)
