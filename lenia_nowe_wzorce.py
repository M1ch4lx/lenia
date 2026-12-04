"""Atlasy i animacja dla lokalnych konfiguracji Bookmatch i Third Light."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

from lenia_analysis import ACTIVE_THRESHOLD, Run, save_plot, simulate
from lenia_animation import BACKGROUND, BORDER, MUTED, TEXT, Panel, save_animation
from lenia_json import load_configuration


SIZE = 256
END = 80
SAMPLE_INTERVAL = .5
SHOTS = (0, 6, 16, 32, 56, END)
CROP = 144
LABELS = ('Bookmatch', 'Third Light · 56 kom.', 'Third Light · 64 kom.')
COLORS = ('#f5ba66', '#e88da5', '#80dace')


def save_atlas(path: Path, runs: list[Run]) -> None:
    fig = plt.figure(figsize=(14, 7.25), layout='constrained')
    grid = fig.add_gridspec(4, len(SHOTS) + 1, height_ratios=(1, 1, 1, .06),
                           width_ratios=(1.03, *[1] * len(SHOTS)))
    fig.suptitle('Bookmatch i Third Light', x=.015, ha='left', fontsize=22, fontweight='bold')

    for row, (title, color, run) in enumerate(zip(LABELS, COLORS, runs)):
        label = fig.add_subplot(grid[row, 0])
        label.set_axis_off()
        label.text(.02, .64, title.replace(' · ', '\n'), color=color, fontsize=13, fontweight='bold',
                   ha='left', va='center', transform=label.transAxes)
        side = SIZE if row == 0 else CROP
        label.text(.02, .28, f'Kadr {side} × {side}\nkomórek', color=MUTED, fontsize=10,
                   ha='left', va='center', transform=label.transAxes)
        margin = (SIZE - side) // 2
        for column, time in enumerate(SHOTS):
            ax = fig.add_subplot(grid[row, column + 1])
            state = run.frames[round(time / run.dt)]
            patch = state[margin:margin + side, margin:margin + side]
            image = ax.imshow(patch, cmap='magma', vmin=0, vmax=1, interpolation='nearest')
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(f't = {time}', fontsize=11, color=MUTED)
                if column < 2:
                    detail = ax.inset_axes((.035, .035, .36, .36))
                    crop = slice(SIZE // 2 - 22, SIZE // 2 + 22)
                    detail.imshow(state[crop, crop], cmap='magma', vmin=0, vmax=1, interpolation='nearest')
                    detail.set(xticks=[], yticks=[])
                    detail.text(.5, .04, 'zbliżenie', ha='center', va='bottom', color=MUTED,
                                fontsize=7, transform=detail.transAxes)

    scale = fig.add_subplot(grid[3, -2:])
    fig.colorbar(image, cax=scale, orientation='horizontal', ticks=(0, .5, 1), label='Stan komórki A')
    save_plot(fig, path)


def save_dynamics(path: Path, runs: list[Run]) -> None:
    fig = plt.figure(figsize=(13, 7), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=(.75, 1))
    fig.suptitle('Ekspansja i rozkład aktywności', x=.015, ha='left', fontsize=22, fontweight='bold')
    mass_ax = fig.add_subplot(grid[0, :])
    for label, color, run in zip(LABELS, COLORS, runs):
        times = np.array(list(run.samples)) * run.dt
        masses = [sample.mass / run.samples[0].mass for sample in run.samples.values()]
        mass_ax.plot(times, masses, color=color, label=label, linewidth=2)
    mass_ax.axhline(1, color=MUTED, ls=':', linewidth=1)
    mass_ax.set(xlim=(0, END), yscale='log', xlabel='Czas symulacji',
                ylabel='Masa / masa początkowa')
    mass_ax.grid(alpha=.22)
    mass_ax.legend(loc='upper left', frameon=False, ncols=3, fontsize=9)

    profiles = [np.stack([(state >= ACTIVE_THRESHOLD).sum(axis=0) for state in run.frames.values()]).T
                for run in runs]
    norm = PowerNorm(gamma=.55, vmin=0, vmax=max(profile.max() for profile in profiles))
    axes = []
    for column, (label, color, profile) in enumerate(zip(LABELS, COLORS, profiles)):
        ax = fig.add_subplot(grid[1, column], sharey=axes[0] if axes else None)
        axes.append(ax)
        half_interval = SAMPLE_INTERVAL / 2
        image = ax.imshow(profile, origin='lower', aspect='auto', cmap='magma', norm=norm,
                          interpolation='nearest',
                          extent=(-half_interval, END + half_interval, -.5, SIZE - .5))
        ax.set(xlim=(0, END), xlabel='Czas symulacji')
        ax.set_title(label, color=color, loc='left', fontsize=11)
    axes[0].set_ylabel('Kolumna siatki')
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    bar = fig.colorbar(image, ax=axes, pad=.025)
    bar.set_label('Liczba komórek w kolumnie (A ≥ 0,1)')
    save_plot(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('nowe_wzorce'))
    args = parser.parse_args()
    directory = Path(__file__).parent / 'configurations'
    patterns = (
        load_configuration(directory / 'bookmatch.json', size=SIZE),
        load_configuration(directory / 'third-light.json', size=SIZE),
        load_configuration(directory / 'third-light.json', index=1, size=SIZE),
    )
    runs = []
    for pattern in patterns:
        stride = round(SAMPLE_INTERVAL / pattern.rule.dt)
        steps = round(END / pattern.rule.dt)
        runs.append(simulate(pattern.initial, pattern.rule, steps, stride=stride,
                             capture=range(0, steps + 1, stride)))
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        'figure.facecolor': BACKGROUND, 'axes.facecolor': BACKGROUND,
        'text.color': TEXT, 'axes.labelcolor': MUTED, 'axes.edgecolor': BORDER,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'grid.color': BORDER,
    }):
        save_atlas(args.out / 'atlas.png', runs)
        save_dynamics(args.out / 'dynamika.png', runs)
    save_animation(args.out / 'porownanie.gif', 'Bookmatch i Third Light · wspólny czas symulacji', [
        Panel('Bookmatch · cała siatka', runs[0]),
        Panel('Bookmatch · zbliżenie', runs[0], follow=84),
        Panel(LABELS[1], runs[1], follow=CROP),
        Panel(LABELS[2], runs[2], follow=CROP),
    ], columns=4, interval=90)
    print(f'Zapisano wizualizacje w {args.out}')


if __name__ == '__main__':
    main()
