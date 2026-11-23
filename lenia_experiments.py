from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage

from lenia_analysis import (
    ACTIVE_THRESHOLD, Damage, Rule, Run, assess_recovery, centered_coordinates,
    mean_speed, recovery_plot, remove_fraction, save_gallery, save_plot, save_runs,
    shape_similarity, simulate, write_csv,
)
from lenia_animation import Panel, save_animation
from lenia_orbium import cut_fragment, follow_orbium, make_initial_state, measurements, periodic_difference

SIZE = 128
WARMUP = 180
FOLLOWUP = 240
BASE_RULE = Rule()
CONTROLS = 'Kontrola'
ANIMATION_START = WARMUP - 50


@dataclass
class DamageTrial:
    label: str
    events: dict[int, Damage]
    conditions: dict


def heading(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    _, x0, y0 = measurements(first)
    _, x1, y1 = measurements(last)
    size = first.shape[0]
    direction = np.array([periodic_difference(y1, y0, size), periodic_difference(x1, x0, size)])
    return direction / np.linalg.norm(direction)


def compact_cut(fraction: float, offset: tuple[float, float] = (0, 0)) -> Damage:
    def apply(state: np.ndarray) -> np.ndarray:
        y, x = centered_coordinates(state)
        return remove_fraction(state, (y - offset[0])**2 + (x - offset[1])**2, fraction)
    return apply


def damage_frames(run: Run, width: int = 52) -> list[tuple[str, np.ndarray]]:
    first, last = min(run.before), max(run.before)
    before = run.before[first]
    _, cx, cy = measurements(before)
    return [
        ('Przed', follow_orbium(before, width, center=(cx, cy))),
        ('Po pierwszym cięciu', follow_orbium(run.frames[first], width, center=(cx, cy))),
        *[(f'+{delay * run.dt:g} od ostatniego', follow_orbium(run.frames[last + delay], width))
          for delay in (30, 120, FOLLOWUP)],
    ]


def damage_series(initial: np.ndarray, rule: Rule, trials: list[DamageTrial], animated: tuple[str, ...] = ()
                  ) -> tuple[Run, dict[str, Run], list[dict]]:
    last_step = max(max(trial.events) for trial in trials) + FOLLOWUP
    capture = set(range(0, last_step + 1, 5))
    for trial in trials:
        capture.update(trial.events)
        capture.update(max(trial.events) + delay for delay in (30, 120, FOLLOWUP))
    control = simulate(initial, rule, last_step, capture=sorted(capture))
    runs, summary = {}, []
    for trial in trials:
        first, last = min(trial.events), max(trial.events)
        end = last + FOLLOWUP
        shots = {first, last + 30, last + 120, end}
        if trial.label in animated:
            shots.update(range(ANIMATION_START, end + 1, 5))
            shots.update(trial.events)
        run = simulate(initial, rule, end, damage=trial.events, reference=control, capture=sorted(shots))
        runs[trial.label] = run
        mass_before = run.before[first].sum()
        lost = 1 - run.samples[first].mass / mass_before if mass_before else np.nan
        effective_cuts = sum(float(state.sum()) - run.samples[step].mass > 1e-12
                             for step, state in run.before.items())
        summary.append(dict(proba=trial.label, **trial.conditions, krok_pierwszego=first,
                            krok_ostatniego=last, liczba_planowanych_ciec=len(trial.events),
                            liczba_wykonanych_ciec=effective_cuts,
                            ulamek_usunietej_masy_pierwsze_ciecie=lost,
                            **assess_recovery(run, control, last)))
    return control, runs, summary


def recovery_panel(title: str, run: Run, row: dict, after: int, width: int = 52) -> Panel:
    delay = row['czas_do_regeneracji']
    confirmed = after + round(delay / run.dt) if delay is not None else None
    return Panel(title, run, follow=width, recovered_at=confirmed)


def save_damage_series(out: Path, trials: list[DamageTrial], shown: list[str], *,
                       title: str, animated: tuple[str, ...]) -> list[dict]:
    control, runs, summary = damage_series(make_initial_state(SIZE), BASE_RULE, trials, animated)
    save_runs(out, {CONTROLS: control, **runs})
    write_csv(out / 'podsumowanie.csv', summary)
    selected = {label: runs[label] for label in shown}
    recovery_plot(out / 'przebiegi.png', selected, dict.fromkeys(selected, control), WARMUP)
    save_gallery(out / 'ksztalty.png', [(label, damage_frames(run)) for label, run in selected.items()])
    if animated:
        rows = {row['proba']: row for row in summary}
        panels = [Panel('Kontrola bez cięcia', control, follow=52)]
        for label in animated:
            run = runs[label]
            panels.append(recovery_panel(label, run, rows[label], max(run.before)))
        end = max(max(panel.run.frames) * panel.run.dt for panel in panels[1:])
        save_animation(out / 'animacja.gif', title, panels, columns=len(panels),
                       start=ANIMATION_START * BASE_RULE.dt, end=end)
    return summary


def damage_radius(out: Path, seed: int, *, gifs: bool = True) -> None:
    trials = [
        DamageTrial(f'r = {r:g}', {WARMUP: lambda state, r=r: cut_fragment(state, r)},
                    dict(promien=r))
        for r in (1, 2, 2.25, 2.5, 2.75, 3, 4, 5, 6, 7, 8)
    ]
    save_damage_series(out, trials, ['r = 2', 'r = 2.25', 'r = 2.5', 'r = 3', 'r = 7'],
                       title='Promień cięcia · Orbium bicaudatus',
                       animated=('r = 2.25', 'r = 2.5') if gifs else ())


def damage_location(out: Path, seed: int, *, gifs: bool = True) -> None:
    initial = make_initial_state(SIZE)
    before = simulate(initial, BASE_RULE, WARMUP, capture=(WARMUP - 10, WARMUP)).frames
    forward = heading(before[WARMUP - 10], before[WARMUP])
    side = np.array([-forward[1], forward[0]])
    locations = {'Środek': np.zeros(2), 'Przód': 6 * forward, 'Tył': -6 * forward,
                 'Lewy bok': 6 * side, 'Prawy bok': -6 * side}
    trials = [
        DamageTrial(f'{place}, {fraction:.1%}', {WARMUP: compact_cut(fraction, tuple(offset))},
                    dict(miejsce=place, cel_usuniecia=fraction))
        for fraction in (.02, .05, .075, .10) for place, offset in locations.items()
    ]
    save_damage_series(out, trials, [f'{place}, 5.0%' for place in locations],
                       title='Miejsce cięcia · ubytek 5% masy',
                       animated=('Środek, 5.0%', 'Tył, 5.0%') if gifs else ())


def damage_geometry(out: Path, seed: int, *, gifs: bool = True) -> None:
    initial = make_initial_state(SIZE)
    before = simulate(initial, BASE_RULE, WARMUP, capture=(WARMUP - 10, WARMUP)).frames
    forward = heading(before[WARMUP - 10], before[WARMUP])

    def transverse_strip(state: np.ndarray, fraction: float) -> np.ndarray:
        y, x = centered_coordinates(state)
        return remove_fraction(state, np.abs(y * forward[0] + x * forward[1]), fraction)

    trials = []
    random_ranks = np.random.default_rng(seed).random((8, SIZE, SIZE))
    fractions = (.025, .05, .075, .10, .125)
    for fraction in fractions:
        for geometry, cut in [
            ('Dysk', compact_cut(fraction)),
            ('Pas', lambda state, f=fraction: transverse_strip(state, f)),
        ]:
            trials.append(DamageTrial(f'{geometry}, {fraction:.1%}', {WARMUP: cut},
                                      dict(geometria=geometry, cel_usuniecia=fraction)))
        for i, priorities in enumerate(random_ranks, start=1):
            cut = lambda state, p=priorities, f=fraction: remove_fraction(state, p, f)
            trials.append(DamageTrial(f'Losowo {i}, {fraction:.1%}', {WARMUP: cut},
                                      dict(geometria='Losowo', cel_usuniecia=fraction,
                                           powtorzenie=i, ziarno=seed)))
    rows = save_damage_series(out, trials, ['Dysk, 5.0%', 'Pas, 5.0%', 'Losowo 1, 5.0%', 'Losowo 2, 5.0%'],
                              title='Geometria uszkodzenia · ubytek 5% masy',
                              animated=('Dysk, 5.0%', 'Pas, 5.0%', 'Losowo 1, 5.0%') if gifs else ())
    rates = []
    for fraction in fractions:
        for geometry in ('Dysk', 'Pas', 'Losowo'):
            group = [row for row in rows if row['geometria'] == geometry
                     and row['cel_usuniecia'] == fraction]
            recovered = sum(row['regeneracja'] for row in group)
            rates.append(dict(geometria=geometry, cel_usuniecia=fraction, liczba_prob=len(group),
                              liczba_regeneracji=recovered, udzial_regeneracji=recovered / len(group)))
    write_csv(out / 'czestosc_regeneracji.csv', rates)
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for geometry, marker in zip(('Dysk', 'Pas', 'Losowo'), ('o', 's', '^')):
        group = [row for row in rates if row['geometria'] == geometry]
        ax.plot([100 * row['cel_usuniecia'] for row in group],
                [100 * row['udzial_regeneracji'] for row in group],
                marker=marker, label=f'{geometry} (n = {group[0]["liczba_prob"]} na poziom)')
    ax.set(xlabel='Usunięta masa [%]', ylabel='Próby z regeneracją [%]', xticks=np.array(fractions) * 100)
    ax.grid(alpha=.2)
    ax.legend()
    save_plot(fig, out / 'czestosc.png')


def repeated_damage(out: Path, seed: int, *, gifs: bool = True) -> None:
    trials = []
    for fraction in (.02, .035):
        cut = compact_cut(fraction, (0, 5))
        trials.append(DamageTrial(f'Jedno cięcie, {fraction:.1%}', {WARMUP: cut},
                                  dict(cel_usuniecia=fraction)))
        for interval in (5, 10, 20, 40, 80):
            events = {WARMUP + i * interval: cut for i in range(6)}
            trials.append(DamageTrial(f'Co {interval / 10:g} t, {fraction:.1%}', events,
                                      dict(odstep_kroki=interval, cel_usuniecia=fraction)))
    save_damage_series(out, trials, [trial.label for trial in trials if trial.conditions['cel_usuniecia'] == .035],
                       title='Powtarzane cięcia · ubytek 3,5% na cięcie',
                       animated=('Co 0.5 t, 3.5%', 'Co 2 t, 3.5%') if gifs else ())


BEHAVIORS = ('Zanik', 'Ekspansja', 'Trwały ruch', 'Trwały stacjonarny', 'Niestabilny')
BEHAVIOR_COLORS = ('#242138', '#df784e', '#246a9a', '#3c9069', '#cbab55')


def behavior(run: Run, rule: Rule) -> dict:
    end = max(run.samples)
    tail_start = end - 80
    tail = [sample for step, sample in run.samples.items() if step >= tail_start]
    final = tail[-1]
    mass_spread = np.ptp([sample.mass for sample in tail]) / final.mass if final.mass else np.nan
    speed = mean_speed(tail)
    similarity = shape_similarity(run.frames[end], run.frames[tail_start], rule.radius)
    if final.mass < 1e-8:
        label = BEHAVIORS[0]
    elif final.area >= .12 * run.frames[end].size:
        label = BEHAVIORS[1]
    elif mass_spread <= .20 and similarity >= .75:
        label = BEHAVIORS[2] if speed >= .5 else BEHAVIORS[3]
    else:
        label = BEHAVIORS[4]
    return dict(zachowanie=label, masa_poczatkowa=run.samples[0].mass, masa_koncowa=final.mass,
                aktywne_komorki=final.area, predkosc_koncowa=speed,
                wzgledny_zakres_masy=mass_spread, podobienstwo_w_oknie=similarity)


def parameter_map(out: Path, seed: int, *, gifs: bool = True) -> None:
    mus = np.array([.125, .13, .135, .14, .145, .15, .155, .16, .165, .17, .175])
    sigmas = np.array([.008, .011, .014, .017, .020, .023, .026, .029, .032])
    initial = make_initial_state(SIZE)
    runs, summary, representatives = {}, [], {}
    for sigma in sigmas:
        for mu in mus:
            rule = replace(BASE_RULE, mu=mu, sigma=sigma)
            label = f'mu={mu:.3f}, sigma={sigma:.3f}'
            run = simulate(initial, rule, 400, stride=10, capture=(80, 200, 320, 400))
            stats = behavior(run, rule)
            runs[label] = run
            summary.append(dict(proba=label, mu=mu, sigma=sigma, **stats))
            representatives.setdefault(stats['zachowanie'], (label, rule, run))
    save_runs(out, runs)
    write_csv(out / 'podsumowanie.csv', summary)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained')
    grid_shape = (len(sigmas), len(mus))
    counts = np.array([BEHAVIORS.index(row['zachowanie']) for row in summary]).reshape(grid_shape)
    colors = ListedColormap(BEHAVIOR_COLORS)
    axes[0].pcolormesh(mus, sigmas, counts, cmap=colors,
                       norm=BoundaryNorm(np.arange(len(BEHAVIORS) + 1) - .5, colors.N))
    axes[0].set_title('Zachowanie po 40 t')
    legend = [Patch(color=color, label=label) for label, color in zip(BEHAVIORS, colors.colors)
              if label in representatives]
    legend.append(Line2D([], [], marker='o', linestyle='none', markerfacecolor='none',
                         markeredgecolor='#242138', label='Parametry Orbium'))
    axes[0].legend(handles=legend,
                   loc='upper center', bbox_to_anchor=(.5, -.16), ncols=2, fontsize=7)
    mass = np.array([row['masa_koncowa'] for row in summary]).reshape(grid_shape)
    speed = np.array([row['predkosc_koncowa'] for row in summary]).reshape(grid_shape)
    for ax, data, title in zip(axes[1:], (np.log10(1 + mass), np.where(counts == 1, np.nan, speed)),
                               ('log₁₀(1 + masa końcowa)', 'Prędkość środka masy [komórki/t]')):
        fig.colorbar(ax.pcolormesh(mus, sigmas, data, cmap='viridis'), ax=ax)
        ax.set_title(title)
    for ax in axes:
        ax.set(xlabel='μ', ylabel='σ')
        ax.scatter([BASE_RULE.mu], [BASE_RULE.sigma], s=30, facecolors='none', edgecolors='white')
    save_plot(fig, out / 'mapa.png')
    save_gallery(out / 'ksztalty.png', [
        (f'{kind}\n{label}', [(f't = {step / 10:g}', run.frames[step]) for step in (80, 200, 400)])
        for kind, (label, _, run) in representatives.items()
    ])
    if gifs:
        panels = []
        for kind, (_, rule, _) in representatives.items():
            rule = BASE_RULE if kind == 'Trwały ruch' else rule
            run = simulate(initial, rule, 400, capture=range(0, 401, 5))
            title = f'{kind} · μ {rule.mu:.3f}, σ {rule.sigma:.3f}'
            panels.append(Panel(title, run, follow=0 if kind == 'Ekspansja' else 52))
        save_animation(out / 'animacja.gif', 'Mapa parametrów · wybrane przebiegi', panels)


def parameter_impulse(out: Path, seed: int, *, gifs: bool = True) -> None:
    initial = make_initial_state(SIZE)
    control = simulate(initial, BASE_RULE, 500, capture=range(0, 501, 5))
    runs, summary = {}, []
    animated = ('Δμ -0.010, 4 t', 'Δμ +0.020, 4 t') if gifs else ()
    for duration in (10, 40, 80):
        for delta in (-.02, -.01, -.005, .005, .01, .02):
            end = WARMUP + duration
            label = f'Δμ {delta:+.3f}, {duration / 10:g} t'
            shots = (WARMUP, end, end + 60, end + FOLLOWUP)
            capture = range(ANIMATION_START, end + FOLLOWUP + 1, 5) if label in animated else shots
            run = simulate(initial, BASE_RULE, end + FOLLOWUP, reference=control,
                           impulse=(WARMUP, end, BASE_RULE.mu + delta),
                           capture=capture)
            runs[label] = run
            summary.append(dict(proba=label, start=WARMUP, koniec=end, zmiana_mu=delta,
                                masa_po_impulsie=run.samples[end].mass,
                                **assess_recovery(run, control, end)))
    save_runs(out, {CONTROLS: control, **runs})
    write_csv(out / 'podsumowanie.csv', summary)
    shown = {label: run for label, run in runs.items() if label.endswith(', 4 t')}
    recovery_plot(out / 'przebiegi.png', shown, dict.fromkeys(shown, control), WARMUP)
    impulse_end = WARMUP + 40
    shots = (WARMUP, impulse_end, impulse_end + 60, impulse_end + FOLLOWUP)
    save_gallery(out / 'ksztalty.png', [
        (label, [(title, run.frames[step]) for title, step in zip(
            ('Przed zmianą μ', 'Koniec impulsu', '6 t później', '24 t później'), shots)])
        for label, run in list(shown.items())[::2]
    ], follow=52)
    if gifs:
        rows = {row['proba']: row for row in summary}
        panels = [Panel('Kontrola bez impulsu', control, follow=52)]
        panels.extend(recovery_panel(label, runs[label], rows[label], impulse_end) for label in animated)
        save_animation(out / 'animacja.gif', 'Chwilowa zmiana parametru μ', panels,
                       start=ANIMATION_START * BASE_RULE.dt,
                       end=(impulse_end + FOLLOWUP) * BASE_RULE.dt,
                       cues={WARMUP * BASE_RULE.dt: 'Początek impulsu',
                             impulse_end * BASE_RULE.dt: 'Powrót do μ = 0.15'})


def component_count(state: np.ndarray) -> int:
    labels, count = ndimage.label(state >= ACTIVE_THRESHOLD)
    parents = list(range(count + 1))

    def root(label: int) -> int:
        while label != parents[label]:
            label = parents[label]
        return label

    for a, b in [*zip(labels[0], labels[-1]), *zip(labels[:, 0], labels[:, -1])]:
        if a and b:
            parents[root(a)] = root(b)
    sizes = np.zeros(count + 1, dtype=int)
    for label, cells in enumerate(np.bincount(labels.ravel())[1:], start=1):
        sizes[root(label)] += cells
    return int(np.count_nonzero(sizes >= 8))


def collisions(out: Path, seed: int, *, gifs: bool = True) -> None:
    initial = make_initial_state(SIZE)
    born = simulate(initial, BASE_RULE, WARMUP, capture=(WARMUP - 10, WARMUP)).frames
    state = born[WARMUP]
    direction = heading(born[WARMUP - 10], state)
    perpendicular = np.array([-direction[1], direction[0]])
    _, cx, cy = measurements(state)
    state = np.roll(state, (SIZE // 2 - round(cy), SIZE // 2 - round(cx)), axis=(0, 1))
    _, center_x, center_y = measurements(state)
    center = np.array([center_y, center_x])
    steps = 120
    reference = simulate(state, BASE_RULE, steps, capture=range(0, steps + 1, 5))
    runs, rows, summary = {}, [], []
    fig, (delta_ax, mass_ax) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout='constrained')
    for offset in (0, 5, 10, 15, 21, 38):
        shift = np.rint(28 * direction + offset / 2 * perpendicular).astype(int)

        def pair(solo: np.ndarray) -> np.ndarray:
            left = np.roll(solo, -shift, axis=(0, 1))
            right = np.roll(np.rot90(solo, 2), shift, axis=(0, 1))
            return np.clip(left + right, 0, 1)

        label = f'Mijanie {offset} kom.'
        run = simulate(pair(state), BASE_RULE, steps, capture=range(0, steps + 1, 5))
        runs[label] = run
        data = []
        for step, frame in run.frames.items():
            independent = pair(reference.frames[step])
            ref_mass = 2 * reference.samples[step].mass
            data.append(dict(proba=label, krok=step, czas=step * BASE_RULE.dt,
                             odchylenie_L1=float(np.abs(frame - independent).sum() / ref_mass),
                             masa_pary=run.samples[step].mass, masa_kontroli=ref_mass,
                             skladniki=component_count(frame), skladniki_kontroli=component_count(independent)))
        rows.extend(data)
        summary.append(dict(proba=label, nominalne_mijanie=offset,
                            zmierzone_mijanie=abs(float((SIZE - 1 + 2*shift - 2*center) @ perpendicular)),
                            max_odchylenie_L1=max(row['odchylenie_L1'] for row in data),
                            masa_koncowa=data[-1]['masa_pary'],
                            masa_koncowa_kontroli=data[-1]['masa_kontroli'],
                            skladniki_koncowe=data[-1]['skladniki']))
        time = [row['czas'] for row in data]
        delta_ax.plot(time, [row['odchylenie_L1'] for row in data], label=label)
        mass_ax.plot(time, [row['masa_pary'] / row['masa_kontroli'] for row in data])
    delta_ax.legend(ncols=2, fontsize=8)
    delta_ax.set_ylabel('Odchylenie L1 / masa kontroli')
    mass_ax.set(xlabel='Czas symulacji', ylabel='Masa pary / masa kontroli')
    for ax in (delta_ax, mass_ax):
        ax.grid(alpha=.2)
    save_plot(fig, out / 'przebiegi.png')
    save_runs(out, runs)
    write_csv(out / 'oddzialywanie.csv', rows)
    write_csv(out / 'podsumowanie.csv', summary)
    save_gallery(out / 'ksztalty.png', [
        (label, [(f't = {step / 10:g}', run.frames[step])
                 for step in (0, 35, 50, 80, 120)])
        for label, run in runs.items()
    ])
    if gifs:
        save_animation(out / 'animacja.gif', 'Zderzenia dwóch Orbium', [
            Panel(label, run) for label, run in runs.items()
        ], interval=160)


def seed_shapes(out: Path, seed: int, *, gifs: bool = True) -> None:
    orbium = make_initial_state(SIZE)
    mass = orbium.sum()
    y, x = np.ogrid[-SIZE // 2:SIZE // 2, -SIZE // 2:SIZE // 2]

    def blobs(centers: list[tuple[float, float]], width: float) -> np.ndarray:
        return sum(np.exp(-((y - cy)**2 + (x - cx)**2) / (2 * width**2)) for cy, cx in centers)

    radial = np.hypot(y, x)
    seeds = {
        'Orbium': orbium,
        'Dysk Gaussa': blobs([(0, 0)], 4.4),
        'Mały pierścień': np.exp(-.5 * ((radial - 4) / 1.2)**2),
        'Duży pierścień': np.exp(-.5 * ((radial - 7) / 1.8)**2),
        'Dwa płaty': blobs([(-3, 0), (3, 0)], 3),
        'Trzy płaty': blobs([(-5, 0), (2.5, -4.3), (2.5, 4.3)], 2.5),
        'Krzyż': blobs([(0, 0), (-6, 0), (6, 0), (0, -6), (0, 6)], 2.3),
        'Asymetryczny łuk': blobs([(-5, 0), (-2, 5), (4, 5), (7, 0)], 2.3),
    }
    shots = (0, 10, 50, 160, 320, 400)
    capture = range(0, 401, 5) if gifs else shots
    runs, rows = {}, []
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    for label, shape in seeds.items():
        state = shape * (mass / shape.sum())
        run = simulate(state, BASE_RULE, 400, capture=capture)
        runs[label] = run
        rows.append(dict(proba=label, **behavior(run, BASE_RULE)))
        ax.plot(np.array(list(run.samples)) * run.dt, [sample.mass for sample in run.samples.values()],
                label=label)
    ax.set(xlabel='Czas symulacji', ylabel='Masa')
    ax.legend(ncols=2, fontsize=8)
    ax.grid(alpha=.2)
    save_plot(fig, out / 'przebiegi.png')
    save_runs(out, runs)
    write_csv(out / 'podsumowanie.csv', rows)
    save_gallery(out / 'ksztalty.png', [
        (label, [(f't = {step / 10:g}', run.frames[step]) for step in shots])
        for label, run in runs.items()
    ], follow=52)
    if gifs:
        save_animation(out / 'animacja.gif', 'Kształty początkowe o jednakowej masie', [
            Panel(label, run, follow=52) for label, run in runs.items()
        ], columns=4)


def decode_pattern(encoded: str) -> np.ndarray:
    rows = []
    for line in encoded.rstrip('!').split('$'):
        row = []
        for count, token in re.findall(r'(\d*)([p-y][A-X]|[A-X.bo])', line):
            if token in ('.', 'b'):
                intensity = 0
            elif token == 'o':
                intensity = 255
            elif len(token) == 1:
                intensity = ord(token) - ord('A') + 1
            else:
                intensity = 24 * (ord(token[0]) - ord('p')) + ord(token[1]) - ord('A') + 25
            row.extend([intensity / 255] * int(count or '1'))
        rows.append(row)
    state = np.zeros((SIZE, SIZE))
    top = (SIZE - len(rows)) // 2
    left = (SIZE - max(map(len, rows))) // 2
    for offset, row in enumerate(rows):
        state[top + offset, left:left + len(row)] = row
    return state


def pattern_catalog(out: Path, seed: int, *, gifs: bool = True) -> None:
    path = Path(__file__).parent / 'dane' / 'wzorce_chan.json'
    catalog = json.loads(path.read_text(encoding='utf-8'))
    patterns = [('Orbium bicaudatus', make_initial_state(SIZE), BASE_RULE)]
    for entry in catalog:
        p = entry['params']
        rule = Rule(radius=p['R'], mu=p['m'], sigma=p['s'], dt=1 / p['T'],
                    peaks=tuple(float(Fraction(peak)) for peak in p['b'].split(',')))
        patterns.append((entry['name'], decode_pattern(entry['cells']), rule))
    all_runs, all_rows, selected, references, gallery = {}, [], {}, {}, []
    panels = []
    for name, initial, rule in patterns:
        trials = [DamageTrial(f'{name}, {fraction:.0%}', {WARMUP: compact_cut(fraction)},
                              dict(wzorzec=name, cel_usuniecia=fraction, R=rule.radius, mu=rule.mu,
                                   sigma=rule.sigma, dt=rule.dt, pierscienie=repr(rule.peaks)))
                  for fraction in (.05, .10, .20, .35)]
        label = f'{name}, 20%'
        control, runs, summary = damage_series(initial, rule, trials, (label,) if gifs else ())
        all_runs.update({f'{name}, kontrola': control, **runs})
        all_rows.extend(summary)
        selected[name] = runs[label]
        references[name] = control
        gallery.append((name, damage_frames(selected[name], width=60)))
        if gifs:
            row = next(row for row in summary if row['proba'] == label)
            pair = [Panel(f'{name} · kontrola', control, follow=60),
                    recovery_panel(f'{name} · cięcie 20%', runs[label], row, WARMUP, width=60)]
            panels.extend(pair)
            filename = name.lower().replace(' ', '-') + '.gif'
            save_animation(out / filename, name, pair, start=ANIMATION_START * rule.dt)
    save_runs(out, all_runs)
    write_csv(out / 'podsumowanie.csv', all_rows)
    recovery_plot(out / 'przebiegi.png', selected, references, WARMUP)
    save_gallery(out / 'ksztalty.png', gallery)
    if gifs:
        save_animation(out / 'animacja.gif', 'Trzy wzory Lenii · centralne cięcie 20%', panels,
                       columns=2, start=ANIMATION_START * BASE_RULE.dt)


def time_step(out: Path, seed: int, *, gifs: bool = True) -> None:
    initial = make_initial_state(SIZE)
    runs, rows = {}, []
    physical_time = 40
    intervals = (.025, .05, .1, .125, .2, .25, .5, 1)
    ref_dt = BASE_RULE.dt
    ref_stride = round(1 / ref_dt)
    ref_steps = physical_time * ref_stride
    ref_run = simulate(initial, replace(BASE_RULE, dt=ref_dt), ref_steps,
                       stride=ref_stride, capture=range(0, ref_steps + 1, ref_stride))
    fig, (mass_ax, shape_ax) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout='constrained')
    for dt in intervals:
        label = f'Δt = {dt:g}'
        stride = round(1 / dt)
        steps = physical_time * stride
        run = ref_run if dt == ref_dt else simulate(
            initial, replace(BASE_RULE, dt=dt), steps, stride=stride, capture=range(0, steps + 1, stride))
        for step, sample in run.samples.items():
            ref_frame = ref_run.frames[round(step * dt / ref_dt)]
            score = shape_similarity(run.frames[step], ref_frame, BASE_RULE.radius)
            run.samples[step] = replace(sample, similarity=score)
        runs[label] = run
        final = run.samples[steps]
        tail = [sample for step, sample in run.samples.items() if (steps - step) * dt < 5]
        rows.append(dict(proba=label, dt=dt, liczba_krokow=steps, masa_koncowa=final.mass,
                         podobienstwo_koncowe=final.similarity, predkosc_koncowa=mean_speed(tail)))
        time = np.array(list(run.samples)) * dt
        line, = mass_ax.plot(time, [sample.mass for sample in run.samples.values()], label=label)
        shape_ax.plot(time, [sample.similarity for sample in run.samples.values()], color=line.get_color())
    mass_ax.set_ylabel('Masa')
    mass_ax.legend(ncols=3, fontsize=8)
    shape_ax.set(xlabel='Czas symulacji', ylabel=f'Podobieństwo do Δt = {ref_dt:g}', ylim=(-.03, 1.05))
    for ax in (mass_ax, shape_ax):
        ax.grid(alpha=.2)
    save_plot(fig, out / 'przebiegi.png')
    save_runs(out, runs)
    write_csv(out / 'podsumowanie.csv', rows)
    save_gallery(out / 'ksztalty.png', [
        (f'Δt = {dt:g}', [(f't = {t:g}', runs[f'Δt = {dt:g}'].frames[round(t / dt)])
                           for t in (0, 5, 15, 40)])
        for dt in (.025, .1, .25, .5, 1)
    ], follow=52)
    if gifs:
        save_animation(out / 'animacja.gif', 'Krok numeryczny Δt · wspólny czas symulacji', [
            Panel(label, run, follow=52) for label, run in runs.items()
        ], columns=4, interval=140)


EXPERIMENTS = {
    'prog-uszkodzen': (damage_radius, 'próg regeneracji dla cięcia o rosnącym promieniu'),
    'miejsce-uszkodzenia': (damage_location, 'przód, tył, środek i boki przy tej samej utracie masy'),
    'geometria-uszkodzenia': (damage_geometry, 'dysk, pas i ubytki losowe o tej samej wielkości'),
    'powtarzane-uszkodzenia': (repeated_damage, 'wpływ odstępu między kolejnymi cięciami'),
    'mapa-parametrow': (parameter_map, 'klasyfikacja zachowań na siatce parametrów mu i sigma'),
    'impuls-parametrow': (parameter_impulse, 'odbudowa po chwilowej zmianie mu'),
    'zderzenia': (collisions, 'oddziaływanie pary Orbium przy różnym przesunięciu torów'),
    'ziarna': (seed_shapes, 'ewolucja stanów początkowych o jednakowej masie'),
    'katalog': (pattern_catalog, 'porównanie regeneracji trzech wzorów z katalogu Lenii'),
    'krok-czasu': (time_step, 'wpływ kroku numerycznego przy tym samym czasie symulacji'),
}


def main() -> None:
    parser = argparse.ArgumentParser(description='Lenia — serie eksperymentów i analiza wyników.')
    parser.add_argument('eksperyment', nargs='*', metavar='NAZWA', help='nazwy serii lub „all”')
    parser.add_argument('--list', action='store_true', help='wypisz dostępne serie')
    parser.add_argument('--out', type=Path, default=Path('wyniki_eksperymentow'),
                        help='katalog nadrzędny wyników')
    parser.add_argument('--seed', type=int, default=2026, help='ziarno dla losowych ubytków')
    parser.add_argument('--no-gif', action='store_true', help='pomiń tworzenie animacji GIF')
    args = parser.parse_args()
    if args.list:
        for name, (_, description) in EXPERIMENTS.items():
            print(f'{name:<23} {description}')
        return
    names = args.eksperyment
    if names == ['all']:
        names = list(EXPERIMENTS)
    if not names:
        parser.error('Podaj nazwę serii, „all” lub użyj --list.')
    unknown = [name for name in names if name not in EXPERIMENTS]
    if unknown:
        parser.error(f'Nieznane serie: {", ".join(unknown)}. Dostępne nazwy wyświetla --list.')
    if args.seed < 0:
        parser.error('--seed musi być liczbą nieujemną.')
    for name in dict.fromkeys(names):
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        print(f'Uruchamiam {name}', flush=True)
        experiment, _ = EXPERIMENTS[name]
        experiment(out, args.seed, gifs=not args.no_gif)
        print(f'Wyniki w {out}', flush=True)


if __name__ == '__main__':
    main()
