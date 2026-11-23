from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.fft import irfft2, rfft2

# Orbium bicaudatus: stan 20x20
ORBIUM = np.array([
    [0,0,0,0,0,0,.1,.14,.1,0,0,.03,.03,0,0,.3,0,0,0,0],
    [0,0,0,0,0,.08,.24,.3,.3,.18,.14,.15,.16,.15,.09,.2,0,0,0,0],
    [0,0,0,0,0,.15,.34,.44,.46,.38,.18,.14,.11,.13,.19,.18,.45,0,0,0],
    [0,0,0,0,.06,.13,.39,.5,.5,.37,.06,0,0,0,.02,.16,.68,0,0,0],
    [0,0,0,.11,.17,.17,.33,.4,.38,.28,.14,0,0,0,0,0,.18,.42,0,0],
    [0,0,.09,.18,.13,.06,.08,.26,.32,.32,.27,0,0,0,0,0,0,.82,0,0],
    [.27,0,.16,.12,0,0,0,.25,.38,.44,.45,.34,0,0,0,0,0,.22,.17,0],
    [0,.07,.2,.02,0,0,0,.31,.48,.57,.6,.57,0,0,0,0,0,0,.49,0],
    [0,.59,.19,0,0,0,0,.2,.57,.69,.76,.76,.49,0,0,0,0,0,.36,0],
    [0,.58,.19,0,0,0,0,0,.67,.83,.9,.92,.87,.12,0,0,0,0,.22,.07],
    [0,0,.46,0,0,0,0,0,.7,.93,1,1,1,.61,0,0,0,0,.18,.11],
    [0,0,.82,0,0,0,0,0,.47,1,1,.98,1,.96,.27,0,0,0,.19,.1],
    [0,0,.46,0,0,0,0,0,.25,1,1,.84,.92,.97,.54,.14,.04,.1,.21,.05],
    [0,0,0,.4,0,0,0,0,.09,.8,1,.82,.8,.85,.63,.31,.18,.19,.2,.01],
    [0,0,0,.36,.1,0,0,0,.05,.54,.86,.79,.74,.72,.6,.39,.28,.24,.13,0],
    [0,0,0,.01,.3,.07,0,0,.08,.36,.64,.7,.64,.6,.51,.39,.29,.19,.04,0],
    [0,0,0,0,.1,.24,.14,.1,.15,.29,.45,.53,.52,.46,.4,.31,.21,.08,0,0],
    [0,0,0,0,0,.08,.21,.21,.22,.29,.36,.39,.37,.33,.26,.18,.09,0,0,0],
    [0,0,0,0,0,0,.03,.13,.19,.22,.24,.24,.23,.18,.13,.05,0,0,0,0],
    [0,0,0,0,0,0,0,0,.02,.06,.08,.09,.07,.05,.01,0,0,0,0,0],
], dtype=np.float64)


def make_initial_state(size: int) -> np.ndarray:
    if size < 64:
        raise ValueError('Rozmiar siatki musi wynosic co najmniej 64.')
    state = np.zeros((size, size), dtype=np.float64)
    height, width = ORBIUM.shape
    y, x = size // 2 - height // 2, size // 2 - width // 2
    state[y:y + height, x:x + width] = ORBIUM
    return state


def make_kernel_fft(size: int, radius: float,
                    peaks: tuple[float, ...] = (1.0,)) -> np.ndarray:
    y, x = np.meshgrid(np.arange(size) - size // 2, np.arange(size) - size // 2, indexing='ij')
    r = np.hypot(x, y) / radius
    kernel = np.zeros_like(r)
    inside = r < 1
    scaled = r[inside] * len(peaks)
    ring = scaled.astype(int)
    phase = scaled - ring
    nonzero = phase > 0
    values = np.zeros_like(phase)
    phase = phase[nonzero]
    values[nonzero] = np.asarray(peaks)[ring[nonzero]] * np.exp(
        4.0 - 1.0 / (phase * (1.0 - phase)))
    kernel[inside] = values
    kernel /= kernel.sum()
    return rfft2(np.fft.ifftshift(kernel))


def step_lenia(state: np.ndarray, kernel_fft: np.ndarray,
               mu: float, sigma: float, dt: float) -> np.ndarray:
    potential = irfft2(rfft2(state) * kernel_fft, s=state.shape)
    growth = 2.0 * np.exp(-0.5 * ((potential - mu) / sigma) ** 2) - 1.0
    return np.clip(state + dt * growth, 0.0, 1.0)


def measurements(state: np.ndarray) -> tuple[float, float, float]:
    mass = float(state.sum())
    if mass < 1e-12:
        return 0.0, float('nan'), float('nan')
    n = state.shape[0]
    angles = (2.0 * np.pi / n) * np.arange(n)
    xmoment = np.dot(state.sum(axis=0), np.exp(1j * angles))
    ymoment = np.dot(state.sum(axis=1), np.exp(1j * angles))
    cx = float((np.angle(xmoment) % (2.0 * np.pi)) * n / (2.0 * np.pi))
    cy = float((np.angle(ymoment) % (2.0 * np.pi)) * n / (2.0 * np.pi))
    return mass, cx, cy


def periodic_difference(new: float, old: float, size: int) -> float:
    return float((new - old + size / 2) % size - size / 2)


def follow_orbium(state: np.ndarray, width: int = 52, *,
                  center: tuple[float, float] | None = None) -> np.ndarray:
    n = state.shape[0]
    width = min(width, n)
    if center is None:
        _, cx, cy = measurements(state)
    else:
        cx, cy = center
    if not np.isfinite([cx, cy]).all():
        return state[n // 2 - width // 2:n // 2 + width // 2,
                     n // 2 - width // 2:n // 2 + width // 2]
    centered = np.roll(state, (int(round(n / 2 - cy)), int(round(n / 2 - cx))),
                       axis=(0, 1))
    return centered[n // 2 - width // 2:n // 2 + width // 2,
                    n // 2 - width // 2:n // 2 + width // 2]


def cut_fragment(state: np.ndarray, radius: float) -> np.ndarray:
    damaged = state.copy()
    _, cx, cy = measurements(damaged)
    n = damaged.shape[0]
    y, x = np.indices(damaged.shape)
    dx = (x - (cx + 5) + n / 2) % n - n / 2
    dy = (y - cy + n / 2) % n - n / 2
    damaged[dx**2 + dy**2 <= radius**2] = 0.0
    return damaged


def save_results(out: Path, frames: dict[int, np.ndarray],
                 rows: list[dict[str, float]], mu: float, sigma: float,
                 damaged_at: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'pomiary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['krok', 'czas', 'masa', 'cx', 'cy', 'predkosc'])
        writer.writeheader()
        writer.writerows(rows)

    steps = list(frames)
    chosen = sorted(set([steps[0], steps[len(steps)//3], steps[2*len(steps)//3], steps[-1]]))
    fig = plt.figure(figsize=(12, 7), layout='constrained')
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.7])
    for k, t in enumerate(chosen):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(follow_orbium(frames[t]), cmap='magma', vmin=0, vmax=1,
                  interpolation='nearest')
        ax.set_title(f'krok {t}')
        ax.set_xticks([])
        ax.set_yticks([])

    ax = fig.add_subplot(gs[1, :2])
    ax.plot([r['krok'] for r in rows], [r['masa'] for r in rows], color='tab:blue')
    if damaged_at >= 0:
        ax.axvline(damaged_at, ls='--', color='tab:red', label='uszkodzenie')
        ax.legend()
    ax.set(xlabel='krok symulacji', ylabel='masa = suma stanow',
           title='Masa organizmu')
    ax.grid(alpha=.25)

    ax = fig.add_subplot(gs[1, 2:])
    n = frames[0].shape[0]
    ux = uy = 0.0
    displacement = [0.0]
    for prev, current in zip(rows[:-1], rows[1:]):
        if np.isfinite([prev['cx'], current['cx'], prev['cy'], current['cy']]).all():
            ux += periodic_difference(current['cx'], prev['cx'], n)
            uy += periodic_difference(current['cy'], prev['cy'], n)
        displacement.append(float(np.hypot(ux, uy)))
    ax.plot([r['krok'] for r in rows], displacement, color='tab:green')
    ax.set(xlabel='krok symulacji', ylabel='odleglosc [komorki]',
           title='Przemieszczenie od poczatku (torus)')
    ax.grid(alpha=.25)
    fig.suptitle(f'Lenia / Orbium: mu={mu:.3f}, sigma={sigma:.3f}; '
                 'powiekszone widoki organizmu')
    fig.savefig(out / 'podglad_i_masa.png', dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Lenia: symulacja pojedynczego Orbium',
        epilog='Serie pomiarów: python lenia_experiments.py --list')
    parser.add_argument('--size', type=int, default=128, help='szerokosc i wysokosc siatki')
    parser.add_argument('--radius', type=float, default=13.0, help='promien jadra R')
    parser.add_argument('--mu', type=float, default=.15, help='centrum funkcji wzrostu')
    parser.add_argument('--sigma', type=float, default=.014, help='szerokosc funkcji wzrostu')
    parser.add_argument('--dt', type=float, default=.1, help='krok czasu (1/T)')
    parser.add_argument('--steps', type=int, default=350, help='liczba krokow')
    parser.add_argument('--stride', type=int, default=5, help='co ile krokow zapisywac klatke')
    parser.add_argument('--damage-at', type=int, default=-1, help='krok uszkodzenia, -1=brak')
    parser.add_argument('--damage-radius', type=float, default=7.0)
    parser.add_argument('--save-gif', action='store_true', help='zapisz animacje GIF')
    parser.add_argument('--no-show', action='store_true', help='nie pokazuj okna animacji')
    parser.add_argument('--out', type=Path, default=Path('wyniki_orbium'))
    args = parser.parse_args()
    if args.steps < 1 or args.stride < 1 or args.radius <= 1 or args.sigma <= 0 or args.dt <= 0:
        parser.error('Wymagane: steps>=1, stride>=1, radius>1, sigma>0, dt>0.')

    state = make_initial_state(args.size)
    kernel_fft = make_kernel_fft(args.size, args.radius)
    frames = {0: state.copy()}
    m, cx, cy = measurements(state)
    rows = [dict(krok=0, czas=0.0, masa=m, cx=cx, cy=cy, predkosc=0.0)]

    for i in range(1, args.steps + 1):
        state = step_lenia(state, kernel_fft, args.mu, args.sigma, args.dt)
        if i == args.damage_at:
            state = cut_fragment(state, args.damage_radius)
        m, new_cx, new_cy = measurements(state)
        
        
        speed = (float(np.hypot(periodic_difference(new_cx, cx, args.size),
                                 periodic_difference(new_cy, cy, args.size))) / args.dt
                 if np.isfinite([cx, cy, new_cx, new_cy]).all() else 0.0)
        rows.append(dict(krok=i, czas=i*args.dt, masa=m,
                         cx=new_cx, cy=new_cy, predkosc=speed))
        cx, cy = new_cx, new_cy
        if i % args.stride == 0 or i == args.steps:
            frames[i] = state.copy()

    save_results(args.out, frames, rows, args.mu, args.sigma, args.damage_at)
    print(f'Zapisano: {args.out / "pomiary.csv"} i {args.out / "podglad_i_masa.png"}')
    print(f'Masa poczatkowa: {rows[0]["masa"]:.2f}; '
          f'masa koncowa: {rows[-1]["masa"]:.2f}')

    if args.save_gif or not args.no_show:
        fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(9, 5),
                                               layout='constrained')
        image_full = ax_full.imshow(frames[0], cmap='magma', vmin=0, vmax=1,
                                    interpolation='nearest', animated=True)
        image_zoom = ax_zoom.imshow(follow_orbium(frames[0]), cmap='magma',
                                    vmin=0, vmax=1, interpolation='nearest',
                                    animated=True)
        for ax in (ax_full, ax_zoom):
            ax.set_xticks([])
            ax.set_yticks([])
        ax_full.set_title('Cala siatka (periodyczna)')
        ax_zoom.set_title('Powiekszenie sledzace Orbium')
        title = fig.suptitle('Orbium / krok 0')
        keys = list(frames)

        def update(frame_idx: int):
            t = keys[frame_idx]
            image_full.set_data(frames[t])
            image_zoom.set_data(follow_orbium(frames[t]))
            title.set_text(f'Orbium / krok {t} / mu={args.mu} sigma={args.sigma}')
            return image_full, image_zoom, title

        anim = FuncAnimation(fig, update, frames=len(keys), interval=65,
                             blit=True, repeat=True)
        if args.save_gif:
            location = args.out / 'orbium.gif'
            anim.save(location, writer=PillowWriter(fps=15))
            print(f'Zapisano: {location}')
        if args.no_show:
            plt.close(fig)
        else:
            plt.show()


if __name__ == '__main__':
    main()
