"""Symulacja wzoru Lenii z pliku JSON w formacie animals.json (Chan)."""

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from lenia_analysis import Rule, save_runs, simulate
from lenia_animation import Panel, save_animation
from lenia_experiments import decode_pattern  # dekoduje RLE na siatkę 128x128


@dataclass(frozen=True)
class Configuration:
    name: str
    code: str
    rule: Rule
    initial: np.ndarray


def load_configuration(path: Path, index: int = 0, size: int = 256) -> Configuration:
    if size < 128:
        raise ValueError('--size musi wynosić co najmniej 128')
    entry = json.loads(path.read_text(encoding='utf-8'))[index]
    p = entry['params']
    if p.get('kn', 1) != 1 or p.get('gn', 1) != 1:
        raise ValueError('obsługiwane tylko kn=1 (jądro wykładnicze) i gn=1 (wzrost gaussowski)')
    rule = Rule(radius=p['R'], mu=p['m'], sigma=p['s'], dt=1 / p['T'],
                peaks=tuple(float(Fraction(b)) for b in p['b'].split(',')))
    pad = (size - 128) // 2
    initial = np.pad(decode_pattern(entry['cells']), (pad, size - 128 - pad))
    return Configuration(entry['name'], entry['code'], rule, initial)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('json', type=Path)
    parser.add_argument('--index', type=int, default=0, help='który wpis z listy w pliku')
    parser.add_argument('--size', type=int, default=256, help='rozmiar siatki (>=128)')
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--stride', type=int, default=4, help='co ile kroków klatka GIF')
    parser.add_argument('--out', type=Path, default=Path('wyniki_json'))
    args = parser.parse_args()
    try:
        pattern = load_configuration(args.json, args.index, args.size)
    except (OSError, ValueError, IndexError) as error:
        parser.error(str(error))

    run = simulate(pattern.initial, pattern.rule, args.steps, stride=args.stride,
                   capture=range(0, args.steps + 1, args.stride))
    args.out.mkdir(parents=True, exist_ok=True)
    save_runs(args.out, {pattern.name: run})
    save_animation(args.out / 'animacja.gif', f'{pattern.name} ({pattern.code})',
                   [Panel(f'{args.size}×{args.size}, zoom 128', run, follow=128)])
    masses = [s.mass for s in run.samples.values()]
    print(f'{pattern.rule}\nmasa: start {masses[0]:.1f}, koniec {masses[-1]:.1f}, '
          f'min {min(masses):.1f}, max {max(masses):.1f}\nzapisano w {args.out}/')


if __name__ == '__main__':
    main()
