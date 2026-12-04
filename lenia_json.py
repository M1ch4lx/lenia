"""Symulacja wzoru Lenii z pliku JSON w formacie animals.json (Chan)."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from lenia_analysis import Rule, save_runs, simulate
from lenia_animation import Panel, save_animation
from lenia_experiments import decode_pattern  # dekoduje RLE na siatkę 128x128

parser = argparse.ArgumentParser()
parser.add_argument('json', type=Path)
parser.add_argument('--index', type=int, default=0, help='który wpis z listy w pliku')
parser.add_argument('--size', type=int, default=256, help='rozmiar siatki (>=128)')
parser.add_argument('--steps', type=int, default=800)
parser.add_argument('--stride', type=int, default=4, help='co ile kroków klatka GIF')
parser.add_argument('--out', type=Path, default=Path('wyniki_json'))
args = parser.parse_args()

entry = json.loads(args.json.read_text(encoding='utf-8'))[args.index]
p = entry['params']
if p.get('kn', 1) != 1 or p.get('gn', 1) != 1:
    parser.error('obsługiwane tylko kn=1 (jądro wykładnicze) i gn=1 (wzrost gaussowski)')
if args.size < 128:
    parser.error('--size musi wynosić co najmniej 128')
rule = Rule(radius=p['R'], mu=p['m'], sigma=p['s'], dt=1 / p['T'],
            peaks=tuple(float(Fraction(b)) for b in p['b'].split(',')))
pad = (args.size - 128) // 2
initial = np.pad(decode_pattern(entry['cells']), (pad, args.size - 128 - pad))

run = simulate(initial, rule, args.steps, stride=args.stride,
               capture=range(0, args.steps + 1, args.stride))
args.out.mkdir(parents=True, exist_ok=True)
save_runs(args.out, {entry['name']: run})
save_animation(args.out / 'animacja.gif', f"{entry['name']} ({entry['code']})",
               [Panel(f'{args.size}×{args.size}, zoom 128', run, follow=128)])
masses = [s.mass for s in run.samples.values()]
print(f'{rule}\nmasa: start {masses[0]:.1f}, koniec {masses[-1]:.1f}, '
      f'min {min(masses):.1f}, max {max(masses):.1f}\nzapisano w {args.out}/')
