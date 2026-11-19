"""Read-only organization audit; no scientific dependencies or data required."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
RELOCATED = {
    'methods/grounding/src/reflect.py': 3,
    'methods/grounding/src/route.py': 3,
    'methods/psii/src/psii.py': 3,
    'evaluation/scoring/score_v6.py': 2,
}


def main():
    failures = []
    rows = list(csv.DictReader((ROOT / 'experiments/import_manifest.csv').open()))
    script_moves = list(csv.DictReader((ROOT / 'experiments/script_moves.csv').open()))
    notebooks = set()
    for row in rows:
        target = ROOT / row['destination']
        if not target.is_file():
            failures.append(f'Missing imported file: {target}')
            continue
        data = target.read_bytes()
        if row['destination'] in RELOCATED or row['source_path'].startswith(('scripts/', 'tests/')):
            for prefix in ['pathlib.Path', 'Path']:
                expression = f'next(parent for parent in {prefix}(__file__).resolve().parents if (parent / "config.yaml").is_file())'
                data = data.replace(expression.encode(), f'{prefix}(__file__).resolve().parents[1]'.encode())
            if row['source_path'].startswith('scripts/'):
                for move in script_moves:
                    data = data.replace(move['canonical_path'].encode(), move['original_path'].encode())
        if row['destination'] != '.gitignore' and hashlib.sha256(data).hexdigest() != row['sha256']:
            failures.append(f'Changed imported bytes: {row["destination"]}')
        if target.suffix == '.ipynb':
            json.loads(target.read_text())
            notebooks.add(target)
    links = 0
    for folder in ['src', 'scripts', 'prompts', 'results', 'repair', 'notebooks']:
        for target in (ROOT / folder).rglob('*'):
            if target.is_symlink():
                links += 1
                if not target.exists():
                    failures.append(f'Broken compatibility link: {target}')
    for folder in ['src', 'scripts', 'methods', 'evaluation']:
        for target in (ROOT / folder).rglob('*.py'):
            ast.parse(target.read_text(), filename=str(target))
    # Validate navigation documents, not historical report/cloud links.
    navigation = set(ROOT.rglob('README.md')) | set((ROOT / 'docs').glob('*.md')) | set((ROOT / 'experiments').glob('*.md'))
    for target in sorted(navigation):
        if '.git' in target.parts or 'archive' in target.parts or target.relative_to(ROOT).parts[0] == 'results':
            continue
        if target.parts[-2] == 'results':
            continue
        for match in re.finditer(r'\]\((?:<([^>]+)>|([^)]+))\)', target.read_text()):
            link = match.group(1) or match.group(2)
            if '://' in link or link.startswith('#'):
                continue
            if not (target.parent / link.split('#')[0]).exists():
                failures.append(f'Broken navigation link in {target.relative_to(ROOT)}: {link}')
    if failures:
        raise SystemExit('\n'.join(dict.fromkeys(failures)))
    print(f'PASS: {len(rows)} import records; {len(notebooks)} notebook copies; '
          f'{links} compatibility links; Python syntax; navigation links.')


if __name__ == '__main__':
    main()
