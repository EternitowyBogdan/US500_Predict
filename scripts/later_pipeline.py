"""Separate, short historical cross-check of the two frozen studies. Local inputs only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def commands(inputs, base, price, rv, experiment, output):
    roots = [p.resolve() for p in (inputs, base, price, rv, experiment, output)]
    inputs, base, price, rv, experiment, output = roots
    if not (inputs/'later'/'duka').is_dir() or not (inputs/'later'/'rv'/'provenance.json').is_file():
        raise FileNotFoundError('WYMAGANY_DODATKOWY_PAKIET_DANYCH')
    if not all(p.is_file() for p in (base/'frozen.json', price/'replay.json', rv/'study'/'scored.json',
                                     rv/'diagnostic'/'paths.parquet')):
        raise FileNotFoundError('DOKONCZ_BADANIA_06_I_07')
    if experiment == output:
        raise FileExistsError('ODDZIEL_EKSPERYMENT_OD_RAPORTU')
    for folder in (experiment, output):
        if folder.exists() or any(parent in folder.parents for parent in roots):
            raise FileExistsError('UZYJ_NOWEGO_KATALOGU_POZA_BADANIEM_I_DANYMI')
    args = list(map(str, roots[:-1]))
    return [
        ('vol_extension', ['freeze', *args]),
        ('vol_extension', ['predict', *args]),
        ('vol_later_scores', args),
        ('later_view', [str(experiment), str(output)]),
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'base', 'price', 'rv', 'experiment', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    steps = commands(**vars(args))
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONUTF8'] = '1'
    for i, (name, opts) in enumerate(steps, start=1):
        print(f'[{i}/{len(steps)}] {name}', opts[0] if name == 'vol_extension' else '', flush=True)
        subprocess.run([sys.executable, '-u', '-m', 'scripts.'+name, *opts],
                       cwd=Path(__file__).resolve().parents[1], check=True, env=env)
    print('Gotowe', args.output/'US500_Grudzien.html')


if __name__ == '__main__':
    main()

