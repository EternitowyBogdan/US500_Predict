"""Run a separately sealed comparison using an already completed fixed-split study."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def commands(inputs, base, experiment, output):
    inputs, base, experiment, output = (x.resolve() for x in (inputs, base, experiment, output))
    if not (inputs/'legacy_slots.json').is_file() or not (inputs/'quotes').is_dir():
        raise FileNotFoundError('WYMAGANY_PRYWATNY_PAKIET_WEJSCIOWY')
    required = ('frozen.json', 'independent.parquet', 'audit_cash.json', 'replay.json', 'US500.json')
    if not all((base/f).is_file() for f in required):
        raise FileNotFoundError('DOKONCZ_BADANIE_BAZOWE')
    for folder in (experiment, output):
        if folder.exists() or any(parent in folder.parents for parent in (base, inputs, experiment, output)):
            raise FileExistsError('UŻYJ_NOWEGO_KATALOGU_POZA_BADANIEM_I_DANYMI')
    if experiment == output:
        raise FileExistsError('ODDZIEL_EKSPERYMENT_OD_WYNIKOW')
    paths = [str(base), str(experiment)]
    return [
        ('mw_study', ['train', *paths]),
        ('mw_study', ['freeze', *paths]),
        ('mw_study', ['predict', *paths]),
        ('mw_evaluate', [str(inputs), *paths]),
        ('mw_balance', paths),
        ('mw_view', [*paths, str(output)]),
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'base', 'experiment', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    steps = commands(args.inputs, args.base, args.experiment, args.output)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONUTF8'] = '1'
    for i, (name, opts) in enumerate(steps, start=1):
        print(f'[{i}/{len(steps)}] {name}', flush=True)
        subprocess.run([sys.executable, '-u', '-m', 'scripts.'+name, *opts],
                       cwd=Path(__file__).resolve().parents[1], check=True, env=env)
    print('Gotowe', args.output/'US500_Markow_i_falki.html')


if __name__ == '__main__':
    main()
