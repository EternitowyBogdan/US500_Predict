"""Offline US500 volatility study. No data downloads, broker, positions or portfolio accounting."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def commands(inputs, experiment, output, jobs=3):
    inputs, experiment, output = (x.resolve() for x in (inputs, experiment, output))
    if not (inputs/'quotes').is_dir() or not all((inputs/'rv'/n).is_file()
            for n in ('learn.csv', 'blind.csv', 'provenance.json')):
        raise FileNotFoundError('WYMAGANY_PRYWATNY_PAKIET_WEJSCIOWY_RV')
    if not 1 <= jobs <= 4:
        raise ValueError('JOBS_1_4')
    if experiment == output:
        raise FileExistsError('ODDZIEL_EKSPERYMENT_OD_RAPORTU')
    for folder in (experiment, output):
        if folder.exists() or any(parent in folder.parents for parent in (inputs, experiment, output)):
            raise FileExistsError('UZYJ_NOWEGO_KATALOGU_POZA_BADANIEM_I_DANYMI')
    tape, study, diag = (str(experiment/x) for x in ('tape', 'study', 'diagnostic'))
    paths = [str(inputs), tape, study]
    threads = ['--jobs', str(jobs)]
    return [
        ('vol_sources', ['quotes', str(inputs), tape]),
        ('vol_study', ['train', *paths, *threads]),
        ('vol_study', ['freeze', *paths]),
        ('vol_study', ['predict', *paths, *threads]),
        ('vol_evaluate', paths),
        ('vol_diag', [*paths, diag]),
        ('vol_view', [study, diag, str(output)]),
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'experiment', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--jobs', type=int, default=3, choices=[1, 2, 3, 4])
    args = cli.parse_args()
    steps = commands(**vars(args))
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONUTF8'] = '1'
    for i, (name, opts) in enumerate(steps, start=1):
        print(f'[{i}/{len(steps)}] {name}', opts[0] if name == 'vol_study' else '', flush=True)
        subprocess.run([sys.executable, '-u', '-m', 'scripts.'+name, *opts],
                       cwd=Path(__file__).resolve().parents[1], check=True, env=env)
    print('Gotowe', args.output/'US500_Zmiennosc.html')


if __name__ == '__main__':
    main()
