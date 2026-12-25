"""Second retrospective cycle based on the completed first RV study. Never overwrite inputs or earlier runs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def commands(inputs, first, experiment, output, jobs=3):
    places = [p.resolve() for p in (inputs, first, experiment, output)]
    inputs, first, experiment, output = places
    if not (inputs/'quotes').is_dir() or not (inputs/'rv/provenance.json').is_file():
        raise FileNotFoundError('WYMAGANY_PRYWATNY_PAKIET_WEJSCIOWY_RV')
    if not all((first/path).is_file() for path in ('tape/data.json', 'study/scored.json',
            'study/issued.json', 'diagnostic/diagnostics.json')):
        raise FileNotFoundError('DOKONCZ_BADANIE_07')
    if not 1 <= jobs <= 4:
        raise ValueError('JOBS_1_4')
    if experiment == output:
        raise FileExistsError('ODDZIEL_EKSPERYMENT_OD_RAPORTU')
    for folder in (experiment, output):
        if folder.exists() or any(parent in folder.parents for parent in places):
            raise FileExistsError('UZYJ_NOWEGO_KATALOGU_POZA_BADANIEM_I_DANYMI')
    args = list(map(str, places[:-1]))
    workers = ['--jobs', str(jobs)]
    return [
        ('rv2_study', ['train', *args, *workers]),
        ('rv2_study', ['freeze', *args]),
        ('rv2_study', ['predict', *args, *workers]),
        ('rv2_evaluate', args),
        ('rv2_view', [str(first), str(experiment), str(output)]),
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'first', 'experiment', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--jobs', choices=range(1, 5), type=int, default=3)
    args = cli.parse_args()
    steps = commands(**vars(args))
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONUTF8'] = '1'
    for i, (name, opts) in enumerate(steps, start=1):
        print(f'[{i}/{len(steps)}] {name}', opts[0] if name == 'rv2_study' else '', flush=True)
        subprocess.run([sys.executable, '-u', '-m', 'scripts.'+name, *opts],
                       cwd=Path(__file__).resolve().parents[1], check=True, env=env)
    print('Gotowe', args.output/'US500_Laboratorium.html')


if __name__ == '__main__':
    main()

