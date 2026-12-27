"""Single entry point for ICML 2026. Run from this checkout with Python 3.12."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, '-u', *args], cwd=ROOT, check=True)


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT/"reports"/".cache"))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'reports'/'.matplotlib'))
    sys.path.insert(0, str(ROOT/'scripts'))
    from prepare_paper import validate, SCALES
    try:
        for n in SCALES:
            validate(n)
    except ValueError:
        from download_snap_data import download, SNAP_BASE, DATASETS
        raw = ROOT/'data'/'raw'/'gowalla'
        for item in ('edge','checkin'):
            name = DATASETS['gowalla'][item]
            if not any((raw/alt).exists() for alt in (name, name[:-3],
                      name.replace('loc-gowalla','Gowalla'), name[:-3].replace('loc-gowalla','Gowalla'))):
                download(f'{SNAP_BASE}/{name}', raw/name)
        run('scripts/prepare_paper.py')
    run('scripts/reproduce.py')
    run('scripts/plot_ets.py')


if __name__ == '__main__':
    main()
