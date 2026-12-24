"""Build the desktop executable with the two verified local actors."""
import os
from pathlib import Path
import subprocess
import sys

from certify_actors import verify_actors
from local_coach import WORKER_FILES
from screen_actor import ACTORS


ROOT = Path(__file__).resolve().parent
MIKIRI = ROOT / 'build-next/external/mikiri'
NATIVE = MIKIRI / 'native/Mikiri-2612-win-x64'
DATA = (
    (NATIVE, 'mikiri_native', ('mikiri.json', 'LICENSE')),
    (ROOT / 'assets', 'assets', ('actions.npz', 'templates.npz', 'scoreboard.npz', 'settlement.npz',
                                  'mahjong-LICENSE.txt')),
    (ACTORS, 'models/actors', ('actor3.safetensors', 'actor4.safetensors',
                               'manifest.json', 'MODEL-LICENSE.txt', 'NOTICE.txt')),
    # External Python runs these as source, with its own torch/riichienv wheels.
    (ROOT, 'coach_src', WORKER_FILES),
    (ACTORS, 'coach_src/build-next/external/mikiri', ('MODEL-LICENSE.txt',)),
    (MIKIRI/'bindings/python/mikiri', 'coach_src/build-next/external/mikiri/bindings/python/mikiri',
     ('__init__.py', 'runtime.py')),
    (NATIVE, 'coach_src/build-next/external/mikiri/native/Mikiri-2612-win-x64',
     ('libmikiri_c.dll', 'mikiri.json', 'LICENSE')),
)


def verify_bundle(path):
    from PyInstaller.archive.readers import CArchiveReader
    bundle = CArchiveReader(str(path))
    keys = {k.replace('\\','/'):k for k in bundle.toc}
    required = {f'{target}/{name}':root/name for root,target,files in DATA for name in files}
    required['mikiri_native/libmikiri_c.dll'] = NATIVE/'libmikiri_c.dll'
    for key, source in required.items():
        if key not in keys or bundle.extract(keys[key]) != source.read_bytes():
            raise ValueError(f'Missing or changed resource in executable: {key}')
    for key in keys:
        if key not in required and (key.startswith(('models/', 'assets/', 'torch/'))
                                    or key.endswith(('.safetensors', '.onnx', '.pth'))):
            raise ValueError(f'Unexpected bundled resource {key}')


def main():
    verify_actors()
    args = [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--onefile', '--windowed', '--noupx',
            '--name', '雀魂麻将助手', '--specpath', 'build',
            '--paths', str(MIKIRI / 'bindings/python'), '--hidden-import', 'mikiri',
            '--add-binary', f'{NATIVE / "libmikiri_c.dll"}{os.pathsep}mikiri_native']
    for source, target, names in DATA:
        for name in names:
            args.extend(['--add-data', f'{source / name}{os.pathsep}{target}'])
    training = sorted(path.stem for path in ROOT.glob('*train*.py'))
    for module in ('torch', 'riichienv', 'selfplay', 'collect_actor', 'fit_shape',
                   'event_policy', 'discard_policy', *training):
        args.extend(['--exclude-module', module])
    subprocess.run([*args, 'main_app.py'], cwd=ROOT, check=True)
    verify_bundle(ROOT/'dist/雀魂麻将助手.exe')


if __name__ == '__main__':
    main()
