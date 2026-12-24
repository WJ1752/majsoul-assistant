"""Fetch the pinned, separately licensed public assets for offline experiments."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path('build-next/external')
HAKUGIN = 'Nagarashima/sanma-mahjong-ai-hakugin'
S42 = 'https://huggingface.co/xzhe121/Mortal-S42-onnx/resolve/2f7ad48bc29dadd9805b1897f3c5b97b76c0d41a/'
MORTAL_COMMIT = '0cff2b52982be5b1163aa9a62fb01f03ce91e0d2'
MIKIRI = 'https://github.com/nanomena/mikiri/releases/download/v2612/'
SOURCE = 'https://raw.githubusercontent.com/nanomena/mikiri/05481ce19ef2c0ad3bc366204fa2584005a33796/'
MORTAL = 'https://huggingface.co/hhim8826/mortal3-b40c192/resolve/7784a9deddf63df03f023474116f715850d3c7a0/'
THRONE = 'https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai/resolve/6450bb584cef43ede3b514df48e301a832c6818b/'
MORTAL_HASH = 'ce6c44cb25f9381cb31065a035556df2ea5e86107b44151a8eff8c266e40971e'
WEIGHTS = {
    'riichi-3p-2612.safetensors': 'a5e36dd77e476705a3f0f54f508a3d48d8472cf13945b261e148e90afb12ac24',
    'riichi-4p-2612.safetensors': '00c647edef44bccef45b5df36ee5f2181fc6070bd26253968461dcb3892bae04',
    'riichi-4p-H-2612.safetensors': 'e3dc3a42cfdb15eca6837c9053090e36d111e9603b9b308d05cf6581f870c46d',
    'MODEL-LICENSE.txt': 'b11e4bdff0567412fb02aa0825bf3b4ffed9e3bde3f2703544c394a20b8e2f3b',
    'Mikiri-2612-win-x64.zip': '07421c270583463349ce7e20b0ec4358b713fd714bf07536cb8a0a32977876fa',
}
BINDING = {
    'bindings/python/mikiri/__init__.py': '60fc1f10f86f7b6fc1f594ce53f858484a8e48b1b2b0072485d2c97016471b4d',
    'bindings/python/mikiri/runtime.py': 'dee27a1eadedda967d0d2c8c085b30cdd274e48dd37e21fa7494edcb8d62923c',
    'LICENSE': '146dec692dfc2633370efc9c7412d3c319e4085c40cd67a6fbbe8428e5b7a3f3',
}
DATA = {
    2021: (32, '1e1c43aec15cf2cd178bd8b9a853ceb8fe2bcf7cd580fceba0c422cdeefe67a3'),
    2022: (128, '0e79168862d7c153a27063e3b4f7f944d08b5d349ecc8051b2b17242501ca15e'),
    2023: (128, '3119ff17cbe02e1190748b37ccd04287a6a56b690a1bdde5d9cfeb1ed2250c83'),
    2026: (16, '02267f3e3c6e2248112d54ec3e1eac3031b3866d1cdc804ed4520533fba5d377'),
}


def fetch(path, url, expected, length=None):
    if path.exists():
        value = path.read_bytes()
    else:
        headers = {'Range': f'bytes=0-{length-1}'} if length else {}
        with urlopen(Request(url, headers=headers), timeout=90) as response:
            value = response.read(length if length else 128*1024**2)
    if sha256(value).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(value)
    print('Verified', path, flush=True)


def mikiri(*, desktop=False, alternate=False):
    folder = ROOT/'mikiri'
    for name, checksum in WEIGHTS.items():
        if (desktop and name.endswith('.safetensors')) or ('-H-' in name and not alternate):
            continue
        fetch(folder/name, MIKIRI+name, checksum)
    for name, checksum in BINDING.items():
        local = 'bindings/LICENSE' if name == 'LICENSE' else name
        fetch(folder/local, SOURCE+name, checksum)
    package = 'Mikiri-2612-win-x64'
    with ZipFile(folder/(package+'.zip')) as archive:
        for name in ('LICENSE', 'README.md', 'mikiri.json', 'libmikiri_c.dll'):
            path = folder/'native'/package/name
            value = archive.read(package+'/'+name)
            if path.exists():
                if path.read_bytes() != value:
                    raise ValueError(f'Local runtime differs from the pinned package at {path}')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(value)


def mortal():
    folder = ROOT/'mortal3'
    fetch(folder/'mortal.onnx', MORTAL+'mortal.onnx', MORTAL_HASH)
    meta = folder/'meta.json'
    if not meta.exists():
        item = dict(rfilename='mortal.onnx', lfs=dict(sha256=MORTAL_HASH))
        meta.write_text(json.dumps(dict(siblings=[item])))


def source_zip(folder, name, url, checksum, target):
    """Unpack only pinned archives. Do not overwrite edits in an existing source tree."""
    path = folder/'downloads'/name
    fetch(path, url, checksum)
    root = (folder/target).resolve()
    with ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            output = (root/info.filename.partition('/')[2]).resolve()
            if not output.is_relative_to(root) or output == root:
                raise ValueError('Invalid source path')
            content = archive.read(info)
            if output.exists():
                if output.read_bytes() != content:
                    raise ValueError(f'Local changes in {output}')
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('xb') as stream:
                stream.write(content)


def additional_opponents():
    """Fetch the two optional benchmarks. Native encoders must be built locally."""
    from hakugin_opponent import SHA256, WEIGHTS as HAKUGIN_WEIGHTS
    from mortal_opponent import S42Opponent

    folder = ROOT/'hakugin'
    source_zip(folder, 'hakugin-v1.0.0.zip', f'https://codeload.github.com/{HAKUGIN}/zip/refs/tags/v1.0.0',
               '0e391b65302c1f379eb305368d413768b4725a196e54c9b17c00e96487076527', 'upstream')
    fetch(folder/'weights/LICENSE-CC-BY-NC-SA-4.0.txt',
          'https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt',
          'e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd')
    fetch(folder/'weights'/HAKUGIN_WEIGHTS,
          f'https://github.com/{HAKUGIN}/releases/download/v1.0.0/{HAKUGIN_WEIGHTS}', SHA256)
    folder = ROOT/'s42'
    source_zip(folder, f'Mortal-{MORTAL_COMMIT}.zip',
               f'https://codeload.github.com/Equim-chan/Mortal/zip/{MORTAL_COMMIT}',
               '225cfdcec1c041d2a31fa619c7f36e1f1ff691f4c87783761724013082dbb070', 'runtime')
    fetch(folder/'LICENSE', S42+'LICENSE', 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30')
    fetch(folder/'model.onnx', S42+'model.onnx', S42Opponent.SHA256)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--desktop', action='store_true', help='Runtime and bindings only, no teacher or opponents')
    parser.add_argument('--alternate', action='store_true', help='Also prepare the alternate 4p teacher for check_actor')
    parser.add_argument('--data', action='store_true', help='Include the four throne archive prefixes')
    parser.add_argument('--opponents', action='store_true', help='Also fetch Hakugin V8 and Mortal S42 for offline research')
    args = parser.parse_args()
    if args.desktop and (args.data or args.opponents or args.alternate):
        parser.error('--desktop cannot be combined with external evaluation data')
    mikiri(desktop=args.desktop, alternate=args.alternate)
    if not args.desktop:
        mortal()
    if args.opponents:
        additional_opponents()
    if args.data:
        for year, (size, checksum) in DATA.items():
            fetch(ROOT.parent/'data'/f'{year}-{size}.tar', THRONE+f'majsoul-throne-{year}.tar',
                  checksum, size*1024**2)
