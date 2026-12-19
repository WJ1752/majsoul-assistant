"""Build small monochrome recognition features from a local Chinese Steam installation."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


NAMES = {
    'op_chi': 'chi', 'op_peng': 'pon', 'op_gang': 'kan', 'op_babei': 'kita',
    'op_lizhi': 'riichi', 'op_zimo': 'tsumo', 'op_hu': 'ron', 'op_x': 'skip',
    'op_liuju': 'abort', 'bg_chipeng_back': 'back',
}


def feature(image, name):
    # Some sprites omit the transparent top margin. Restore the original alignment.
    back = name == 'back'
    size = (60, 54) if back else (220, 107)
    canvas = Image.new('L', size, 80)
    canvas.paste(image.convert('L'), (0, size[1] - image.height), image.getchannel('A'))
    if not back:
        canvas = canvas.crop((34, 12, 178, 92))
    return np.asarray(canvas.resize((25, 22) if back else (54, 30), Image.Resampling.LANCZOS))


def build(folder: Path, output: Path):
    import UnityPy

    UnityPy.config.FALLBACK_UNITY_VERSION = '2022.3.62f2c1'
    features = {name: [] for name in NAMES.values()}
    for bundle in sorted(folder.glob('$0qqs8*.majset')):
        env = UnityPy.load(str(bundle))
        if not any('ui/mj/main/pic/' in path for path in env.container):
            continue
        for obj in env.objects:
            if obj.type.name == 'Sprite':
                sprite = obj.read()
                name = NAMES.get(sprite.m_Name)
                if name:
                    features[name].append(feature(sprite.image.convert('RGBA'), name))
        if all(len(v) >= (1 if k == 'back' else 2) for k, v in features.items()):
            break
    missing = [k for k, v in features.items() if not v]
    if missing:
        raise ValueError(f'缺少按钮 {missing}，请检查游戏目录和版本')
    np.savez_compressed(output, **{k: np.stack(v) for k, v in features.items()})
    print(f'已生成 {output}，共 {sum(map(len, features.values()))} 个识别样本')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', nargs='?', type=Path,
                        default=Path('C:/Program Files (x86)/Steam/steamapps/common/MahjongSoul'))
    args = parser.parse_args()
    build(args.game / 'Jantama_MahjongSoul_Data/StreamingAssets/StandaloneWindows',
          Path(__file__).parent / 'assets/actions.npz')
