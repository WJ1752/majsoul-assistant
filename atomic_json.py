"""Commit JSON checkpoints on the same volume, even with Windows indexers."""
import json
import time


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False), encoding='utf8')
    for i in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 5:
                raise
            time.sleep(.1 * (2**i))
