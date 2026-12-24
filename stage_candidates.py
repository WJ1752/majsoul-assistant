"""Prepare exported local candidates for the existing independent release workflow."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from atomic_json import write_json
from local_models import (ACTORS, FORMAT, LICENSE, candidate_files, checked_model,
                          validate_evidence, verified_path)
from train_actor import NOTICE


def validate_weights(path, n, teacher):
    """Inspect the safe tensor schema and frozen weights before native inference."""
    from safetensors import safe_open
    import torch
    with safe_open(path, framework='pt') as model, safe_open(verified_path(n), framework='pt') as base:
        cfg = json.loads(model.metadata()['mikiri'])
        original = json.loads(base.metadata()['mikiri'])
        if (cfg.get('source_sha256') != teacher or model.keys() != base.keys()
                or cfg.keys() != original.keys()
                or any(cfg[k] != original[k] for k in cfg if k not in ('release','source_sha256'))):
            raise ValueError('Invalid model architecture or parent digest')
        mutable = ('actor.readout.', 'actor.blocks.5.post_ffn.')
        for name in model.keys():
            value, old = model.get_tensor(name), base.get_tensor(name)
            if (value.dtype != old.dtype or value.shape != old.shape
                    or not torch.isfinite(value).all()
                    or not name.startswith(mutable) and not torch.equal(value, old)):
                raise ValueError(f'Unexpected tensor {name}')
    checked_model(path, n).close()


def unpack(package, folder):
    # Never extract user-controlled member paths or load a pickled checkpoint.
    with ZipFile(package) as archive:
        if len(archive.infolist()) != 6 or archive.getinfo('candidate.json').file_size > 8192:
            raise ValueError('Unexpected archive structure')
        meta = json.loads(archive.read('candidate.json'))
        n = meta['players']
        if meta['format'] != FORMAT or type(n) is not int or n not in (3,4):
            raise ValueError('Unknown candidate format')
        names = candidate_files(n)
        path = folder/names[0]
        if (path.exists() or set(archive.namelist()) != {*names, 'candidate.json'}
                or set(meta['files']) != set(names)):
            raise ValueError('Duplicate ruleset or unexpected archive members')
        for name in names:
            limit = 64*1024**2 if name == names[0] else 4*1024**2
            if archive.getinfo(name).file_size > limit:
                raise ValueError(f'Oversized member {name}')
            raw = archive.read(name)
            if sha256(raw).hexdigest() != meta['files'][name]:
                raise ValueError(f'Invalid checksum for {name}')
            if name == names[0]:
                path.write_bytes(raw)
            elif name == LICENSE and raw != (ACTORS/LICENSE).read_bytes():
                raise ValueError('Unexpected model license')
        training, league = (json.loads(archive.read(k)) for k in names[1:3])
    validate_evidence(n, meta['files'][names[0]], training, league)
    if training['stage'] != meta['stage'] or league['promoted'] != meta['promoted']:
        raise ValueError('Candidate metadata mismatch')
    validate_weights(path, n, training['source']['schedule']['teacher_sha256'])
    training['local_evaluation'] = league
    write_json(folder/names[1], training)
    return n


def stage(packages, output):
    if not 1 <= len(packages) <= 2 or output.exists():
        raise ValueError('Choose one or two candidates and a new output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)/'models'
        folder.mkdir()
        supplied = {unpack(package, folder) for package in packages}
        manifest = json.loads((ACTORS/'manifest.json').read_bytes())
        for n in {3,4}-supplied:
            name = f'training{n}.json'
            raw = (ACTORS/name).read_bytes()
            if sha256(raw).hexdigest() != manifest['actors'][str(n)]['training_sha256']:
                raise ValueError('Mismatched release training evidence')
            (folder/name).write_bytes(raw)
            shutil.copyfile(verified_path(n), folder/f'actor{n}.safetensors')
        shutil.copyfile(ACTORS/LICENSE, folder/LICENSE)
        (folder/'NOTICE.txt').write_text(NOTICE, encoding='utf8')
        # Deliberately omit a release manifest until both rulesets pass certification.
        folder.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packages', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    stage(args.packages, args.output)
    print('Staged for independent assessment:', args.output)
