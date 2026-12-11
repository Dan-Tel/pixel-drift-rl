"""Immutable checkpoint IDs, with the original flat files as legacy snapshots."""
import json
import re
from pathlib import Path

MODELS = ('qlearning', 'sarsa', 'dqn', 'ppo')
ID_PATTERN = re.compile(r'[a-zA-Z0-9_-]{1,100}\Z')


def checkpoint_path(folder, name, checkpoint):
    if name not in MODELS or not ID_PATTERN.fullmatch(checkpoint):
        raise ValueError('Invalid checkpoint identifier')
    folder = Path(folder)
    return folder / f'{name}.npz' if checkpoint == 'legacy' else folder / name / f'{checkpoint}.npz'


def metadata(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data['meta']))


def list_checkpoints(folder, name):
    folder = Path(folder)
    paths = list((folder / name).glob('*.npz'))
    legacy = checkpoint_path(folder, name, 'legacy')
    if legacy.is_file():
        paths.append(legacy)
    entries = []
    for path in paths:
        if path.name.endswith('.tmp.npz'):
            continue
        meta = metadata(path)
        checkpoint = 'legacy' if path == legacy else path.stem
        entries.append(dict(id=checkpoint, episodes=meta['episodes'], seed=meta['seed'],
                            createdAt=meta.get('createdAt', 0), runId=meta.get('runId', 'legacy'),
                            parent=meta.get('parent'), resumable=bool(meta.get('trainerState')) or name in ('qlearning', 'sarsa'),
                            label=f"{meta['episodes']:,} ep · seed {meta['seed']} · {checkpoint if checkpoint == 'legacy' else meta['runId'][:8]}"))
    return sorted(entries, key=lambda e: (e['createdAt'], e['episodes'], e['id']), reverse=True)


def resolve_checkpoint(folder, name, checkpoint=None):
    if checkpoint is None or checkpoint == 'latest':
        versions = list_checkpoints(folder, name)
        if not versions:
            raise FileNotFoundError(f'No checkpoints for {name}')
        # A newly started run's zero snapshot must not replace a trained default.
        checkpoint = next((v['id'] for v in versions if v['episodes'] > 0), versions[0]['id'])
    path = checkpoint_path(folder, name, checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint {name}/{checkpoint} not found')
    return checkpoint, path
