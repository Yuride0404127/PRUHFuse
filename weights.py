"""Resolve the packaged checkpoints by variant and validate their SHA-256."""
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / 'checkpoints'


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def catalog(task):
    return json.loads((CHECKPOINTS / f'{task}.json').read_text(encoding='utf-8'))


def load_weights(task, key):
    entry = catalog(task)[key]
    path = ROOT / entry['file']
    if digest(path) != entry['sha256']:
        raise ValueError(f'Checkpoint SHA-256 mismatch: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'epoch' in entry and state['epoch'] != entry['epoch']:
        raise ValueError(f'Unexpected epoch: {path}')
    return state
