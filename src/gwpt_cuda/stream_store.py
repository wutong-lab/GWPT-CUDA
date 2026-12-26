"""Experimental append-only storage with one bounded sample buffer."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.json.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class ChunkStore:
    def __init__(self, directory, walkers=32, dimensions=55, capacity=512, resume=False):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=resume)
        self.capacity, self.walkers, self.dimensions = capacity, walkers, dimensions
        self.physical = np.empty((capacity, 1, walkers, dimensions), dtype=np.float64)
        self.likelihood = np.empty((capacity, 1, walkers), dtype=np.float64)
        self.used = 0
        self.manifest = {'walkers': walkers, 'dimensions': dimensions, 'retained': 0, 'chunks': []}
        if resume:
            self.manifest = json.loads((self.root/'HEAD.json').read_text())
            if (self.manifest['walkers'], self.manifest['dimensions']) != (walkers, dimensions):
                raise ValueError('checkpoint shape differs')
            previous = 0
            for row in self.manifest['chunks']:
                path = self.root/row['file']
                if row['start'] != previous or row['stop'] <= previous:
                    raise ValueError('non-contiguous chunks')
                if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                    raise ValueError('chunk checksum differs')
                previous = row['stop']
            if previous != self.manifest['retained']:
                raise ValueError('retained count differs')

    @property
    def buffer_bytes(self):
        return self.physical.nbytes + self.likelihood.nbytes

    def append(self, physical, likelihood):
        position = 0
        size = len(physical)
        if physical.shape != (size, 1, self.walkers, self.dimensions) or likelihood.shape != (size, 1, self.walkers):
            raise ValueError('sample shape differs')
        while position < size:
            count = min(size-position, self.capacity-self.used)
            self.physical[self.used:self.used+count] = physical[position:position+count]
            self.likelihood[self.used:self.used+count] = likelihood[position:position+count]
            self.used += count
            position += count
            if self.used == self.capacity:
                self.flush()

    def flush(self):
        if self.used == 0:
            return
        index = len(self.manifest['chunks'])
        filename = f'chunk_{index:06d}.npz'
        path = self.root/filename
        atomic_npz(path, physical=self.physical[:self.used], log_likelihood=self.likelihood[:self.used])
        row = {'file': filename, 'start': self.manifest['retained'],
               'stop': self.manifest['retained']+self.used,
               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        manifest = {**self.manifest, 'retained': row['stop'], 'chunks': [*self.manifest['chunks'], row]}
        atomic_json(self.root/'HEAD.json', manifest)
        self.manifest = manifest
        self.used = 0

    def rollback(self, retained):
        """Restore the sample prefix committed by the sampler checkpoint."""
        if retained < 0 or retained > self.manifest['retained']:
            raise ValueError('sampler and sample checkpoints disagree')
        kept = [row for row in self.manifest['chunks'] if row['stop'] <= retained]
        if retained and (not kept or kept[-1]['stop'] != retained):
            raise ValueError('sampler checkpoint is not a chunk boundary')
        manifest = {**self.manifest, 'retained': retained, 'chunks': kept}
        atomic_json(self.root/'HEAD.json', manifest)
        self.manifest = manifest
        self.used = 0

    def materialize(self):
        self.flush()
        physical, likelihood = [], []
        for row in self.manifest['chunks']:
            with np.load(self.root/row['file'], allow_pickle=False) as data:
                physical.append(data['physical'])
                likelihood.append(data['log_likelihood'])
        if not physical:
            return (np.empty((0, 1, self.walkers, self.dimensions)),
                    np.empty((0, 1, self.walkers)))
        return np.concatenate(physical), np.concatenate(likelihood)
