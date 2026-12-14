"""Taking turns on the GPU: Lambda's three big learners (Phaethon, Phaethon Code and Euclid, each a LoRA on the same
27B model) learn one at a time, next to Kepler, Hermes and Orion, which need little of it.

    with turn('27b', status):        # waits (saying so on the card) until it's this one's turn
        ... learn ...
"""
import fcntl
import os
import time

from . import status as S


def turn(name, status=None, root=None):
    return _Turn(os.path.join(root or S.ROOT, 'gpu-%s.lock' % name), status)


class _Turn:
    def __init__(self, path, status):
        self.path, self.status, self.f = path, status, None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, 'a+')
        said = False
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if not said and self.status is not None:
                    self.status.update(note='waiting for its turn on the GPU (the others learn one at a time)', force=True)
                    said = True
                time.sleep(5)

    def __exit__(self, *exc):
        try:
            fcntl.flock(self.f, fcntl.LOCK_UN)
        finally:
            self.f.close()
        return False
