"""The models a sim runs: trained files from one line, loaded with the models' own code.

    m = Models('hyperion-nyx', line='nyx')    # a folder laid out like the Hugging Face repo: kepler/..., hermes/..., orion/...
    m.pilot('home'); m.trader(short=False); m.crew()

A model that isn't there gives None (the sim says so, and runs the ordinary rule in its place).
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from common.paths import repo  # noqa: E402

def files(line='primal'):
    """The files each model has on a line (Nyx's Hermes has two more skills)."""
    return {'hermes': ['hermes/hermes-%s.npz' % s for s in lines.settings('hermes', line)['skills']],
            'orion': ['orion/crew.npz', 'orion/orion.npz'],
            'kepler': ['kepler/trader-base.npz', 'kepler/trader-base-short.npz', 'kepler/kepler.hyp.npz']}


def code():
    """The models' own code, importable (Kepler, Hermes and Orion next to this folder, as setup.sh puts them)."""
    for name in ('kepler', 'hermes', 'orion'):
        repo(name)
    import hyperion_engine
    return hyperion_engine


class Models:
    def __init__(self, folder, line='primal'):
        self.folder, self.line = folder, line
        self._cache = {}
        self.eng = code().Engine('numpy')

    def path(self, rel):
        p = os.path.join(self.folder, rel)
        return p if os.path.exists(p) else None

    def name(self, family):
        return lines.name(family, self.line)

    def has(self):
        """Which files are here, by model."""
        return {k: [f for f in v if self.path(f)] for k, v in files(self.line).items()}

    def _load(self, key, rel, loader):
        if key not in self._cache:
            p = self.path(rel)
            self._cache[key] = loader(p)[0] if p else None
        return self._cache[key]

    def pilot(self, skill):
        from hermes.policy import Pilot
        return self._load('pilot-' + skill, 'hermes/hermes-%s.npz' % skill, Pilot.load)

    def trader(self, short=False):
        from kepler.trader import Trader
        return self._load('trader-short' if short else 'trader', 'kepler/trader-base%s.npz' % ('-short' if short else ''), Trader.load)

    def kepler(self):
        """Kepler itself, the calculator half (kepler.hyp.npz): it writes the program behind an answer."""
        from kepler.model import Kepler
        return self._load('kepler', 'kepler/kepler.hyp.npz', Kepler.load)

    def crew(self):
        from orion.crew import Crew
        return self._load('crew', 'orion/crew.npz', Crew.load)
