"""Find Kepler, Hermes, Orion and Phaethon next to this folder (setup.sh puts them there) and make them importable."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(HERE)
NAMES = {'kepler': 'Kepler', 'hermes': 'Hermes', 'orion': 'Orion', 'phaethon': 'Phaethon'}


def repo(name):
    """The folder of one of the model repos (Kepler, Hermes, Orion, Phaethon), added to the import path."""
    for folder in (NAMES[name], name):
        p = os.environ.get('HYPERION_' + name.upper()) or os.path.join(PARENT, folder)
        if os.path.isdir(os.path.join(p, name)):
            if p not in sys.path:
                sys.path.insert(0, p)
            return p
    raise SystemExit('%s isn\'t next to this folder. Run ./setup.sh first (it clones all four).' % NAMES[name])
