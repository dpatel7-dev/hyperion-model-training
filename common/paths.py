"""Find Kepler, Hermes, Orion, Phaethon and Phaethon Code next to this folder (setup.sh puts them there) and make
them importable."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(HERE)
NAMES = {'kepler': 'Kepler', 'hermes': 'Hermes', 'orion': 'Orion', 'phaethon': 'Phaethon', 'code': 'Phaetheon-Code'}
PACKAGE = {'code': 'phaethon_code'}              # the folder inside each repo that shows it's the right one


def repo(name):
    """The folder of one of the model repos (Kepler, Hermes, Orion, Phaethon), added to the import path."""
    for folder in (NAMES[name], name, NAMES[name].lower()):
        p = os.environ.get('HYPERION_' + name.upper()) or os.path.join(PARENT, folder)
        if os.path.isdir(os.path.join(p, PACKAGE.get(name, name))):
            if p not in sys.path:
                sys.path.insert(0, p)
            return p
    raise SystemExit('%s isn\'t next to this folder. Run bash setup.sh first (it gets all of them).' % NAMES[name])
