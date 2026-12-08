#!/usr/bin/env python3
"""The sim: every model dropped into the same situation at once (a winter storm, a heat wave, a market crash, a
rush day at the warehouse, a windy landing, an ordinary day), each next to the ordinary rule it has to beat.

    python3 sim.py                                   # the list of situations
    python3 sim.py storm --models out                # Primal, from this pod's out/ (as the studio left it)
    python3 sim.py storm --models out-nyx --line nyx # Nyx
    python3 sim.py storm --models ~/hyperion-models  # a folder downloaded from Hugging Face
    python3 sim.py all --models out-nyx --line nyx   # every situation: a score card for a new line
    python3 sim.py storm --api ENDPOINT --line nyx   # Nyx on RunPod's API (export RUNPOD_API_KEY=... first)
    python3 sim.py storm --models out --json         # the numbers, as JSON

--models is a folder laid out like the Hugging Face repo (kepler/, hermes/, orion/) or like the studio's out/
(kepler/, hermes/, orion/ too). A model that isn't there is left to the ordinary rule, and the sim says so.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import lines  # noqa: E402
from simulator.situations import SITUATIONS  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('situation', nargs='?', help='one of: %s, or all' % ', '.join(SITUATIONS))
    ap.add_argument('--models', help='the folder of trained files')
    ap.add_argument('--line', default='primal', choices=sorted(lines.LINES))
    ap.add_argument('--api', metavar='ENDPOINT', help='run it on RunPod\'s API instead (your endpoint\'s id; RUNPOD_API_KEY)')
    ap.add_argument('--seed', type=int, default=1, help='another seed: the same situation, another day')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)
    if not a.situation:
        for k, s in SITUATIONS.items():
            print('  %-9s %s: %s' % (k, s['name'], s['story']))
        return 0
    todo = list(SITUATIONS) if a.situation == 'all' else [a.situation]
    if a.situation != 'all' and a.situation not in SITUATIONS:
        raise SystemExit('There\'s no situation called "%s": %s, or all.' % (a.situation, ', '.join(SITUATIONS)))
    from simulator.report import text
    results = []
    for sit in todo:
        if a.api:
            from serve.client import Hyperion
            r = Hyperion(a.api).sim(sit, line=a.line, seed=a.seed)
        else:
            if not a.models:
                raise SystemExit('Which models? --models FOLDER (the trained files), or --api ENDPOINT (RunPod).')
            from simulator.models import Models
            from simulator.run import run
            r = run(sit, Models(os.path.expanduser(a.models), a.line), seed=a.seed)
        results.append(r)
        if not a.json:
            print(text(r))
    if a.json:
        json.dump(results[0] if len(results) == 1 else results, sys.stdout)
        print()
    elif len(results) > 1:
        won, of = sum(r['tally']['won'] for r in results), sum(r['tally']['of'] for r in results)
        print('\n  Every situation: %s did better than the ordinary rules on %d of %d counts.' % (lines.get(a.line)['name'], won, of))
    return 0


if __name__ == '__main__':
    sys.exit(main())
