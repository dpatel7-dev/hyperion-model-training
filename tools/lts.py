"""Release tags, and Aether-LTS: Aether 1.0's saved models, tagged on Hugging Face, so Aether-LTS keeps them exactly
as they are for its whole term while Aether keeps learning.

Run it once a line's models are trained and saved (the studio saves them), with your Hugging Face token on this
machine (hf auth login, a "Write" token):

    python3 tools/lts.py --line aether                  # tags hyperion-aether, phaethon-aether and phaethon-code-aether
                                                         # as aether-1.0: Aether-LTS's files, from then on
    python3 tools/lts.py --line aether --version 1.1    # an Aether update's release (aether-1.1)

A tag is never moved: that's Aether-LTS's promise (the same files, so the same answers). A tag that's there already
is left as it is.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402

HF_USER = os.environ.get('HF_USER', 'dpateldev7')


def tag(line, version, api=None):
    """Tag each of the line's repos as <line>-<version>. Returns (repo, what happened) for each."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    name = '%s-%s' % (line, version)
    out = []
    for which, repo in sorted(lines.LINES[line]['hf'].items()):
        rid = '%s/%s' % (HF_USER, repo)
        try:
            have = [t.name for t in api.list_repo_refs(rid).tags]
        except Exception as e:
            out.append((rid, 'not there (%s)' % str(e)[:120]))
            continue
        if name in have:
            out.append((rid, 'already tagged %s: left as it is' % name))
            continue
        api.create_tag(rid, tag=name, tag_message='%s %s (Hyperion)' % (lines.LINES[line]['name'], version))
        out.append((rid, 'tagged %s' % name))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--line', default='aether', choices=[l for l in lines.LINES if not lines.LINES[l].get('lts')])
    ap.add_argument('--version', help='the release (default: the line\'s, %s for Aether)' % lines.LINES['aether']['version'])
    a = ap.parse_args(argv)
    version = a.version or lines.LINES[a.line].get('version') or '1.0'
    for rid, what in tag(a.line, version):
        print('%-40s %s' % (rid, what))
    lts = [l for l, L in lines.LINES.items() if L.get('lts', {}).get('of') == a.line and L.get('revision') == '%s-%s' % (a.line, version)]
    if lts:
        print('\n%s now always uses these files.' % ', '.join(lines.LINES[l]['name'] for l in lts))
    return 0


if __name__ == '__main__':
    sys.exit(main())
