"""python3 -m peachytime status | read FOLDER"""
import json
import sys
import time

import peachytime as P


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__.strip() + '\n\n' + P.__doc__.split('\n\n')[-1].strip())
        return 0
    if argv[0] == 'status':
        try:
            print(json.dumps(json.load(open(P.FILE)), indent=1))
        except (OSError, ValueError):
            print('No worker on this machine has said anything yet (%s).' % P.FILE)
            return 1
        return 0
    if argv[0] == 'read' and len(argv) > 1:
        files = P.weight_files(argv[1])
        size = sum(s for _, s in files)
        t0 = time.time()
        got = P.prefetch(files)
        secs = max(1e-6, time.time() - t0)
        print('Read %.1f of %.1f GB in %.1f s (%.2f GB/s), from %d files.' % (got / 1e9, size / 1e9, secs, got / 1e9 / secs, len(files)))
        return 0
    print('python3 -m peachytime status | read FOLDER')
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
