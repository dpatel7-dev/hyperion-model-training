"""Euclid-Lambda learns, on the students' pod: a LoRA on Qwen3.8-27B from its teacher's runs that checked out (made on
the teacher's pod, train_lambda/practice_euclid.py), on its turn of the GPU. The studio starts this.

    HYPERION_LINE=lambda python3 train_lambda/euclid.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from common import status as S  # noqa: E402
from common.gpulock import turn  # noqa: E402
from train_lambda import fetch  # noqa: E402


def main():
    out = os.path.join(HERE, lines.out('euclid'))
    status = S.Status('euclid', S.EUCLID_STAGES, fresh=not os.path.exists(os.path.join(out, 'lora')))
    status.update(about='%s · a LoRA on %s, from its teacher\'s 3D models' % (lines.name('euclid'), lines.settings('euclid')['brain'].split('/')[-1]),
                  force=True)
    status.stage('from the teacher')
    data = os.path.join(out, 'practice.jsonl')
    if not os.path.exists(data):
        fetch.teacher_data('euclid')
    if not os.path.exists(data):
        status.failed('the teacher\'s models aren\'t here (train_lambda/fetch.py): nothing to learn from')
        return 1
    n = sum(1 for ln in open(data) if ln.strip())
    status.update(note='%d of the teacher\'s models that checked out' % n, force=True)
    status.stage_done()
    status.stage('waiting for the GPU')
    with turn('27b', status):
        status.stage_done()
        if not os.path.exists(os.path.join(out, 'lora', 'adapter_config.json')):
            code = subprocess.call([sys.executable, '-u', os.path.join(HERE, 'train_code', 'learn.py'), '--job', 'euclid', '--out', out], cwd=HERE)
            if code:
                S.Status('euclid', S.EUCLID_STAGES).failed('learning stopped (exit %d): press l to see why' % code)
                return code
    S.Status('euclid', S.EUCLID_STAGES).done('%s learned from %d of its teacher\'s models that checked out' % (lines.name('euclid'), n))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        S.Status('euclid', S.EUCLID_STAGES).failed('%s: %s' % (type(e).__name__, e))
        raise
