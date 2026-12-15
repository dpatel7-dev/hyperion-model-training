"""Where the teacher stage's work goes, and how the students' pod gets it back (train_lambda/README.md).

The teacher pod uploads to the line's files repo on Hugging Face (dpateldev7/hyperion-lambda), under teacher/:
    teacher/phaethon-general.jsonl    Phaethon's everyday answers, in its character      -> out-lambda/phaethon/data/general.jsonl
    teacher/code-practice.jsonl       Phaethon Code's fixes that passed                  -> out-lambda/code/practice.jsonl
    teacher/euclid-practice.jsonl     Euclid's models that checked out                   -> out-lambda/euclid/practice.jsonl
    teacher/computer-practice.jsonl   everyday jobs on its own computer, checked         -> out-lambda/computer/practice.jsonl
    teacher/phaethon-chat.jsonl       Phaethon Writer's and Tutor's replies that passed  -> out-lambda/phaethon/data/chat.jsonl
    teacher/report.json               how many of each, what it cost, how to ask Kimi

    python3 train_lambda/fetch.py           # on the students' pod: get them all into place
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402

USER = os.environ.get('HF_USER', 'dpateldev7')
LINE = 'lambda'
FILES = {'phaethon': ('teacher/phaethon-general.jsonl', os.path.join('phaethon', 'data', 'general.jsonl')),
         'code': ('teacher/code-practice.jsonl', os.path.join('code', 'practice.jsonl')),
         'euclid': ('teacher/euclid-practice.jsonl', os.path.join('euclid', 'practice.jsonl')),
         'computer': ('teacher/computer-practice.jsonl', os.path.join('computer', 'practice.jsonl')),
         'chat': ('teacher/phaethon-chat.jsonl', os.path.join('phaethon', 'data', 'chat.jsonl'))}
WHAT = {'computer': 'the computer jobs', 'chat': 'Phaethon Writer and Tutor'}


def called(job, line=LINE):
    """How to say what a file is for, in a message."""
    return WHAT.get(job) or lines.name(job, line)


def computer_rows(job, line=LINE):
    """The teacher's computer runs this model learns from (lines.py: its 'computer' areas), fetched if they aren't
    here yet. [] when the line has none."""
    try:
        areas = lines.settings(job, line).get('computer')
    except KeyError:
        return []
    if not areas:
        return []
    p = local('computer', line)
    if not os.path.exists(p):
        teacher_data('computer', line)
    if not os.path.exists(p):
        return []
    out = []
    for ln in open(p, encoding='utf-8'):
        if ln.strip():
            row = json.loads(ln)
            if row.get('area') in areas:
                out.append(row)
    return out


def repo_id(line=LINE):
    return '%s/%s' % (USER, lines.get(line)['hf']['files'])


def local(job, line=LINE):
    return os.path.join(HERE, lines.out(line=line), FILES[job][1])


def upload(report, line=LINE, api=None):
    """The teacher pod: send each model's teacher data (and the report) to the line's files repo, private."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get('HF_TOKEN'))
    rid = repo_id(line)
    api.create_repo(rid, private=True, exist_ok=True)
    sent = []
    for job, (remote, _) in FILES.items():
        p = local(job, line)
        if os.path.exists(p) and os.path.getsize(p):
            api.upload_file(path_or_fileobj=p, path_in_repo=remote, repo_id=rid,
                            commit_message='%s, from the teacher (Kimi K3.1 Pro)' % remote)
            sent.append(remote)
    tmp = os.path.join(HERE, lines.out(line=line), 'teacher-report.json')
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with open(tmp, 'w') as f:
        json.dump(report, f, indent=1)
    api.upload_file(path_or_fileobj=tmp, path_in_repo='teacher/report.json', repo_id=rid, commit_message='the teacher\'s report')
    return sent + ['teacher/report.json']


def teacher_data(job=None, line=LINE, download=None):
    """The students' pod: get the teacher's data for one model (or all) into place, if it isn't here yet. Returns
    the jobs that have it now."""
    if download is None:
        from huggingface_hub import hf_hub_download as download
    have = []
    for j in ([job] if job else list(FILES)):
        dst = local(j, line)
        if not os.path.exists(dst):
            try:
                got = download(repo_id=repo_id(line), filename=FILES[j][0], token=os.environ.get('HF_TOKEN') or None)
            except Exception as e:
                print('The teacher\'s data for %s isn\'t on Hugging Face (%s).' % (called(j, line), str(e)[:120]), flush=True)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(got, dst)
        have.append(j)
    return have


def report(line=LINE, download=None):
    if download is None:
        from huggingface_hub import hf_hub_download as download
    try:
        return json.load(open(download(repo_id=repo_id(line), filename='teacher/report.json', token=os.environ.get('HF_TOKEN') or None)))
    except Exception:
        return None


if __name__ == '__main__':
    got = teacher_data()
    print('Got the teacher\'s data for: %s' % (', '.join(got) or 'nothing'))
    sys.exit(0 if len(got) == len(FILES) else 1)
