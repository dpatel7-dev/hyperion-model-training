"""How many CPU cores this machine really lets us use, and keeping each job's maths threads within its share.

os.cpu_count() says how many cores the whole machine has. Inside a container (a RunPod pod) that can be far more
than the container may use: a B200 pod sees all 192 of its host's cores but is allowed about 23. A job that starts
a process for every core it sees, each with a thread for every core, ends up with thousands of threads fighting over
23 cores, and everything waits, the GPU too. (Aegis's first start did exactly that: a load of 109, the GPU half idle.)

    cores()            the cores this process may really use: the container's limit when it has one
    limit_threads(n)   every process started from here on uses at most n threads for its maths (unless the person
                       running it already said how many, with OMP_NUM_THREADS and the like)
"""
import os

THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
CGROUP_V2 = '/sys/fs/cgroup/cpu.max'
CGROUP_V1 = ('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', '/sys/fs/cgroup/cpu/cpu.cfs_period_us')


def quota(v2=CGROUP_V2, v1=CGROUP_V1):
    """The container's CPU limit in cores (23.25, say), or None if it has none."""
    try:
        with open(v2) as f:
            most, period = f.read().split()[:2]
        if most != 'max' and int(period) > 0:
            return int(most) / int(period)
    except (OSError, ValueError):
        pass
    try:
        with open(v1[0]) as f:
            most = int(f.read())
        with open(v1[1]) as f:
            period = int(f.read())
        if most > 0 and period > 0:
            return most / period
    except (OSError, ValueError):
        pass
    return None


def cores(v2=CGROUP_V2, v1=CGROUP_V1):
    """The cores this process may really use (at least 1)."""
    n = os.cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        try:
            n = min(n, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    q = quota(v2, v1)
    if q:
        n = min(n, int(q))
    return max(1, n)


def limit_threads(n):
    """From here on, processes this one starts use at most n threads for their maths. A setting the person already
    made wins. Returns the number in force."""
    n = str(max(1, int(n)))
    for k in THREAD_VARS:
        os.environ.setdefault(k, n)
    return int(os.environ['OMP_NUM_THREADS'])
