"""Stage 2, versioned from diagnostic.guard. One 120s CPU slot per direct child. Python 3.10, util-linux and /proc.

The worker calls child_limits() before solver and numerical imports. Worker
code must keep solver threads at one, avoid subprocesses, and leave timers
and signal handlers alone. The controller must retain normal SIGCHLD handling
and exclusively reap its own spawned PIDs. This is not a process-tree CPU cap.
"""
import fcntl
import os
import resource
import signal
import time


_CPU = 120
_PROFILE = 119.5
_DEADLINE = 118.5
_WALL = 360.0
_PRLIMIT = '/usr/bin/prlimit'
_SETTINGS = dict.fromkeys((
    'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_MAX_ACTIVE_LEVELS', 'KMP_NUM_THREADS',
    'BLAS_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'OPENBLAS_DEFAULT_NUM_THREADS', 'GOTO_NUM_THREADS', 'MKL_NUM_THREADS',
    'BLIS_NUM_THREADS', 'BLIS_JC_NT', 'BLIS_PC_NT', 'BLIS_IC_NT', 'BLIS_JR_NT', 'BLIS_IR_NT',
    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS',
    'NUMBA_NUM_THREADS', 'RAYON_NUM_THREADS', 'TBB_NUM_THREADS',
    'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS',
    'PYTHONUNBUFFERED', 'PYTHONDONTWRITEBYTECODE',
), '1')
_SETTINGS.update(OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE', PYTHONHASHSEED='0',
                 CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='',
                 NVIDIA_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                 GPU_DEVICE_ORDINAL='')


def _environment():
    env = os.environ.copy()
    env.pop('MKL_DOMAIN_NUM_THREADS', None)
    env.update(_SETTINGS)
    return env


def child_limits():
    """Worker entry only. Return the absolute process_time() cutoff, not a duration."""
    # exec retains CPU already consumed by the launcher and interpreter.
    resource.setrlimit(resource.RLIMIT_CPU, (_CPU, _CPU))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if resource.getrlimit(resource.RLIMIT_CPU) != (_CPU, _CPU):
        raise RuntimeError('CPU limit was not installed')
    signal.signal(signal.SIGPROF, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPROF, signal.SIGXCPU})
    remaining = _PROFILE - time.process_time()
    if remaining <= 0:
        raise TimeoutError('process CPU budget already exhausted')
    signal.setitimer(signal.ITIMER_PROF, remaining)
    if signal.getitimer(signal.ITIMER_PROF)[0] <= 0:
        raise RuntimeError('CPU profile timer was not installed')
    bad = [k for k, v in _SETTINGS.items() if os.environ.get(k) != v]
    if 'MKL_DOMAIN_NUM_THREADS' in os.environ:
        bad.append('MKL_DOMAIN_NUM_THREADS')
    if bad:
        raise RuntimeError('unexpected worker environment '+','.join(bad))
    if len(os.listdir('/proc/self/task')) != 1:
        raise RuntimeError('worker must start with one OS thread')
    if time.process_time() >= _DEADLINE:
        raise TimeoutError('worker CPU deadline passed during startup')
    return _DEADLINE


def _open_log(log):
    fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL |
                 os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    if fd >= 3:
        return fd
    try:
        return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
    finally:
        os.close(fd)


def _spawn(argv, cwd, fd):
    if isinstance(argv, (str, bytes)):
        raise ValueError('argv must be a sequence of arguments')
    args = tuple(os.fspath(x) for x in argv)
    if not args or not all(isinstance(x, str) for x in args) or not os.path.isabs(args[0]):
        raise ValueError('expected absolute interpreter path and text arguments')
    # prlimit installs both limits before exec of the interpreter, in
    # the same PID. The child changes directory itself before opening files.
    cmd = (_PRLIMIT, f'--cpu={_CPU}:{_CPU}', '--core=0:0', '--', *args)
    env = _environment()
    env['SLOT_DIRECTORY'] = os.path.abspath(cwd)
    actions = ((os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
               (os.POSIX_SPAWN_DUP2, fd, 1), (os.POSIX_SPAWN_DUP2, fd, 2),
               (os.POSIX_SPAWN_CLOSE, fd))
    return os.posix_spawn(_PRLIMIT, cmd, env, file_actions=actions,
                          setpgroup=0, setsigmask=(),
                          setsigdef=(signal.SIGPROF, signal.SIGXCPU, signal.SIGPIPE,
                                     signal.SIGINT, signal.SIGTERM))


def _kill_and_reap(pid):
    # The caller has not reaped this PID. The child is its own group leader.
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The process may already be a zombie.
    return os.wait4(pid, 0)


def _wait(pid, start):
    try:
        while True:
            done, status, usage = os.wait4(pid, os.WNOHANG)
            if done == pid:
                # Reaped. Leave the elapsed wall check to run_one without signalling.
                return status, usage, False
            left = start + _WALL - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(0.025, left))
    except ChildProcessError:
        # An unexpected external reaper invalidates ownership of the PID.
        raise
    except BaseException:
        # Recheck ownership after an interrupt, which may even have occurred
        # between the successful wait4 syscall and unpacking its return value.
        try:
            if os.wait4(pid, os.WNOHANG)[0] == 0:
                _kill_and_reap(pid)
        except ChildProcessError:
            pass
        raise
    _, status, usage = _kill_and_reap(pid)
    return status, usage, True


def run_one(argv, cwd, log):
    """Run one absolute interpreter command, safely callable from a worker thread.

    log is relative to the controller or absolute. It must not exist. The same
    descriptor receives stdout and stderr. Nonzero exit and timeout are logged.
    Controller errors without reliable child accounting propagate to the caller.
    """
    fd = _open_log(log)
    try:
        start = time.monotonic()
        pid = _spawn(argv, cwd, fd)
        status, usage, timeout = _wait(pid, start)
        wall = time.monotonic() - start
        wall_timeout = bool(timeout or wall > _WALL)
        rc = os.waitstatus_to_exitcode(status)
        receipt = dict(rc=rc, user=usage.ru_utime, system=usage.ru_stime,
                       wall=wall, maxrss_kb=usage.ru_maxrss, wall_timeout=wall_timeout)
        if wall_timeout or rc != 0:
            os.write(fd, f'\nGUARD_EXIT rc={rc} wall_timeout={wall_timeout}\n'.encode('ascii'))
        return receipt
    except BaseException as exc:
        os.write(fd, f'\nGUARD_ERROR {type(exc).__name__} {exc}\n'.encode('utf-8', 'replace'))
        raise
    finally:
        os.close(fd)
