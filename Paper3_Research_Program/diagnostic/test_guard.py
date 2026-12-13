"""Mocked guard wiring and one live delayed-poll regression."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import signal
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import guard


class Controller(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name in ('open', 'write', 'close', 'posix_spawn', 'wait4', 'killpg'):
            setattr(self, name, stack.enter_context(patch.object(guard.os, name)))
        self.clock = stack.enter_context(patch.object(guard.time, 'monotonic'))
        self.sleep = stack.enter_context(patch.object(guard.time, 'sleep'))
        self.open.return_value = 10
        self.posix_spawn.return_value = 318
        self.clock.side_effect = [100., 101.]
        self.usage = SimpleNamespace(ru_utime=2., ru_stime=0.2, ru_maxrss=12345)
        self.wait4.return_value = (318, 0, self.usage)
        self.args = (['/opt/py', 'test.py', 'a b;$(text)'], Path('/a b'), Path('new.log'))

    def test_spawn_contract_and_receipt(self):
        with patch.dict(os.environ, {'OMP_NUM_THREADS':'11', 'CUDA_VISIBLE_DEVICES':'1',
                                     'MKL_DOMAIN_NUM_THREADS':'MKL_ALL=8'}):
            receipt = guard.run_one(*self.args)
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '11')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '1')
        self.assertEqual(json.loads(json.dumps(receipt)),
                         dict(rc=0, user=2., system=0.2, wall=1., maxrss_kb=12345, wall_timeout=False))
        path, flags, mode = self.open.call_args.args
        self.assertEqual((path, mode), (self.args[2], 0o600))
        self.assertTrue(flags & os.O_EXCL and flags & os.O_CREAT and flags & os.O_NOFOLLOW)
        launcher, argv, env = self.posix_spawn.call_args.args
        self.assertEqual(launcher, '/usr/bin/prlimit')
        self.assertEqual(argv, (launcher, '--cpu=30:30', '--core=0:0', '--',
                                *self.args[0]))
        self.assertEqual(env['SLOT_DIRECTORY'], '/a b')
        kwargs = self.posix_spawn.call_args.kwargs
        self.assertEqual((kwargs['setpgroup'], kwargs['setsigmask']), (0, ()))
        for signum in (signal.SIGPROF, signal.SIGXCPU):
            self.assertIn(signum, kwargs['setsigdef'])
        for dst in (1, 2):
            self.assertIn((os.POSIX_SPAWN_DUP2, 10, dst), kwargs['file_actions'])
        for name in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT','OPENBLAS_NUM_THREADS',
                     'MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            self.assertEqual(env[name], '1')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        self.assertNotIn('MKL_DOMAIN_NUM_THREADS', env)
        self.killpg.assert_not_called()
        self.write.assert_not_called()
        self.wait4.assert_called_once_with(318, os.WNOHANG)
        self.close.assert_called_once_with(10)

    def test_existing_log_never_spawn(self):
        self.open.side_effect = FileExistsError
        with self.assertRaises(FileExistsError):
            guard.run_one(*self.args)
        self.posix_spawn.assert_not_called()
        self.write.assert_not_called()

    def test_nonzero_and_signal(self):
        for status, expected in ((125 << 8, 125), (int(signal.SIGPROF) | 128, -signal.SIGPROF)):
            self.clock.side_effect = [0., 1.]
            self.wait4.return_value = (318, status, self.usage)
            result = guard.run_one(*self.args)
            self.assertEqual(result['rc'], expected)
            self.assertFalse(result['wall_timeout'])
            self.assertIn(b'GUARD_EXIT', self.write.call_args.args[1])
        self.killpg.assert_not_called()

    def test_timeout_and_specific_reap(self):
        self.clock.side_effect = [40., 41., 220., 220.01]
        self.wait4.side_effect = [(0, 0, None), (0, 0, None), (318, 9, self.usage)]
        result = guard.run_one(*self.args)
        self.assertEqual((result['rc'], result['wall_timeout']), (-9, True))
        self.sleep.assert_called_once()
        self.killpg.assert_called_once_with(318, signal.SIGKILL)
        self.assertEqual(self.wait4.call_args_list,
                         [call(318, os.WNOHANG), call(318, os.WNOHANG), call(318, 0)])
        self.assertIn(b'wall_timeout=True', self.write.call_args.args[1])

    def test_late_reap_does_not_signal(self):
        self.clock.side_effect = [0.0, 181.0]
        result = guard.run_one(*self.args)
        self.assertEqual((result['rc'], result['wall'], result['wall_timeout']), (0, 181.0, True))
        self.wait4.assert_called_once_with(318, os.WNOHANG)
        self.killpg.assert_not_called()
        self.write.assert_called_once_with(10, b'\nGUARD_EXIT rc=0 wall_timeout=True\n')

    def test_timeout_zombie_race(self):
        self.clock.side_effect = [0., 180., 180.]
        self.wait4.side_effect = [(0, 0, None), (318, 0, self.usage)]
        self.killpg.side_effect = ProcessLookupError
        result = guard.run_one(*self.args)
        self.assertEqual((result['rc'], result['wall_timeout']), (0, True))

    def test_launch_error(self):
        self.posix_spawn.side_effect = FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            guard.run_one(*self.args)
        self.assertIn(b'GUARD_ERROR', self.write.call_args.args[1])
        self.killpg.assert_not_called()
        self.close.assert_called_once_with(10)

    def test_reject_relative_interpreter(self):
        with self.assertRaises(ValueError):
            guard.run_one(['python3'], '/dir', 'log')
        self.posix_spawn.assert_not_called()
        self.close.assert_called_once_with(10)

    def test_interrupted_controller_reaps(self):
        self.wait4.side_effect = [(0, 0, None), (0, 0, None), (318, 9, self.usage)]
        self.sleep.side_effect = RuntimeError('interrupted')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            guard.run_one(*self.args)
        self.killpg.assert_called_once_with(318, signal.SIGKILL)
        self.assertEqual(self.wait4.call_args, call(318, 0))
        self.close.assert_called_once_with(10)

    def test_interrupt_after_reap_does_not_signal(self):
        self.wait4.side_effect = [KeyboardInterrupt(), ChildProcessError()]
        with self.assertRaises(KeyboardInterrupt):
            guard.run_one(*self.args)
        self.killpg.assert_not_called()

    def test_unexpected_reaper_does_not_signal(self):
        self.wait4.side_effect = ChildProcessError
        with self.assertRaises(ChildProcessError):
            guard.run_one(*self.args)
        self.killpg.assert_not_called()


class LiveController(unittest.TestCase):
    def test_delayed_poll_after_child_exit(self):
        def delay(_):
            # Wait for exit without reaping, leaving the status for the second poll.
            os.waitid(os.P_PID, wait4.call_args.args[0], os.WEXITED | os.WNOWAIT)

        argv = [sys.executable, '-I', '-B', '-c', 'import time; time.sleep(0.20)']
        with TemporaryDirectory() as tmp, patch.object(guard, '_WALL', 0.12), \
                patch.object(guard.os, 'wait4', wraps=os.wait4) as wait4, \
                patch.object(guard.os, 'killpg') as killpg, patch.object(guard.time, 'sleep', delay):
            log = Path(tmp)/'child.log'
            result = guard.run_one(argv, tmp, log)
            self.assertEqual(wait4.call_count, 2)
            killpg.assert_not_called()
            self.assertEqual(result['rc'], 0)
            self.assertGreater(result['wall'], 0.12)
            self.assertTrue(result['wall_timeout'])
            self.assertIn(b'GUARD_EXIT rc=0 wall_timeout=True', log.read_bytes())


class Child(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, guard._environment(), clear=True))
        for owner, names in [(resource, ('setrlimit','getrlimit')),
                             (signal, ('signal','pthread_sigmask','setitimer','getitimer')),
                             (guard.time, ('process_time',)), (os, ('listdir',))]:
            for name in names:
                setattr(self, name, stack.enter_context(patch.object(owner, name)))
        self.getrlimit.return_value = (30, 30)
        self.getitimer.return_value = (29., 0.)
        self.process_time.side_effect = [0.75, 0.8]
        self.listdir.return_value = ['123']

    def test_absolute_deadline(self):
        self.assertEqual(guard.child_limits(), 29.5)
        self.setrlimit.assert_any_call(resource.RLIMIT_CPU, (30, 30))
        self.signal.assert_called_once_with(signal.SIGPROF, signal.SIG_DFL)
        self.pthread_sigmask.assert_called_once_with(signal.SIG_UNBLOCK,
                                                   {signal.SIGPROF, signal.SIGXCPU})
        self.setitimer.assert_called_once_with(signal.ITIMER_PROF, 29.85-0.75)

    def test_no_disarm_on_exhaustion(self):
        self.process_time.side_effect = [29.85]
        with self.assertRaises(TimeoutError):
            guard.child_limits()
        self.setitimer.assert_not_called()

    def test_no_work_after_soft_deadline(self):
        self.process_time.side_effect = [29.49, 29.5]
        with self.assertRaises(TimeoutError):
            guard.child_limits()
        self.setitimer.assert_called_once()

    def test_unsafe_environment(self):
        for change in ({'OPENBLAS_NUM_THREADS':'2'}, {'CUDA_VISIBLE_DEVICES':'0'},
                       {'MKL_DOMAIN_NUM_THREADS':'MKL_ALL=8'}):
            self.process_time.side_effect = [0.1]
            with patch.dict(os.environ, change), self.assertRaises(RuntimeError):
                guard.child_limits()

    def test_multiple_os_threads(self):
        self.listdir.return_value = ['123', '124']
        with self.assertRaises(RuntimeError):
            guard.child_limits()

    def test_missed_guard(self):
        self.getrlimit.return_value = (30, 31)
        with self.assertRaises(RuntimeError):
            guard.child_limits()
        self.getrlimit.return_value = (30, 30)
        self.getitimer.return_value = (0., 0.)
        with self.assertRaises(RuntimeError):
            guard.child_limits()


if __name__ == '__main__':
    unittest.main()
