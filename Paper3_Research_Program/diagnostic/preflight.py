"""Scheduled deterministic wiring only. Never load an external instance."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(HERE))
from guard import _WALL, run_one, child_limits
from identity import check, digest, encode, load, VERSIONS

_CHECKS = b'CHECKS 90\n'


def probe(expected):
    deadline = child_limits()
    os.chdir(os.environ['SLOT_DIRECTORY'])
    check(Path.cwd()==ROOT/'preflight', 'wrong preflight working directory')
    load(ROOT,expected)
    sys.path[:0]=[str(ROOT/'ordered'),str(ROOT/'products')]
    import numpy, scipy, highspy, pyscipopt
    from time import process_time
    import unittest
    from audit_results import _CONFIG
    from stats import flower_config
    m = pyscipopt.Model()
    m.setBoolParam('constraints/and/linearize',False)
    m.setBoolParam('separating/flower/scanand',True)
    m.setIntParam('separating/flower/freq',1)
    cfg = flower_config(m)
    deps = dict(python=list(sys.version_info[:3]),numpy=numpy.__version__,
                scipy=scipy.__version__,highs=highspy.Highs().version(),
                scip=cfg['scip'],pyscipopt=cfg['pyscipopt'])
    check(cfg==_CONFIG and deps==VERSIONS,'environment mismatch')
    tests = unittest.TestSuite()
    for part in ('ordered','products','diagnostic'):
        s = unittest.TestLoader().discover(str(ROOT/part))
        check(s.countTestCases()>0, 'no tests in '+part)
        tests.addTests(s)
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    check(result.wasSuccessful() and not result.skipped, 'failed wiring checks')
    check(process_time()<deadline,'preflight deadline')
    print('CHECKS',result.testsRun,flush=True)


def launch(expected):
    load(ROOT,expected)
    folder = ROOT/'preflight'
    folder.mkdir(mode=0o700,exist_ok=False)
    log = folder/'check.log'
    t = run_one([sys.executable,'-I','-B','-u',str(HERE/'preflight.py'),'check',expected],folder,log)
    body = log.read_bytes()
    print('PREFLIGHT',expected,digest(body),encode(t).decode().strip(),flush=True)
    check(t['rc']==0 and not t['wall_timeout'] and t['wall']<=_WALL and
          t['user']+t['system']<=30 and body.endswith(_CHECKS),'preflight failure')
    print('DONE classical preflight',flush=True)


if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='check':
        probe(sys.argv[2])
    else:
        launch(sys.argv[1])
