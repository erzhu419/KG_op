"""One scheduleurm shard. Print compact receipts only. Retain failures in place."""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import sys
from time import process_time, monotonic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(HERE))
from audit_results import verify_events, verify_prefix
from guard import _WALL, run_one
from identity import SLOTS, check, digest, encode, load, read, slot_id


def _event(row):
    """Apply the same envelope checks even when recovering just the warm start."""
    check(type(row) is dict and set(row)=={'cpu','event'},'bad event record')
    cpu = row['cpu']
    check(type(cpu) is float and math.isfinite(cpu) and 0.0<=cpu<30.0,'bad event clock')
    return row['event']


def validate(folder, stamp, mode, timing):
    """Verify one finished journal, or retain its prefix as incomplete."""
    wall = timing['wall']
    check(type(wall) is float and math.isfinite(wall) and wall>=0,'bad wall clock')
    entry = dict(n_lp=0, last='spawn', failure=None, outcome=None,
                 last_cpu=None, dependency=None, warm_sha=None)
    last = 0.0
    n = int(stamp["slot"].split("_")[2])

    def timed(name, stamped=False):
        nonlocal last
        row = read((folder/name).read_bytes())
        if stamped:
            check(all(row[k]==v for k,v in stamp.items()),'wrong identity at '+name)
        cpu = row['cpu']
        check(type(cpu) is float and last<=cpu<30,'bad clock')
        entry['last_cpu'] = last = cpu
        return row

    started = (folder/'start.json').exists()
    ready = (folder/'input.json').exists()
    if started:
        timed('start.json',True)
        entry['last'] = 'start'
    if ready:
        check(started,'input before start')
        entry['dependency'] = timed('input.json',True)['deps']
        entry['last'] = 'input'
    names = sorted(p.name for p in folder.glob('e*.json'))
    check(not names or ready,'events without input')
    check(names==[f'e{i:03d}.json' for i in range(len(names))],'event gap')
    events = [_event(timed(name)) for name in names]
    verify_prefix(mode,n,events)
    if events:
        entry['warm_sha'] = digest(encode(events[0]))
        entry['last'] = events[-1]['stage']
        entry['n_lp'] = sum(e['stage']=='lp' for e in events)
    if (folder/'failure.json').exists():
        failure = timed('failure.json')
        entry['failure'] = [failure['kind'],failure['detail']]
    if timing['rc'] or timing['wall_timeout'] or wall>_WALL:
        return entry
    check(not entry['failure'] and not list(folder.glob('*.partial')),'nonterminal files')
    result = timed('result.json',True)['outcome']
    check(last<=29.5,'late result')
    verify_events(mode,n,events,result)
    if mode!='ordered':
        check(digest((folder/'stats.json').read_bytes())==result['flower']['statistics_sha256'],
              'statistics changed')
    entry.update(last='rescored',outcome=result)
    return entry


def invalid_result(folder, mode, n, exc):
    # A later corrupt event, invalid timing or an overrun must not hide
    # a complete warm record. A malformed first event blocks the case join.
    warm = None
    first = folder/'e000.json'
    if first.exists():
        try:
            event = _event(read(first.read_bytes()))
            verify_prefix(mode,n,[event])
            warm = digest(encode(event))
        except Exception:
            warm = 'malformed'
    elif any(folder.glob('e*.json')):
        warm = 'malformed'
    return dict(invalid=[type(exc).__name__,str(exc)[:180]],outcome=None,warm_sha=warm)


def attempt(index, manifest, expected, input_root):
    key,mode = SLOTS[index]
    name = slot_id(index)
    stamp = dict(manifest=expected,slot=name,array=manifest['cases'][key])
    folder = ROOT/'attempts'/name
    folder.mkdir(mode=0o700, exist_ok=False)
    cmd = [sys.executable,'-I','-B','-u',str(HERE/'worker.py'),str(index),expected,str(input_root)]
    timing = run_one(cmd,folder,folder/'worker.log')
    cost = timing['user']+timing['system']
    try:
        check(0<cost<=30,'child CPU outside reserved range')
        result = validate(folder,stamp,mode,timing)
    except Exception as exc:
        result = invalid_result(folder,mode,int(key.split('_')[1]),exc)
    # Include even failed and partial files in the retained inventory.
    files = {path.name:digest(path.read_bytes()) for path in sorted(folder.iterdir())}
    inventory = encode(files)
    with (folder/'inventory.json').open('xb') as stream:
        stream.write(inventory)
    receipt = encode(dict(stamp, timing=timing, result=result, inventory=digest(inventory)))
    with (folder/'receipt.json').open('xb') as stream:
        stream.write(receipt)
    return name, digest(receipt), receipt.decode('utf-8').strip()


def run(expected, inputs, start, end, workers):
    cpu,wall = process_time(),monotonic()
    check(0<=start<end<=len(SLOTS) and 1<=workers<=end-start,'shard')
    check(Path.cwd()==ROOT,'wrong working directory')
    source = Path(inputs).resolve(strict=True)
    manifest = load(ROOT,expected)
    attempts = ROOT/'attempts'
    attempts.mkdir(mode=0o700,exist_ok=True)
    indexes = range(start,end)
    check(not any((attempts/slot_id(i)).exists() for i in indexes),'attempt already reserved')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(attempt,i,manifest,expected,source) for i in indexes]
        for task in tasks:
            name,sha,line = task.result()
            print('RECEIPT',name,sha,line,flush=True)
    # A successful collector certifies a complete set of attempts, including
    # all unsuccessful outcomes. It cannot certify a solver or an algorithm.
    print('COLLECTED',expected,start,end,workers,process_time()-cpu,monotonic()-wall,flush=True)
    print('DONE classical receipts',flush=True)


if __name__=='__main__':
    check(len(sys.argv)==6,'expected manifest, input path, start, end, workers')
    run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
