"""SCIP flower evidence, exercised with PySCIPOpt 6.2.1 and SCIP 10.0.2.

Capture flower_config after configuring the native model, before optimize.
Pass that snapshot and a fresh server-side JSON path to flower_report after
optimize. Keep the original JSON. Count its export and verification in the
same arm. This does not change SCIP settings or establish solve completion.

The plugin's frequency and scan switches are settings. Neither the handler
statistics nor a call count reveals whether individual ANDs or products were
actually scanned. No per-petal subtype, unique cut count, row identity, LP
improvement or certificate can be inferred from these aggregate counters.
"""
from hashlib import sha256
import json
from pathlib import Path

import pyscipopt


_PREFIX = 'separating/flower/'
_FIELDS = ('calls', 'root_calls', 'cutoffs', 'domreds_found', 'constraints_found',
           'cuts_found', 'cuts_added_via_pool', 'cuts_added_direct',
           'cuts_applied', 'cuts_applied_via_pool', 'cuts_applied_direct')
_CONTEXT = ('constraints/and/linearize', 'constraints/and/sepafreq',
            'presolving/maxrounds', 'separating/maxrounds', 'separating/maxroundsroot',
            'separating/maxcuts', 'separating/maxcutsroot', 'separating/maxruns')


def flower_config(model):
    """Take a JSON-safe configuration snapshot, without enabling a plugin."""
    params = model.getParams()
    flower = {k[len(_PREFIX):]: v for k, v in params.items() if k.startswith(_PREFIX)}
    if (type(flower.get('freq')) is not int or flower['freq'] < -1 or
            any(type(flower.get(key)) is not bool for key in ('scanand', 'scanproduct')) or
            any(type(flower.get(key)) is not int for key in
                ('maxstandard', 'maxoneflower', 'maxtwoflower', 'minnoverlaps'))):
        raise ValueError('missing or malformed flower configuration')
    return dict(pyscipopt=pyscipopt.__version__,
                scip=[model.getMajorVersion(), model.getMinorVersion(), model.getTechVersion()],
                flower=flower, context={k: params[k] for k in _CONTEXT})


def _unique(entries):
    result = dict(entries)
    if len(result) != len(entries):
        raise ValueError('duplicate SCIP statistics field')
    return result


def _invalid(value):
    raise ValueError('invalid JSON number in SCIP statistics: '+value)


def flower_counts(blob):
    """Replay the counters from an unmodified SCIP statistics JSON byte string."""
    table = json.loads(blob, object_pairs_hook=_unique, parse_constant=_invalid)
    try:
        row = table['separator']['plugins']['flower']
        counts = {key: row[key] for key in _FIELDS}
    except (KeyError, TypeError) as exc:
        raise ValueError('missing SCIP flower statistics') from exc
    if not all(type(v) is int and v >= 0 for v in counts.values()):
        raise ValueError('invalid SCIP flower counter')
    if ((counts['calls'] == 0 and any(counts.values())) or
            counts['root_calls'] > counts['calls'] or counts['cutoffs'] > counts['calls'] or
            counts['cuts_applied'] !=
            counts['cuts_applied_via_pool'] + counts['cuts_applied_direct']):
        raise ValueError('inconsistent SCIP flower counters')
    return counts


def stage_counts(blob, stage, status):
    """Permit only an absent whole table before SCIP_STAGE_SOLVING."""
    table = json.loads(blob, object_pairs_hook=_unique, parse_constant=_invalid)
    if type(table) is not dict or not all(
            type(table.get(k)) is dict for k in ('status', 'origprob', 'timing')):
        raise ValueError('missing or malformed SCIP statistics tables')
    reported = table['status'].get('status')
    if ((status == 'optimal' and reported != 'optimal solution found') or
            (status == 'timelimit' and reported != 'time limit reached')):
        raise ValueError('inconsistent SCIP solve status')
    if (status == 'timelimit' and type(stage) is int and 3 <= stage < 9 and
            'separator' not in table):
        return None
    if type(stage) is not int or stage < 9:
        raise ValueError('inconsistent SCIP stage or early export')
    return flower_counts(blob)


def flower_report(model, config, path):
    """Record counters for the current solve. A missing row never becomes zeros."""
    status = str(model.getStatus())
    if status == 'unknown':
        raise ValueError('missing SCIP solve status')
    actual = flower_config(model)
    if actual != config:
        raise ValueError('flower configuration changed')
    path = Path(path)
    # A fresh name prevents accidental reuse of an earlier solve's statistics.
    with path.open('xb'):
        pass
    model.writeStatisticsJson(str(path))
    blob = path.read_bytes()
    stage = int(model.getStage())
    counts = stage_counts(blob, stage, status)
    return dict(config=actual, status=status, statistics_sha256=sha256(blob).hexdigest(),
                frequency_enabled=actual['flower']['freq'] >= 0, actual_scan_count=None,
                stage=stage, counts=counts,
                unavailable=('before_solving' if counts is None else None))
