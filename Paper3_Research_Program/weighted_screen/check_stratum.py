"""Check a size stratum separately from the eight illustrative entries."""
from pathlib import Path
import csv
import sys
if not __debug__:
    raise RuntimeError("Validation requires assertions")
rows=list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))
assert len(rows)==len({(r['n'],r['d'],r['i']) for r in rows})==320
grid={(int(r['d']),int(r['i'])):r for r in rows if int(r['n'])==80}
assert set(grid)=={(d,i)for d in (25,50,75,100)for i in range(1,11)}
assert all(r['minimum15_total']==r['minimum15_count'] for r in rows)
assert sum(int(r['minimum15_total'])>=6 for r in rows)==260
assert sum(int(r['minimum15_total'])==15 for r in rows)==137
undecided={k for k,r in grid.items() if int(r['minimum15_total'])<6}
assert undecided=={(25,3),(25,10),(50,5),(100,3),(100,10)}
assert all(int(r['b'])>=750 for (d,i),r in grid.items() if i<=2)
print('n=80',len(grid)-len(undecided),'excluded',len(undecided),'unresolved',sorted(undecided))
print('n=80 first two IDs x 4 densities all fit 15')
print('Total 260 excluded for the five-item limit, 137 known to fit any fifteen')
