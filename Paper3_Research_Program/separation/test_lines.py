"""Exact wiring checks. All examples are hand-sized; no optimization benchmark."""
import unittest
from itertools import combinations
from fractions import Fraction as Q
from line_screen import labels, screen, integer_bound


def gadget(edges):
    """0 is common; each vertex has c,v and each edge z,w."""
    v = 1+max(max(e) for e in edges)
    triples=[]
    for index,(i,j) in enumerate(edges):
        z = 2*v+1+2*index
        triples += [(2*i+1,2*j+1,z), (0,z,z+1), (2*i+2,2*j+2,z+1)]
    return 1+2*v+2*len(edges), triples


class Checks(unittest.TestCase):
    def test_renamed(self):
        # K=6,d=4. Local coherent rank-three fixture only.
        # The larger ambient hypothesis of the general theorem is unnecessary
        # for this wiring check. Pass no labels to the recognition function.
        names = [6,10,2,9,13,15,11,8,7,3,4,14,1,5,12]
        y = {e: Q(2,21) if names[e[0]]^names[e[1]]^names[e[2]]==0 else Q(1,63)
             for e in combinations(range(15),3)}
        self.assertEqual(sum(y.values()),10)
        for i,j in combinations(range(15),2):
            self.assertEqual(sum(val for e,val in y.items() if i in e and j in e),Q(2,7))
        out=screen(15,5,y)
        self.assertEqual((out['status'],out['lhs'],out['rhs']),('YES',Q(10,3),2))
        self.assertEqual(len(out['triples']),35)
        self.assertEqual(out['upper'],out['lhs'])
        self.assertEqual(set(out['triples']),{e for e in y if y[e]==Q(2,21)})

    def test_uniform(self):
        y = dict.fromkeys(combinations(range(15),3),Q(10,455))
        out=screen(15,5,y)
        self.assertEqual((out['status'],out['upper']),('NO',Q(10,13)))

    def test_inconsistent(self):
        n,T=gadget([(0,1),(0,2),(1,2)])
        self.assertEqual(len({pair for e in T for pair in combinations(e,2)}),27)
        self.assertIsNone(labels(n,T))
        self.assertIsNotNone(labels(n,T[:-1]))
        n,T=gadget([(0,1),(1,2),(2,3),(0,3)])
        self.assertIsNotNone(labels(n,T))

    def test_greedy_miss(self):
        # A weighted oracle-input example, no moment feasibility asserted.
        # Four repeated motifs, k=5. The two lighter triples per motif are
        # mutually compatible, but the greedy scan takes only the heavy one.
        y = {}
        alternative = []
        for start in range(0,20,5):
            a,b,c,d,e=range(start,start+5)
            y[a,b,c]=Q(2,5)
            y[a,b,d]=y[a,c,e]=Q(3,10)
            alternative.extend([(a,b,d),(a,c,e)])
        out=screen(20,5,y)
        self.assertEqual((out['status'],out['lhs']),('UNKNOWN',Q(8,5)))
        self.assertIsNotNone(labels(20,alternative))
        self.assertEqual(sum(y[e] for e in alternative),Q(12,5))

    def test_padding_arithmetic(self):
        self.assertEqual(integer_bound(9),8)
        lines = [e for e in combinations(range(1,16),3) if e[0]^e[1]^e[2]==0]
        self.assertEqual(len(lines),35)
        self.assertEqual({sum(i in e for e in lines) for i in range(1,16)},{7})
        for E,L in ((1,1),(3,2),(3,3),(7,4),(8,8)):
            p=100*E
            w=Q(8)/(2*E+L+35*p-Q(1,2))
            self.assertLess((14*E+Q(9*E,4)+Q(75*p,2))*w,Q(87,10))
            self.assertLess(max(2,Q(max(E,7)+3,4))*w,Q(1,100))
            self.assertLess((3*E+35*p)*w,12)
            self.assertLess((2*E+L-1+35*p)*w,8)
            self.assertGreater((2*E+L+35*p)*w,8)

    def test_reject_bad_input(self):
        for y in ({(0,1,2):0.5},{(0,1,2):0,(2,1,0):1},
                  {(0,1,1):1},{(0,1,4):1},{(0,1,2):-1}):
            with self.assertRaises(ValueError):
                screen(4,3,y)


if __name__=="__main__":
    unittest.main(verbosity=2)
