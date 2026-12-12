import json
import unittest
import numpy as np
from support import certificate, verify, graph


class SupportTest(unittest.TestCase):
    def test_triangle(self):
        p = np.ones((3,3), dtype=np.int8) - np.eye(3,dtype=np.int8)
        d = p[:,:,None]*p[:,None,:]*p[None,:,:]
        data = dict(W=np.ones(3), C=np.zeros(3), B=2, P=p, D=d)
        a = graph(data,3,2)
        self.assertEqual(a[0],{1,2})
        d[0,1,2] = 0
        with self.assertRaisesRegex(ValueError,'orientations'):
            graph(data,3,2)

    def test_color(self):
        for edges,expected in [([(0,1),(1,2),(2,3),(3,4),(4,0)],2),
                               ([(0,1),(1,2),(2,0),(3,4)],3)]:
            a = {i:set() for i in range(5)}
            for i,j in edges:
                a[i].add(j)
                a[j].add(i)
            doc = json.loads(json.dumps(certificate(a,set(a),3)))
            self.assertEqual(verify(a,set(a),doc)[0],expected)
            with self.assertRaisesRegex(ValueError,'edge'):
                verify(a,set(a),{'colors':[(i,1) for i in a]})
            doc['parts'].pop()
            with self.assertRaisesRegex(ValueError,'order'):
                verify(a,set(a),doc)


if __name__=='__main__':
    unittest.main()
