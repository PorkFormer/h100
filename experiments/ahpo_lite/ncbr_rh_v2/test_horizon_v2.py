import unittest
import numpy as np
from horizon_v2 import allocate


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.t = np.array([[906, 2048, 2049, 4096, 4097, 6200, 6789, 8192]])
        self.b = np.array([[1, 0, 0, 0, 0, 0, 0, 0]])
        self.y = self.b.copy()
        self.a = np.array([[1.,-1,-1,-1,-1,-1,-1,-1]])
        self.e = np.array([[1,1,1,1,1,1,1,0]])

    def plan(self):
        return allocate(self.t,self.b,self.y,self.e,self.a)[0].tolist()

    def test_no_late_win_and_boundaries(self):
        self.assertEqual(self.plan(), [906,2048,2049,4096,2048,2048,2048,2048])

    def test_actual_late_win_only(self):
        self.y[0,4:] = 1
        self.b[0,4] = 1
        self.a[0,[4,5,7]] = 1
        self.assertEqual(self.plan()[4:], [2048,6200,2048,2048])

    def test_easy_threshold(self):
        self.t[0,:6] = 1000
        self.t[0,6] = 3000
        self.y[0,:5] = self.b[0,:5] = 1
        self.a[0,:5] = 1
        self.assertEqual(self.plan()[6],3000)
        self.y[0,5] = self.b[0,5] = self.a[0,5] = 1
        self.assertEqual(self.plan()[6],2048)

    def test_wrong_sign_or_missing_stop(self):
        self.a[0,2] = 0
        self.e[0,3] = 0
        self.assertEqual(self.plan()[2:4], [2048,2048])

    def test_nonmixed_no_expansion(self):
        self.b[:]=self.y[:]=0
        self.assertEqual(self.plan()[3],2048)

    def test_validation(self):
        self.y[0,1]=1
        with self.assertRaises(ValueError): self.plan()
        self.y[0,1]=0
        self.a[0,1]=np.nan
        with self.assertRaises(ValueError): self.plan()

    def test_permutation(self):
        rng=np.random.default_rng(42)
        t=rng.integers(1,8193,(1000,8))
        y=rng.integers(0,2,t.shape)
        b=np.where(t<=2048,y,0)
        a=rng.normal(size=t.shape)
        args=t,b,y,t<8192,a
        u=allocate(*args)
        self.assertTrue(((u==t)|(u==np.minimum(t,2048))).all())
        p=rng.permutation(8)
        np.testing.assert_array_equal(u[:,p],allocate(*(v[:,p] for v in args)))


if __name__ == '__main__':
    unittest.main()
