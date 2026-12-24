from unittest import TestCase
import numpy as np
from horizon import observe, update_memory, allocate


class TestHorizon(TestCase):
    def setUp(self):
        self.t = np.array([[1200, 2048, 2049, 4096, 4097, 5900, 6800, 8192]])
        self.b = np.array([[1, 0, 0, 0, 0, 0, 0, 0]])
        self.y = np.array([[1, 0, 0, 0, 0, 1, 1, 0]])
        self.e = np.array([[1, 1, 1, 1, 1, 1, 1, 0]])
        self.a = np.array([[1., -1, -1, -1, -1, 1, -.2, -1]])

    def plan(self, history=False):
        return allocate(self.t,self.b,self.y,self.e,self.a,[history])[0].tolist()

    def test_both_boundaries_and_negative_correct(self):
        self.assertEqual(self.plan(), [1200,2048,2049,4096,2048,5900,2048,2048])

    def test_history_missing_recovery_and_easy_reset(self):
        st = update_memory(set(), ['q'], observe(self.t,self.b,self.y,self.e,[0]))
        self.assertEqual(st, {'q'})
        self.y[:] = self.b
        self.assertEqual(self.plan(False)[3],2048)
        self.assertEqual(self.plan('q' in st)[3],4096)
        self.assertEqual(update_memory(st, ['q'],observe(self.t,self.b,self.y,self.e,[1])),st)
        self.t[0,:6] = 900
        self.b[0,:6] = self.y[0,:6] = 1
        self.y[0,6] = 1
        self.a[0,6] = 1
        self.assertEqual(self.plan(True)[6],2048)
        self.assertFalse(update_memory(st,['q'],observe(self.t,self.b,self.y,self.e,[1])))

    def test_no_synthetic_stop(self):
        self.e[0,2:] = 0
        self.assertFalse(observe(self.t,self.b,self.y,self.e,[0]).protect.any())
        self.assertEqual(self.plan(True)[2:], [2048]*6)

    def test_bad_labels_or_advantages(self):
        self.y[0,0] = 0
        with self.assertRaises(ValueError): self.plan()
        self.y[0,0] = 1
        self.a[0,0] = np.nan
        with self.assertRaises(ValueError): self.plan()

    def test_permutation_and_bounds(self):
        rng=np.random.default_rng(42)
        t=rng.integers(1,8193,(1000,8))
        y=rng.integers(0,2,t.shape)
        b=np.where(t<=2048,y,0)
        e=t<8192
        a=rng.normal(size=t.shape)
        h=rng.integers(0,2,len(t))
        p=rng.permutation(8)
        u=allocate(t,b,y,e,a,h)
        self.assertTrue(((u==t)|(u==np.minimum(t,2048))).all())
        np.testing.assert_array_equal(u[:,p],allocate(*(v[:,p] for v in (t,b,y,e,a)),h))

    def test_duplicate_prompt(self):
        t=np.repeat(self.t,2,axis=0)
        b=np.repeat(self.b,2,axis=0)
        y=np.repeat(self.y,2,axis=0)
        t[1]=1000
        b[1]=y[1]=1
        f=observe(t,b,y,np.ones_like(t),[0,0])
        self.assertEqual(update_memory(set(),['q','q'],f),set())
