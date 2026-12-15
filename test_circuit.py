"""CPU regression checks with synthetic weights or the locally trained model."""
import unittest

import numpy as np

from circuit import CORE, DIM, R, T, SIMD, frame, fused_frame, temporal, blocks
from evaluate import operating_points
from model import RESULTS, context, evidence, score


class CircuitTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2027)
        path = RESULTS/"model_7.npz"
        if path.exists():
            with np.load(path) as data:
                self.p = dict(data)
        else:
            # A deterministic reflection-invariant kernel for fresh checkouts.
            r = self.rng
            linear = np.zeros((12,12))
            linear[0,:7] = r.normal(size=7)
            linear = linear + linear.T
            self.p = dict(W=r.normal(size=(DIM,DIM))/np.sqrt(DIM),
                          b=r.normal(size=DIM)/10, a=0.1,
                          c=np.linspace(-0.1,0.1,DIM), d=r.normal(size=DIM)/10,
                          quadratic=np.diag(np.linspace(-1,1,12)), linear=linear)

    def test_roc(self):
        y = np.array([1,1,0,0])
        self.assertEqual(operating_points(y, y.astype(float))[0], 0)
        self.assertEqual(operating_points(y, np.zeros(4))[0], .5)
        self.assertEqual(operating_points(y, -y.astype(float))[0], 1)

    def test_blocks(self):
        for n in [1, 7, 32, CORE-1, CORE, CORE+1, CORE*2+13]:
            x = self.rng.normal(size=(n, DIM))
            p = self.p
            z = evidence(x,p)
            q = context(z,[0,n])
            truth = score(q,p["quadratic"])
            np.testing.assert_allclose(truth, score(context(z[::-1],[0,n]),p["quadratic"])[::-1],atol=1e-9)
            for j,(u,size) in enumerate(blocks(x)):
                op = SIMD()
                v = frame(op,u,p)
                vf = fused_frame(op,u,p)
                np.testing.assert_allclose(v,vf,atol=1e-10)
                for m in ["independent","shared","packed12","packed","complex","linear"]:
                    op.count.clear()
                    pred = temporal(op,vf,p,m).reshape(DIM,T)
                    want = score(q,p["linear"]) if m=="linear" else truth
                    np.testing.assert_allclose(pred[:,R:R+size], np.tile(
                        want[j*CORE:j*CORE+size],(DIM,1)), atol=1e-9)
                    self.assertLess(abs(pred[:,:R]).max(), 1e-9)
                    self.assertLess(abs(pred[:,-R:]).max(), 1e-9)
                    if m in ("independent","shared","linear"):
                        self.assertEqual(op.count["rot"], 30 if m=="independent" else 10)
                    if m=="complex":
                        self.assertEqual(op.count["ct_ct"],1)

    def test_isolation(self):
        z = self.rng.normal(size=50)
        q = context(z,[0,12,50])
        z[12:] += 100
        np.testing.assert_array_equal(q[:12], context(z,[0,12,50])[:12])


if __name__ == "__main__":
    unittest.main()
