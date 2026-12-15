"""Small, data-free checks of the packed temporal filter bank."""

import unittest

import numpy as np

from bank.circuit import compile_bank, run_bank, unpack
from circuit import CORE, DIM, R, SIMD, blocks, rings
from model import context, score


class FilterBankTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(54)
        self.signal = rng.normal(size=CORE + 13)
        w = rng.normal(size=(8, 12, 12))
        self.matrices = (w.transpose(0, 2, 1) @ w + np.eye(12)) / 12
        q = context(self.signal, [0, len(self.signal)])
        self.expected = np.stack([score(q, m) for m in self.matrices])
        self.blocks = list(blocks(np.repeat(self.signal[:, None], DIM, axis=1)))

    def test_layouts_across_block_boundary(self):
        for mode, count in (("pair", 4), ("direct", 4), ("product8", 8)):
            compiled = compile_bank(self.matrices[:count], mode)
            for reuse in (False, True):
                with self.subTest(mode=mode, reuse=reuse):
                    pos = 0
                    for x, n in self.blocks:
                        op = SIMD()
                        y = run_bank(op, rings(op, x, reuse), compiled, mode)
                        actual = unpack(y, mode)[:, :, R:R+n]
                        ref = self.expected[:count, pos:pos+n]
                        np.testing.assert_allclose(actual, np.broadcast_to(ref, actual.shape),
                                                   rtol=1e-10, atol=1e-10)
                        self.assertEqual(op.count["ct_ct"], 1)
                        self.assertEqual(op.count["ct_pt"], 11 if mode == "pair" else 22)
                        self.assertEqual(op.count["rot"], (10 if reuse else 30) +
                                         (3 if mode == "product8" else 4))
                        pos += n
                    self.assertEqual(pos, len(self.signal))

    def test_eight_encrypted_responses(self):
        from ckks import BITS, CKKS, Client

        mode = "product8"
        coeff = compile_bank(self.matrices, mode)
        x, n = self.blocks[0]
        sim = SIMD()
        run_bank(sim, rings(sim, x, True), coeff, mode)
        client = Client(sim.steps, BITS[:1]+BITS[2:])
        op = CKKS(*client.public)
        out = run_bank(op, rings(op, client.encrypt(x), True), coeff, mode)
        values = client.encoder.decode_complex(client.decryptor.decrypt(out))
        actual = unpack(values, mode)[0, :, R:R+n]
        np.testing.assert_allclose(actual, self.expected[:, :n], atol=1e-3, rtol=0)
        self.assertEqual(op.count["ct_ct"], 1)
        self.assertEqual(op.count["rot"], 13)


if __name__ == "__main__":
    unittest.main()
