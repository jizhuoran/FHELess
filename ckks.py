"""Microsoft SEAL CPU backend for circuit.py. Client and server run in one process."""
import seal
import numpy as np

from circuit import N, SIMD

BITS = [55] + [38]*5 + [55]
SCALE = 2.**38


class Client:
    def __init__(self, steps, bits=BITS):
        parms = seal.EncryptionParameters(seal.scheme_type.ckks)
        parms.set_poly_modulus_degree(N)
        parms.set_coeff_modulus(seal.CoeffModulus.Create(N, bits))
        ctx = seal.SEALContext(parms, True, seal.sec_level_type.tc128)
        if not ctx.parameters_set():
            raise ValueError(ctx.parameter_error_message())
        self.ctx = ctx
        keygen = seal.KeyGenerator(ctx)
        galois = seal.GaloisKeys()
        keygen.create_galois_keys(sorted(steps), galois)
        self.public = (ctx, galois, keygen.create_relin_keys())
        self.encoder = seal.CKKSEncoder(ctx)
        self.encryptor = seal.Encryptor(ctx, keygen.create_public_key())
        self.decryptor = seal.Decryptor(ctx, keygen.secret_key())

    def encrypt(self, x):
        return self.encryptor.encrypt(self.encoder.encode(np.ascontiguousarray(x, dtype=float), SCALE))

    def decrypt(self, x):
        return self.encoder.decode(self.decryptor.decrypt(x))


class CKKS(SIMD):
    """Create a fresh instance for each model. Plaintexts cached by circuit location."""
    def __init__(self, ctx, rotations, relin):
        super().__init__()
        self.ctx, self.rotations, self.relin = ctx, rotations, relin
        self.encoder = seal.CKKSEncoder(ctx)
        self.ev = seal.Evaluator(ctx)
        self.square = self.ev.square
        self.add = self.ev.add
        self.sub = self.ev.sub
        self.rescale = self.ev.rescale_to_next
        self.cache = {}

    def conjugate(self, x):
        return self.ev.complex_conjugate(x, self.rotations)

    def rotate(self, x, k):
        return self.ev.rotate_vector(x, k, self.rotations)

    def plain(self, x, w, label, mask, multiply):
        # Encode multipliers at the exact next dropped prime so a rescale
        # restores the ciphertext's original scale without rounding metadata.
        key = (label, x.coeff_modulus_size(), x.scale(), mask, multiply)
        if key not in self.cache:
            level = self.ctx.get_context_data(x.parms_id())
            scale = float(level.parms().coeff_modulus()[-1].value()) if multiply else x.scale()
            encode = self.encoder.encode_complex if np.iscomplexobj(w) else self.encoder.encode
            pt = encode(self.expand(w, mask), scale)
            self.ev.mod_switch_to_inplace(pt, x.parms_id())
            self.cache[key] = pt
        return self.cache[key]

    def product_pt(self, x, w, key, mask):
        return self.ev.multiply_plain(x, self.plain(x, w, key, mask, True))

    def plus_pt(self, x, w, key, mask=False):
        return self.ev.add_plain(x, self.plain(x, w, key, mask, False))

    def product(self, a, b):
        if a.coeff_modulus_size() < b.coeff_modulus_size():
            b = self.ev.mod_switch_to(b, a.parms_id())
        if a.coeff_modulus_size() > b.coeff_modulus_size():
            a = self.ev.mod_switch_to(a, b.parms_id())
        return self.ev.multiply(a,b)

    def finish(self, ct):
        self.ev.relinearize_inplace(ct, self.relin)
        return self.rescale(ct)
