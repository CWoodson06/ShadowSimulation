import numpy as np
import math
import copy as cp

class BitString:

    def __init__(self, N):
        self.N = N
        self.config = np.zeros(N, dtype=int)

    def __repr__(self):
        return "".join(str(i) for i in self.config)

    def __eq__(self, other):
        return all(self.config == other.config)

    def __len__(self):
        return len(self.config)

    def on(self):
        return np.sum(self.config)

    def off(self):
        return self.N - np.sum(self.config)

    def flip_site(self, i):
        self.config[i] = 1 - self.config[i]

    def integer(self):
        out = 0
        for i in range(self.N):
            out += self.config[i] * 2 ** (self.N - 1 - i)
        return out

    def set_config(self, s: list[int]):
        if len(s) != self.N:
            raise ValueError("Input list length does not match BitString length")
        if any(bit not in (0, 1) for bit in s):
            raise ValueError("Input list must contain only 0s and 1s")
        self.config = np.array(s, dtype=int)

    def set_integer_config(self, dec: int):
        if dec < 0 or dec >= 2**self.N:
            raise ValueError("Input integer out of range")
        b = bin(dec)[2:].zfill(self.N)
        self.config = np.array([int(bit) for bit in b], dtype=int)