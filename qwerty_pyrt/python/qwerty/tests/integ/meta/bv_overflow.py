
"""
A version of Bernstein–Vazirani that uses type inference and macros.
This test was known to fail in past versions of the compiler
that used stack-unsafe recursive function calls.
"""

from qwerty import *


def test(shots, length):
    secret_str = bit[length](0b0)

    @classical[[N]]
    def oracle(x: bit[N]) -> bit:
        return (secret_str & x).xor_reduce()

    @qpu[[N]]
    def kernel():
        return ('p'**N | oracle.sign
                       | pm**N >> std**N
                       | measure**N)

    return kernel(shots=shots)
