import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# TODO: implement the silu kernel
def silu_kernel(x_ref, o_ref):
    pass

def silu_pallas(x, block_m=64):
    m, n = x.shape
    assert m % block_m == 0, "rows must divide block_m"

    # TODO call the pallas kernel
    