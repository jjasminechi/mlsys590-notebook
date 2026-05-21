"""
Memory efficient fused MLP in Pallas (TPU).

Operation: Y = SiLU(X @ W1) @ W2
Shapes: X: (M, K), W1: (K, H), W2: (H, N), Y: (M, N)
"""

import argparse
import csv
import os
import time
import traceback

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

import numpy as np


M, K, H, N = 4096, 1024, 16384, 1024
DTYPE = jnp.bfloat16
ACC_DTYPE = jnp.float32

PEAK_GBPS = 819.0 # TPU v5e HBM
PEAK_TFLOPS_BF16 = 197.0 # TPU v5e bf16 MXU peak

BM_VALUES = [8, 16, 32, 64, 128, 256, 512, 1024]
BH_VALUES = [128, 256, 512, 1024, 2048]


#############################################################
# reference JAX implements 
#############################################################
def jax_mlp(x, w1, w2):
    return jax.nn.silu(x @ w1) @ w2


#############################################################
# Naive Pallas kernel
#############################################################
def make_fused_pallas_naive(bm: int):
    """Naive fused MLP that loads W1 and W2 fully into VMEM. """

    def kernel(x_ref, w1_ref, w2_ref, y_ref):
        # TODO: implement naive fused mlp kernel 
        # This version defines a 1D grid over the input dimension M of input 
        # matrix X. W1 and W2 are fully loaded into the VMEM. 


    @jax.jit
    def fn(x, w1, w2):
        return pl.pallas_call(
            # TODO: call the fused pallas kernel by defining a 1D grid over M
        )(x, w1, w2, y)

    return fn


#############################################################
# Optimized fused MLP kernel
#############################################################
def make_fused_pallas(bm: int, bh: int):
    """Implement a memory optimized fused MLP kernel using Pallas"""
    def kernel(x_ref, w1_ref, w2_ref, y_ref, y_acc_scratch):
        # TODO: implement the fused mlp kernel

    @jax.jit
    def fn(x, w1, w2):
        return pl.pallas_call(
            # TODO: call the optmized fused mlp kernel
        )(x, w1, w2)

    return fn


#############################################################
# Benchmark utility
#############################################################
def benchmark(fn, args, n_warmup: int = 3, n_iters: int = 20) -> float:
    for _ in range(n_warmup):
        fn(*args).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        y = fn(*args).block_until_ready()
    t1 = time.perf_counter()
    return (t1 - t0) / n_iters



def main():

    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    x  = jax.random.normal(k1, (M, K), dtype=DTYPE)
    w1 = jax.random.normal(k2, (K, H), dtype=DTYPE) * 0.02
    w2 = jax.random.normal(k3, (H, N), dtype=DTYPE) * 0.02

    jax_mlp_jit = jax.jit(jax_mlp)
    y_ref = jax_mlp_jit(x, w1, w2).astype(jnp.float32)
    t_ref = benchmark(jax_mlp_jit, (x, w1, w2))

    #TODO: complete the benchmark for the naive and optimized fused mlp kernels

if __name__ == "__main__":
    main()
