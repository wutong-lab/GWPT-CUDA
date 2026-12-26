"""PCG64 random batches generated on the CPU and copied to CUDA.

The waveform backend is selected separately.
Random generation and its transfers are included in measured sweep times.
"""
import numpy as np

class RandomStream:
    backend='NumPy PCG64 batches on CPU, CUDA transformations and MH'
    def __init__(self,seed):
        import cupy as cp
        self.cp=cp;self.seed(seed)
    def seed(self,value):self.rng=np.random.default_rng(int(value))
    def random_sample(self,size):return self.cp.asarray(self.rng.random(size))
    def standard_normal(self,size):return self.cp.asarray(self.rng.standard_normal(size))
    def chisquare(self,df,size):return self.cp.asarray(self.rng.chisquare(df,size=size))
    def randint(self,low,high,size,dtype):return self.cp.asarray(self.rng.integers(low,high,size=size,dtype=np.int64),dtype=dtype)
