"""Use full FP32 products for the numerical oracle tests.

Metal can lower FP32 matrix inputs to TF32 on M5. Different tilings then
exceed the 1e-5 tolerances even for algebraically identical expressions.
Set this before the first MLX import. Production and the benchmark scripts
do not load this file. An explicit environment setting always takes priority.
"""
import os

os.environ.setdefault("MLX_ENABLE_TF32", "0")
