import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (ROOT, os.path.join(ROOT, "benchmarks", "prefill_lab"), os.path.join(ROOT, "benchmarks", "arch_lab"),
          os.path.join(ROOT, "benchmarks", "quant_lab"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
