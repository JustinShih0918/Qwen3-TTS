"""Small eager workload for compute-sanitizer: one path, B=1, no CUDA Graph, a graph-state rebuild in the middle
(so stale-pointer bugs become real use-after-free when the caching allocator is off). usage: python san_driver.py <mode>"""
import os, sys
import torch
from common import load, install_mode, gen_args, greedy, run

mode = sys.argv[1]
FR = int(os.environ.get("SAN_FRAMES", 6))   # racecheck/initcheck are ~100x slower: keep small to stay under the display watchdog (WDDM TDR)
tts = load(os.environ["MODEL_DIR"])
install_mode(tts, mode, backend="fast-eager-triton")
run(tts, gen_args(tts, FR, "short"), seed=1)
run(tts, greedy(gen_args(tts, FR, "short")), seed=1)       # cfg change -> state rebuild
print("san_driver done", mode)
