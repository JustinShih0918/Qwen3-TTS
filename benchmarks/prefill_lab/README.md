# prefill_lab — lower TTFA by attacking the Talker prefill and the host-side prompt construction

Branch `exp/prefill-ttfa` (on top of `exp/arch-opportunities` @ `cc15340`). Report: [`PREFILL_TTFA_zh-TW.md`](PREFILL_TTFA_zh-TW.md).
Nothing in `qwen_tts/` is modified; everything wraps the installed path (base / fused / kopt) from the outside.

| file | what |
|---|---|
| `fast_prompt.py` | batch-1 prompt builder with every text-independent tensor cached (bit-identical to the reference); optional tokenizer LRU |
| `prefill_graph.py` | `PrefillEngine` / `PrefillGenerator`: Talker prefill + first token as a CUDA Graph (exact length or bucket), optional prefix-K/V reuse |
| `pcommon.py` | shared GPU-script helpers, variant names (`base`, `fp`, `fp+e`, `fp+g0`, `fp+g16`, `fp+g16+pre`, `+tok`) |
| `test_prefill_gpu.py` | GPU correctness (run first) |
| `bench_prefill_micro.py` | prefill alone per prompt length, eager vs graph, with the weight-read floor |
| `bench_prefill.py` | end-to-end TTFA on top of arch_lab's `StreamingRunner` (+ 12-sentence length sweep, cold / warm) |
| `run.sh`, `run_all.sh` | docker wrapper with the shared GPU lock; one command for the three GPU steps |
| `tests/` | CPU tests (19): `PYTHONPATH=<repo>:<repo>/benchmarks/arch_lab pytest benchmarks/prefill_lab/tests` (conftest sets the paths) |

Use (after any path install, before the first request):

```python
import fast_prompt as FP, prefill_graph as PG
FP.install(tts, tok_cache=0)                       # host prompt cache
PG.install(tts, mode="graph", bucket=16)           # prefill graph; bucket=0 exact, prefix=True for opt-in prefix K/V reuse: NOT bit-identical, see report §3.2
# arch_lab StreamingRunner(tts, ...).install() goes on top and picks the engine up automatically
```

Status: GPU-validated on the RTX 5070 Ti (results/). Recommended: `FP.install(tts)` + `PG.install(tts, mode="graph", bucket=16)`, prefix off, warm up each bucket at startup. Measured TTFA (kopt, first packet 1 frame): medium 10.99 -> 7.39 ms, long 11.58 -> 7.92 ms (report §4).
