"""Shared pieces of the reproducible benchmark harness (benchmarks/repro).

Everything that decides *what* is measured lives here, so timing (block.py), teacher-forced TV (tv_eval.py)
and quality generation (quality_gen.py) build a configuration in exactly the same way:

  1. load the model, configure(mode)                         (team fast path from the repo under test)
  2. real.install(cfg, qstore=<cached codes>)                  (quant_lab packed GEMV shim; codes cached on disk
                                                                so every round / step uses identical weights)
  3. post_install hooks "module:function"(tts)                 (fused_cp:install_fused, kopt_cp:install, ...)

Torch-dependent imports are done lazily so the pure-Python parts (suite parsing, hashing) are testable on CPU.
"""
import dataclasses
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TEXTS = {
    # medium = the text every earlier ms/frame number used (bench_e2e.py / quant_lab TEXTS["medium"])
    "short": ("She said she would be here by noon.", "English", "Ryan"),
    "medium": ("其实我真的有发现，我是一个特别善于观察别人情绪的人。每次和朋友聊天的时候，我总能注意到他们细微的表情变化。",
               "Chinese", "Vivian"),
    "long": ("Parallel programming is the art of splitting a problem into pieces that can run at the same time. "
             "On a modern GPU, thousands of threads execute together, but only if the work is large enough "
             "to keep them busy. When each step is tiny, the cost of launching kernels and running Python "
             "dominates, and the expensive hardware sits idle waiting for instructions.", "English", "Ryan"),
}


# ------------------------------------------------------------------------------------------------
# suite / config handling (pure Python)
# ------------------------------------------------------------------------------------------------
def load_suite(path):
    with open(path, encoding="utf-8") as f:
        suite = json.load(f)
    names = [c["name"] for c in suite["configs"]]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate config names in {path}")
    if suite["baseline"] not in names:
        raise ValueError(f"baseline {suite['baseline']!r} is not a config")
    for c in suite["configs"]:
        c.setdefault("enabled", True)
        c.setdefault("mode", "fast")
        c.setdefault("repo", "base")
        c.setdefault("env", {})
        c.setdefault("post_install", [])
        c.setdefault("extra_pythonpath", [])
    return suite


def enabled_configs(suite, only=None):
    cfgs = [c for c in suite["configs"] if c["enabled"]]
    if only:
        want = set(only)
        missing = want - {c["name"] for c in suite["configs"]}
        if missing:
            raise ValueError(f"unknown configs: {sorted(missing)}")
        cfgs = [c for c in suite["configs"] if c["name"] in want]
    if suite["baseline"] not in {c["name"] for c in cfgs}:
        cfgs = [c for c in suite["configs"] if c["name"] == suite["baseline"]] + cfgs
    return cfgs


def lab_spec(config):
    """quant_lab spec dict (cfg / cp_prefill_gemv / qfiles / skip) for a harness config."""
    import configs as C  # quant_lab/configs.py
    if "lab" in config:
        spec = dict(C.CONFIGS[config["lab"]])
    else:
        spec = dict(cfg={})
    for k in ("cfg", "cp_prefill_gemv", "qfiles", "skip"):
        if k in config:
            spec[k] = config[k]
    spec["cfg"] = {k: tuple(v) for k, v in spec.get("cfg", {}).items()}
    # quant_lab qfiles are relative to quant_lab/ (its scripts run with cwd there); make them cwd-independent
    # QAD stores are not in git; QAD_QSTORE_DIR (mounted by run_all.sh) takes precedence over quant_lab/results
    base = Path(C.__file__).resolve().parent
    qdir = os.environ.get("QAD_QSTORE_DIR")

    def resolve(f):
        if qdir and (Path(qdir) / Path(f).name).exists():
            return str(Path(qdir) / Path(f).name)
        return f if os.path.isabs(f) else str(base / f)
    spec["qfiles"] = [resolve(f) for f in spec.get("qfiles", [])]
    return spec


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tree_fingerprint(root, patterns=("*.py", "*.cu", "*.cuh")):
    """sha256 over the sorted (relative path, content) of source files: identifies the code under test even when the
    mounted copy has no .git (e.g. a `git archive` baseline)."""
    root = Path(root)
    if not root.exists():
        return None
    h = hashlib.sha256()
    files = sorted({p for pat in patterns for p in root.rglob(pat) if "__pycache__" not in p.parts})
    for p in files:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def git_rev(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        pass
    return None


def config_hash(config):
    keep = {k: config[k] for k in sorted(config) if k not in ("enabled", "note")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:12]


# ------------------------------------------------------------------------------------------------
# environment capture
# ------------------------------------------------------------------------------------------------
def nvidia_smi_query(fields):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        vals = [v.strip() for v in out.stdout.strip().splitlines()[0].split(",")]
        return dict(zip(fields, vals))
    except Exception:
        return None


def other_gpu_processes():
    """Compute processes on the GPU other than this one (shared GPU => timings are not trustworthy)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        rows = [r.strip() for r in out.stdout.strip().splitlines() if r.strip()]
        return [r for r in rows if not r.startswith(f"{os.getpid()},")]
    except Exception:
        return None


def environment(repo_dir=None):
    env = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(), python=sys.version.split()[0],
               harness_rev=git_rev(HERE) or os.environ.get("HARNESS_REV"),
               harness_fp=tree_fingerprint(HERE.parent, ("repro/*.py", "quant_lab/*.py", "quant_lab/*.cu*",
                                                         "cp_reuse_lab/*.py", "cp_reuse_lab/*.cu")),
               repo_dir=str(repo_dir) if repo_dir else None,
               repo_rev=(git_rev(repo_dir) if repo_dir else None) or os.environ.get("REPO_REV"),
               repo_fp=tree_fingerprint(Path(repo_dir) / "qwen_tts") if repo_dir else None,
               relevant_env={k: v for k, v in os.environ.items()
                             if k.startswith(("FUSED_", "KOPT_", "SPEED_", "CUDA_", "TORCH_", "QWEN_TTS_", "PYTORCH_"))})
    try:
        import torch
        env.update(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env.update(gpu=p.name, cc=f"{p.major}.{p.minor}", sm_count=p.multi_processor_count,
                       gpu_mem_GiB=round(p.total_memory / 2**30, 2))
    except Exception as e:  # pragma: no cover
        env["torch_error"] = repr(e)
    for mod in ("triton", "flash_attn", "transformers"):
        try:
            env[mod] = importlib.import_module(mod).__version__
        except Exception:
            env[mod] = None
    env["nvidia_smi"] = nvidia_smi_query(["driver_version", "name", "clocks.max.sm", "clocks.max.mem",
                                          "clocks.applications.graphics", "power.limit", "persistence_mode",
                                          "pstate", "temperature.gpu", "utilization.gpu"])
    env["other_gpu_processes"] = other_gpu_processes()
    return env


# ------------------------------------------------------------------------------------------------
# model + configuration (torch)
# ------------------------------------------------------------------------------------------------
def load_model():
    from labbase import load
    return load(os.environ["MODEL_DIR"])


def configure(tts, mode):
    """Same modes as benchmarks/common.py (the team's definitions)."""
    m = tts.model
    flags = {"fast": (True, True), "fast-graph": (True, False), "fast-eager-triton": (False, True),
             "fast-eager": (False, False)}
    if mode == "hf":
        m.disable_fast_generate()
    elif mode in flags:
        g, t = flags[mode]
        m.enable_fast_generate(use_cuda_graph=g, use_triton=t)
    else:
        raise ValueError(mode)
    return tts


def call_hook(spec, tts):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)(tts)


def qstore_cache_path(cache_dir, config):
    return Path(cache_dir) / f"qstore_{config['name'].replace('+', '_').replace('/', '_')}_{config_hash(config)}.pt"


def build_qstore(lab, spec):
    """Integer codes + scales for every weight the spec quantizes (same enumeration as quant_lab real.install)."""
    import gptq_core as qc
    import configs as C
    pre = C.load_qstore(spec) or {}
    store = {}
    comp_of = {}
    for k in lab.targets:
        for comp in ("t_attn", "t_mlp", "t_head", "c_attn", "c_mlp", "c_head"):
            if k in lab.select(comp):
                comp_of[k] = comp
    for key, w in lab.targets.items():
        bits, group, method = spec["cfg"].get(comp_of[key], (16, 0, "rtn"))
        if bits >= 16 or key in spec.get("skip", ()):
            continue
        sk = (key, bits, group if bits == 4 else -1, method)
        if sk in pre:
            store[sk] = pre[sk]
            continue
        codes, s = qc.quantize(lab.orig[key].float(), bits, group if bits == 4 else -1, method, lab.grams.get(key))[:2]
        store[sk] = (codes.cpu(), s.cpu())
    return store


def install_config(tts, config, qstore, mode=None):
    """configure + packed GEMV shim + hooks. Returns a dict describing what was installed."""
    import real
    real.uninstall()
    configure(tts, mode or config["mode"])
    spec = lab_spec(config)
    n_ops = 0
    if mode != "hf" and config["mode"] != "hf":
        g = tts.model.fast_generator
        g._graph_state = None
        n_ops = real.install(tts, spec["cfg"], {}, skip=spec.get("skip", ()),
                             cp_prefill_gemv=spec.get("cp_prefill_gemv", False), qstore=qstore or {})
        # every quantized weight must come from the cached store (identical codes in every round / step)
        if n_ops != len(qstore or {}):
            raise RuntimeError(f"{config['name']}: installed {n_ops} GEMV ops but the qstore has {len(qstore or {})} "
                               "entries (stale cache? run `run_suite.py prepare --force`)")
    for h in config["post_install"]:
        call_hook(h, tts)
    return dict(gemv_ops=n_ops, hooks=list(config["post_install"]))


# ------------------------------------------------------------------------------------------------
# fixed-length generation (the min_new_tokens kwarg is silently ignored by the team's generate())
# ------------------------------------------------------------------------------------------------
class FrameControl:
    """Qwen3TTSForConditionalGeneration.generate() hard-codes talker min_new_tokens=2, so passing
    min_new_tokens=... (as real_bench.py / e2e_lab.py / prof_lab.py / fused_bench.py do) has no effect and runs end at
    a sampled EOS (results/real_bench_qad.json: frames_seen 136–150 for a nominal 150). While `force` is set, this
    wrapper blocks EOS inside FastTalkerGenerator.generate, so the run lasts exactly max_new_tokens - 1 frames (the
    caller passes max_new_tokens = frames + 1), and records how many frames the decode loop actually ran."""

    # One constant for every forced length: min_new_tokens is part of SamplingCfg.key(), and a key change makes
    # _get_state() rebuild the static buffers and re-capture the CUDA graph. With a constant, F_short and F_long
    # share one capture; the loop then stops at max_new_tokens - 1 frames.
    BLOCK_EOS = 1 << 30

    def __init__(self):
        from qwen_tts.core.models import fast_generate as FG
        self.FG = FG
        self.orig = FG.FastTalkerGenerator.generate
        self.force = None
        self.last_frames = None
        ctl = self

        def generate(gen_self, *a, **kw):
            if ctl.force is not None:
                kw["cfg"] = dataclasses.replace(kw["cfg"], min_new_tokens=ctl.BLOCK_EOS)
            codes, hid = ctl.orig(gen_self, *a, **kw)
            ctl.last_frames = int(codes.shape[1])
            return codes, hid

        FG.FastTalkerGenerator.generate = generate

    def restore(self):
        self.FG.FastTalkerGenerator.generate = self.orig


def prompt_ids(tts, text):
    return tts._tokenize_texts([tts._build_assistant_text(text)])


def generate(tts, ids, lang, spk, max_new_tokens, seed, **extra):
    import torch
    kw = tts._merge_generate_kwargs(max_new_tokens=max_new_tokens)
    kw.update(extra)
    torch.manual_seed(seed)
    return tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk],
                              non_streaming_mode=True, **kw)
