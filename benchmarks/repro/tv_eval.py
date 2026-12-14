"""Teacher-forced TV of one config vs BF16 with confidence intervals, through the *real* kernels.

Differences from quant_lab/qlab.py (the source of every published TV number):
  * real packed GEMV / fused / kopt kernels (eager mode + debug_force), not fake-quant BF16 weights;
  * two prompt sets: `dev6` = qlab.EVAL (used to pick QAD hyper-parameters, so numbers on it are optimistic) and
    `test12` = 12 new prompts never used for any decision, covering all four speakers (dev6 has only Ryan / Vivian);
  * two trajectory types: `greedy` (as before) and `sampled` (what users actually hear; greedy paths are atypical);
  * per-row TV kept, 95 % CI by cluster bootstrap over prompts (rows of one prompt are strongly correlated).
TV uses the default sampler (temperature 0.9, top-k 50), same definition as quant_lab/teacher_metrics.py.
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_common as H  # noqa: E402

TEST12 = [  # held out from qlab.CALIB / qlab.EVAL / qad_data templates / eval_quality test sentences
    ("The bakery on the corner sells out of croissants before eight every Saturday.", "English", "Ryan"),
    ("Turn left at the second traffic light, then park behind the old post office.", "English", "Aiden"),
    ("Our quarterly report shows a twelve percent increase in online orders.", "English", "Ryan"),
    ("If the printer jams again, please unplug it and wait thirty seconds.", "English", "Aiden"),
    ("The violinist paused, adjusted her bow, and started the final movement.", "English", "Ryan"),
    ("Remember that the library closes early on public holidays.", "English", "Aiden"),
    ("这条老街上的茶馆已经开了五十多年，每天早上都坐满了客人。", "Chinese", "Vivian"),
    ("下午三点的会议改到五楼的小会议室，请大家准时出席。", "Chinese", "Serena"),
    ("他把旧照片一张一张地放进相册，还在背面写上了日期。", "Chinese", "Vivian"),
    ("这款手机的电池可以连续使用两天，充电只需要四十分钟。", "Chinese", "Serena"),
    ("周末的山路有点湿滑，徒步的时候一定要穿防滑的鞋子。", "Chinese", "Vivian"),
    ("老师提醒我们，期末报告必须在十二月二十日之前提交。", "Chinese", "Serena"),
]
MAXTOK = 110
TOPK, TEMP = 50, 0.9


def cluster_bootstrap(per_prompt, n=2000, seed=0):
    """per_prompt: list of (sum, count). Returns (pooled mean, lo, hi)."""
    rng = random.Random(seed)
    tot = sum(s for s, _ in per_prompt) / sum(c for _, c in per_prompt)
    k = len(per_prompt)
    means = []
    for _ in range(n):
        pick = [per_prompt[rng.randrange(k)] for _ in range(k)]
        means.append(sum(s for s, _ in pick) / sum(c for _, c in pick))
    means.sort()
    return tot, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="dev6,test12")
    ap.add_argument("--traj", default="greedy,sampled")
    args = ap.parse_args()

    import torch
    import qlab
    import real
    from labbase import gen_codes, run_fast_forced
    from teacher_metrics import _measure

    suite = H.load_suite(args.suite)
    config = next(c for c in suite["configs"] if c["name"] == args.config)
    index = json.load(open(Path(args.cache) / "index.json"))
    qpath = index.get(config["name"], {}).get("qstore")
    qstore = torch.load(qpath) if qpath else {}
    sets = {"dev6": qlab.EVAL, "test12": TEST12}
    tts = H.load_model()
    eos = tts.model.config.talker_config.codec_eos_token_id

    def bf16():
        real.uninstall()
        H.configure(tts, "fast-eager-triton")

    @torch.inference_mode()
    def trajectory(text, lang, spk, kind, seed):
        if kind == "greedy":
            codes, _ = gen_codes(tts, [text], [lang], [spk], max_new_tokens=MAXTOK)
        else:
            codes, _ = H.generate(tts, H.prompt_ids(tts, text), lang, spk, MAXTOK, seed)
        c = codes[0]
        Fn = len(c)
        tok = torch.full((1, Fn + 1), eos, dtype=torch.long, device="cuda")
        cp = torch.zeros((1, Fn, 15), dtype=torch.long, device="cuda")
        tok[0, :Fn] = c[:, 0]
        cp[0] = c[:, 1:]
        return dict(tok=tok, cp=cp), Fn

    # reference trajectories + BF16 logits (deterministic: greedy, or seeded sampler)
    bf16()
    cases = []
    for sname in args.sets.split(","):
        for i, (text, lang, spk) in enumerate(sets[sname]):
            for kind in args.traj.split(","):
                seed = 4000 + i
                force, Fn = trajectory(text, lang, spk, kind, seed)
                ref = run_fast_forced(tts, ([text], [lang], [spk]), force)
                ref = {k: [x.cpu() for x in v] for k, v in ref.items()}
                cases.append(dict(set=sname, kind=kind, inputs=([text], [lang], [spk]), force=force, Fn=Fn, ref=ref))

    H.install_config(tts, config, qstore, mode="fast-eager-triton")
    per = {}
    for c in cases:
        out = run_fast_forced(tts, c["inputs"], c["force"])
        Fn = c["Fn"]
        rec = per.setdefault(f"{c['set']}/{c['kind']}", dict(t=[], c=[], agree=[], frames=0))
        a = torch.stack(c["ref"]["talker"][:Fn + 1]).double()
        b = torch.stack(out["talker"][:Fn + 1]).cpu().double()
        mt = _measure(a.view(-1, a.shape[-1]), b.view(-1, b.shape[-1]), TOPK, TEMP)
        a = torch.stack(c["ref"]["cp"][:15 * Fn]).double()
        b = torch.stack(out["cp"][:15 * Fn]).cpu().double()
        mc = _measure(a.view(-1, a.shape[-1]), b.view(-1, b.shape[-1]), TOPK, TEMP)
        rec["t"].append((float(mt["tv"].sum()), int(mt["tv"].numel())))
        rec["c"].append((float(mc["tv"].sum()), int(mc["tv"].numel())))
        rec["agree"].append((float(mc["agree"].sum()), int(mc["agree"].numel())))
        rec["frames"] += Fn
    results = {}
    for key, rec in per.items():
        t = cluster_bootstrap(rec["t"])
        c = cluster_bootstrap(rec["c"])
        results[key] = dict(talker_tv=dict(mean=t[0], ci=[t[1], t[2]]), cp_tv=dict(mean=c[0], ci=[c[1], c[2]]),
                            cp_argmax=sum(s for s, _ in rec["agree"]) / sum(n for _, n in rec["agree"]),
                            frames=rec["frames"], prompts=len(rec["t"]),
                            per_prompt_cp_tv=[s / n for s, n in rec["c"]])
        print(f"{config['name']:28s} {key:16s} talker TV {t[0]:.4f} [{t[1]:.4f},{t[2]:.4f}]  "
              f"CP TV {c[0]:.4f} [{c[1]:.4f},{c[2]:.4f}]", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(config=config["name"], qstore=qpath, env=H.environment(), top_k=TOPK, temperature=TEMP,
                   test12_sha=hashlib.sha256(json.dumps(TEST12, ensure_ascii=False).encode()).hexdigest()[:16],
                   results=results), open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
