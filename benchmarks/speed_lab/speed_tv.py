"""Teacher-forced TV per CP codebook (and Talker) for the speed knobs, vs BF16, with cluster-bootstrap CIs.

Same definitions as benchmarks/repro/tv_eval.py (real kernels, eager + debug_force, temperature 0.9 / top-k 50,
test12 = prompts never used for any decision; dev6 = qlab.EVAL, optimistic), plus:
  * several configs in one process, sharing the BF16 reference trajectories and logits;
  * CP TV split per codebook (1..15) and into "generated" (codebooks 1..K) / "tail" (K+1..15) groups;
  * talker TV: the Talker is teacher-forced on the reference codes, so its TV isolates the feedback change
    (prior / zero tails replace the tail embeddings with a constant).

usage (inside the bench container, see run_speed.sh):
  python benchmarks/speed_lab/speed_tv.py --suite benchmarks/speed_lab/suite_speed.json \
      --cache benchmarks/repro/cache --out <dir>/tv_speed.json --configs a,b,c [--sets test12] [--traj sampled]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "repro"))
sys.path.insert(0, str(HERE))
import harness_common as H  # noqa: E402
import tv_eval as TV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="test12")
    ap.add_argument("--traj", default="sampled,greedy")
    args = ap.parse_args()

    import os
    import torch
    import qlab
    import real
    import speed_knobs as SK
    from labbase import gen_codes, run_fast_forced
    from teacher_metrics import _measure

    suite = H.load_suite(args.suite)
    index = json.load(open(Path(args.cache) / "index.json"))
    sets = {"dev6": qlab.EVAL, "test12": TV.TEST12}
    tts = H.load_model()
    eos = tts.model.config.talker_config.codec_eos_token_id

    @torch.inference_mode()
    def trajectory(text, lang, spk, kind, seed):
        if kind == "greedy":
            codes, _ = gen_codes(tts, [text], [lang], [spk], max_new_tokens=TV.MAXTOK)
        else:
            codes, _ = H.generate(tts, H.prompt_ids(tts, text), lang, spk, TV.MAXTOK, seed)
        c = codes[0]
        Fn = len(c)
        tok = torch.full((1, Fn + 1), eos, dtype=torch.long, device="cuda")
        cp = torch.zeros((1, Fn, 15), dtype=torch.long, device="cuda")
        tok[0, :Fn] = c[:, 0]
        cp[0] = c[:, 1:]
        return dict(tok=tok, cp=cp), Fn

    real.uninstall()
    H.configure(tts, "fast-eager-triton")
    cases = []
    for sname in args.sets.split(","):
        for i, (text, lang, spk) in enumerate(sets[sname]):
            for kind in args.traj.split(","):
                force, Fn = trajectory(text, lang, spk, kind, 4000 + i)
                ref = run_fast_forced(tts, ([text], [lang], [spk]), force)
                ref = {k: [x.cpu() for x in v] for k, v in ref.items()}
                cases.append(dict(set=sname, kind=kind, inputs=([text], [lang], [spk]), force=force, Fn=Fn, ref=ref))

    allres = {}
    for name in args.configs.split(","):
        config = next(c for c in suite["configs"] if c["name"] == name)
        saved = {k: os.environ.get(k) for k in config["env"]}
        for k in list(os.environ):
            if k.startswith(("KOPT_", "SPEED_", "FUSED_")):
                del os.environ[k]
        os.environ.update({k: str(v) for k, v in config["env"].items()})
        qpath = index.get(name, {}).get("qstore")
        H.install_config(tts, config, torch.load(qpath) if qpath else {}, mode="fast-eager-triton")
        K = SK.settings()["K"]
        per = {}
        for c in cases:
            out = run_fast_forced(tts, c["inputs"], c["force"])
            Fn = c["Fn"]
            rec = per.setdefault(f"{c['set']}/{c['kind']}", dict(t=[], cb=[[] for _ in range(15)], gen=[], tail=[],
                                                                  agree=[], frames=0))
            a = torch.stack(c["ref"]["talker"][:Fn + 1]).double()
            b = torch.stack(out["talker"][:Fn + 1]).cpu().double()
            mt = _measure(a.view(-1, a.shape[-1]), b.view(-1, b.shape[-1]), TV.TOPK, TV.TEMP)
            a = torch.stack(c["ref"]["cp"][:15 * Fn]).double()
            b = torch.stack(out["cp"][:15 * Fn]).cpu().double()
            mc = _measure(a.view(-1, a.shape[-1]), b.view(-1, b.shape[-1]), TV.TOPK, TV.TEMP)
            tv = mc["tv"].view(Fn, 15)
            rec["t"].append((float(mt["tv"].sum()), int(mt["tv"].numel())))
            for q in range(15):
                rec["cb"][q].append((float(tv[:, q].sum()), Fn))
            rec["gen"].append((float(tv[:, :K].sum()), Fn * K))
            if K < 15:
                rec["tail"].append((float(tv[:, K:].sum()), Fn * (15 - K)))
            ag = mc["agree"].view(Fn, 15)[:, :K]
            rec["agree"].append((float(ag.sum()), int(ag.numel())))
            rec["frames"] += Fn
        res = {}
        for key, rec in per.items():
            t = TV.cluster_bootstrap(rec["t"])
            allcp = [(sum(rec["cb"][q][i][0] for q in range(15)), 15 * rec["cb"][0][i][1]) for i in range(len(rec["t"]))]
            c_all = TV.cluster_bootstrap(allcp)
            g = TV.cluster_bootstrap(rec["gen"])
            tl = TV.cluster_bootstrap(rec["tail"]) if rec["tail"] else None
            res[key] = dict(talker_tv=dict(mean=t[0], ci=[t[1], t[2]]), cp_tv=dict(mean=c_all[0], ci=[c_all[1], c_all[2]]),
                            cp_tv_generated=dict(mean=g[0], ci=[g[1], g[2]], codebooks=K),
                            cp_tv_tail=None if tl is None else dict(mean=tl[0], ci=[tl[1], tl[2]], codebooks=15 - K),
                            cp_tv_per_codebook=[sum(s for s, _ in rec["cb"][q]) / sum(n for _, n in rec["cb"][q])
                                                for q in range(15)],
                            cp_argmax_generated=sum(s for s, _ in rec["agree"]) / sum(n for _, n in rec["agree"]),
                            frames=rec["frames"], prompts=len(rec["t"]))
            print(f"{name:34s} {key:15s} talker {t[0]:.4f} [{t[1]:.4f},{t[2]:.4f}]  CP all {c_all[0]:.4f} "
                  f"gen {g[0]:.4f}" + (f" tail {tl[0]:.4f}" if tl else ""), flush=True)
        allres[name] = dict(env=config["env"], settings=SK.settings(), results=res)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(env=H.environment(), top_k=TV.TOPK, temperature=TV.TEMP, sets=args.sets, traj=args.traj,
                   configs=allres), open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
