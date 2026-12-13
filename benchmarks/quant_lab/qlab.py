"""Teacher-forced quantization sweep harness (fake-quant weights, BF16 activations) on the real model."""
import json, os, subprocess, sys, time
import torch
import torch.nn.functional as F

from labbase import configure, load, gen_codes, run_fast_forced
from teacher_metrics import compare
import gptq_core as qc

CALIB = [  # same domain as the team's calibration set but a different list is fine: Gram only
    ("At sunrise, the station announcer read the schedule twice before the first train arrived.", "English", "Ryan"),
    ("Please leave the blue envelope on the kitchen table, and call me after your afternoon meeting.", "English", "Ryan"),
    ("The forecast mentioned scattered showers, so we took the longer path through the covered market.", "English", "Ryan"),
    ("Room 204 is on the second floor. The presentation starts at nine thirty.", "English", "Ryan"),
    ("清晨的公園有些涼，我沿著湖邊走了一圈，再到街角買早餐。", "Chinese", "Vivian"),
    ("如果下週三下雨，我們就改到圖書館二樓集合，記得帶上你借的那本書。", "Chinese", "Vivian"),
    ("她翻開筆記本，把三個日期、兩個地址和一串電話號碼重新寫了一遍。", "Chinese", "Vivian"),
    ("晚餐過後，街上的燈一盞一盞亮起，遠處還能聽見公車靠站的聲音。", "Chinese", "Vivian"),
]
EVAL = [  # held out from CALIB
    ("The museum opens at ten on weekdays, but the east gallery stays closed until noon.", "English", "Ryan"),
    ("On March 14th, flight 782 will depart from gate twelve and arrive at 6:45 in the evening.", "English", "Ryan"),
    ("He whispered the answer, hoping nobody else in the crowded classroom would hear him.", "English", "Ryan"),
    ("今天早上七點半，我在捷運站遇到多年不見的老同學，我們聊了十幾分鐘。", "Chinese", "Vivian"),
    ("這家餐廳的招牌是紅燒牛肉麵，一碗只要一百二十元，湯頭濃郁而且不油膩。", "Chinese", "Vivian"),
    ("請在三月十五日前，把申請表和兩張照片交到二樓的辦公室。", "Chinese", "Vivian"),
]
MAXTOK = 110


def meta():
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


class Lab:
    def __init__(self):
        self.tts = load(os.environ["MODEL_DIR"])
        configure(self.tts, "fast-eager-triton")
        self.g = self.tts.model.fast_generator
        self.eos = self.tts.model.config.talker_config.codec_eos_token_id
        self.targets = self._targets()
        self.orig = {k: w.clone() for k, w in self.targets.items()}
        self.grams = {}
        self.cases = None

    # -- weight registry ------------------------------------------------------------------------
    def _targets(self):
        g, t = self.g, {}
        for stack, tag in ((g.talker_stack, "t"), (g.cp_stack, "c")):
            for i, L in enumerate(stack.layers):
                for nm in ("qkv", "o", "gu", "down"):
                    t[f"{tag}{i}.{nm}"] = getattr(L, "w_" + nm)
        t["t.head"] = g.codec_head
        for j, h in enumerate(g.cp_heads):
            t[f"c.head{j}"] = h
        return t

    def restore(self):
        for k, w in self.targets.items():
            w.copy_(self.orig[k])

    # -- calibration Gram matrices (mean x x^T of every linear input, all tokens) ------------------
    @torch.inference_mode()
    def collect_grams(self, prompts=CALIB, frames=90):
        names = {id(w): k for k, w in self.targets.items()}
        grams, counts = {}, {}
        real = F.linear

        def spy(x, w, b=None):
            k = names.get(id(w))
            if k is not None:
                xf = x.reshape(-1, x.shape[-1]).float()
                if k not in grams:
                    grams[k] = torch.zeros(xf.shape[1], xf.shape[1], device=xf.device)
                    counts[k] = 0
                grams[k].addmm_(xf.T, xf)
                counts[k] += xf.shape[0]
            return real(x, w, b)

        F.linear = spy
        try:
            for text, lang, spk in prompts:
                gen_codes(self.tts, [text], [lang], [spk], max_new_tokens=frames)
        finally:
            F.linear = real
        self.grams = {k: grams[k] / counts[k] for k in grams}
        self.gram_counts = counts
        return counts

    # -- eval set -------------------------------------------------------------------------------
    @torch.inference_mode()
    def build_eval(self, prompts=EVAL):
        self.cases = []
        for text, lang, spk in prompts:
            inputs = ([text], [lang], [spk])
            codes, _ = gen_codes(self.tts, *inputs, max_new_tokens=MAXTOK)
            c = codes[0]
            Fn = len(c)
            tok = torch.full((1, Fn + 1), self.eos, dtype=torch.long, device="cuda")
            cp = torch.zeros((1, Fn, 15), dtype=torch.long, device="cuda")
            tok[0, :Fn] = c[:, 0]
            cp[0] = c[:, 1:]
            force = dict(tok=tok, cp=cp)
            ref = run_fast_forced(self.tts, inputs, force)
            self.cases.append((inputs, force, ref, [Fn]))
        return [x[3][0] for x in self.cases]

    @torch.inference_mode()
    def evaluate(self):
        """Merge teacher-forced metrics over all eval prompts (frame-weighted)."""
        acc = {"talker": [], "cp": []}
        cb = {}
        for inputs, force, ref, lengths in self.cases:
            out = run_fast_forced(self.tts, inputs, force)
            r = compare(ref, out, lengths)
            for key in acc:
                acc[key].append((r[key]["valid_rows"], r[key]))
            for j, v in r["cp"]["by_codebook"].items():
                cb.setdefault(j, []).append((v["valid_rows"], v))
        def wavg(items, field):
            tot = sum(n for n, _ in items)
            vals = [(n, d[field]) for n, d in items]
            if any(v is None for _, v in vals):
                return None
            return sum(n * v for n, v in vals) / tot
        res = {}
        for key in ("talker", "cp"):
            res[key] = {f: wavg(acc[key], f) for f in ("tv_mean", "kl_mean", "argmax_agree")}
            res[key]["tv_p99_max"] = max(d["tv_p99"] for _, d in acc[key])
        res["cp_tv_by_codebook"] = [wavg(cb[str(j)], "tv_mean") for j in range(1, 16)]
        return res

    # -- apply a config ------------------------------------------------------------------------
    def select(self, comp):
        """component name -> list of target keys."""
        T = self.targets
        if comp == "t_attn": return [k for k in T if k[0] == "t" and k[1].isdigit() and k.endswith((".qkv", ".o"))]
        if comp == "t_mlp": return [k for k in T if k[0] == "t" and k[1].isdigit() and k.endswith((".gu", ".down"))]
        if comp == "t_head": return ["t.head"]
        if comp == "c_attn": return [k for k in T if k[0] == "c" and k[1].isdigit() and k.endswith((".qkv", ".o"))]
        if comp == "c_mlp": return [k for k in T if k[0] == "c" and k[1].isdigit() and k.endswith((".gu", ".down"))]
        if comp == "c_head": return [k for k in T if k.startswith("c.head")]
        raise KeyError(comp)

    @torch.inference_mode()
    def apply(self, cfg, skip=()):
        """cfg: {component: (bits, group, method)}; skip: iterable of target keys kept BF16."""
        self.restore()
        for comp, (bits, group, method) in cfg.items():
            for k in self.select(comp):
                if k in skip or bits >= 16:
                    continue
                w = self.targets[k]
                gram = self.grams.get(k)
                w.copy_(qc.fake_quant(self.orig[k], bits, group, method, gram))

    def frame_bytes(self, cfg, skip=()):
        """Weight bytes streamed per generated frame (decode), CP stack counted 15x, 15 heads once each."""
        tot = {"talker": 0.0, "cp": 0.0, "cp_head": 0.0, "t_head": 0.0}
        for k, w in self.targets.items():
            comp = ("t_head" if k == "t.head" else "c_head" if k.startswith("c.head") else
                    ("t_" if k[0] == "t" else "c_") + ("attn" if k.endswith((".qkv", ".o")) else "mlp"))
            bits, group, _ = cfg.get(comp, (16, 0, "rtn"))
            if k in skip:
                bits = 16
            b = qc.weight_bytes(w.shape[0], w.shape[1], bits, group)
            if comp == "t_head": tot["t_head"] += b
            elif comp == "c_head": tot["cp_head"] += b
            elif comp.startswith("t_"): tot["talker"] += b
            else: tot["cp"] += b * 14   # 14 decode steps reuse the stack (prefill step ~ same bytes)
        tot["cp"] += tot["cp"] / 14      # first CP step also streams the stack once -> 15x
        tot["total_MB"] = sum(tot.values()) / 2**20
        return tot
