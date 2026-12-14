"""Data-separation check (no GPU): calibration (qlab.CALIB), TV dev set (qlab.EVAL), TV test set (tv_eval.TEST12),
QAD training sentences (qad_data.sentences, as used by qad_repro.sh), quality test set (labbase_eval) and the timing
texts. Reports exact duplicates and near-duplicates (character 6-gram Jaccard >= 0.3).
usage: python leakage_check.py   (needs ../quant_lab on PYTHONPATH)"""
import itertools, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quant_lab"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
ql = Path(__file__).resolve().parent.parent / "quant_lab"
src = (ql / "qlab.py").read_text(encoding="utf-8")   # qlab imports torch at module level: exec only the literals
ns = {}
exec(src[src.index("CALIB = ["):src.index("MAXTOK")], ns)
import qad_data, labbase_eval
tsrc = (Path(__file__).resolve().parent / "tv_eval.py").read_text(encoding="utf-8")
exec(tsrc[tsrc.index("TEST12 = ["):tsrc.index("MAXTOK")], ns)
from harness_common import DEFAULT_TEXTS
qad = {t for t, _, _ in qad_data.sentences(200, 200)}   # qad_repro.sh uses NTRAIN=400 -> 200 + 200
sets = {
    "calib": {t for t, _, _ in ns["CALIB"]}, "tv_dev6": {t for t, _, _ in ns["EVAL"]}, "tv_test12": {t for t, _, _ in ns["TEST12"]},
    "qad_train": qad, "quality_test": set(labbase_eval.EN + labbase_eval.ZH), "timing": {t for t, _, _ in DEFAULT_TEXTS.values()},
}
norm = lambda s: re.sub(r"[\W_]+", "", s.lower())
grams = lambda s, n=6: {s[i:i + n] for i in range(max(1, len(s) - n + 1))}
print("| 集合 A | 集合 B | 完全相同 | 近似重複（6-gram Jaccard ≥ 0.3） |\n|---|---|---:|---|")
for (a, A), (b, B) in itertools.combinations(sets.items(), 2):
    exact = len({norm(x) for x in A} & {norm(y) for y in B})
    near = []
    for x in A:
        gx = grams(norm(x))
        for y in B:
            gy = grams(norm(y)); j = len(gx & gy) / len(gx | gy)
            if j >= 0.3 and norm(x) != norm(y): near.append(f"{x[:18]}… ~ {y[:18]}…（{j:.2f}）")
    print(f"| {a} | {b} | {exact} | {'; '.join(near[:3]) or '0'}{' …' if len(near) > 3 else ''} |")
print(f"\nsizes: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))
