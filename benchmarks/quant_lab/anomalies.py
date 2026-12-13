"""Per-utterance anomaly scan on results/quality_a: err = WER(en)/CER(zh) vs the input text; runaway = dur > 2x HF same item and > 8 s."""
import json, re, wave, sys, os, glob
O = lambda p: json.load(open(p, encoding="utf-8"))
D = "results/quality_a"; T = O(f"{D}/transcripts.json"); ts = {x["id"]: x for x in O(f"{D}/testset.json")}
def norm(s, zh): 
    s = re.sub(r"[^\w一-鿿]+", "" if zh else " ", s.lower()); return list(s.replace(" ", "")) if zh else s.split()
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
def dur(impl, name):
    with wave.open(f"{D}/{impl}/{name}.wav") as w: return w.getnframes() / w.getframerate()
out = {}
for key, text in T.items():
    impl, name = key.split("/"); iid = name.rsplit("_s", 1)[0]; x = ts[iid]; zh = x["lang"] == "Chinese"
    err = T[key]['err']
    d = dur(impl, name)
    base = "hf-seedB" if impl.endswith("seedB") else "hf"
    try: dh = dur(base, name)
    except Exception: dh = d
    if err > 0.5 or (d > 2 * dh and d > 8): out.setdefault(impl, []).append((name, round(err, 2), round(d, 1), round(dh, 1)))
for impl in sorted(out): print(impl, out[impl])
json.dump(out, open("results/anomalies.json", "w"), ensure_ascii=False, indent=1)
