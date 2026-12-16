"""Summarise run_native_5070ti.sh output (bench_native.py JSONs) -> markdown table. usage: python native_report.py <dir>"""
import json, glob, statistics as st, sys
D = sys.argv[1]
rows = [("kopt", "koptT（原 Code2Wav）"), ("kopt+c2w", "koptT + 新 Code2Wav（Justin，推薦）"), ("kopt+T4tc_qg+K12h+c2w", "T4 + K12h + 新 Code2Wav（速度選項，未蒸餾 tail heads）")]
print("| 配置（5070 Ti） | talker ms/frame ↓（short／medium／long） | vocoder 解碼 ms ↓（s／m／l） | RTF ↓（s／m／l） | 次數 |\n|---|---|---|---|---:|")
cs = ("short", "medium", "long")
for k, l in rows:
    js = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"{D}/{k}_r*.json"))]
    if not js: continue
    def g(c, key): return st.median(j["cases"][c][key] for j in js)
    a = "／".join("%.2f" % g(c, "talker_ms_per_frame") for c in cs); b = "／".join("%.1f" % (g(c, "decode_ms")) for c in cs); r = "／".join("%.4f" % g(c, "rtf") for c in cs)
    print(f"| {l} | {a} | {b} | {r} | {len(js)} |")
