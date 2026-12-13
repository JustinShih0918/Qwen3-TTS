import csv, collections, sys, io
rows = list(csv.reader(open("results/roof_ncu.csv", encoding="utf-8", errors="ignore")))
hi = next(i for i, r in enumerate(rows) if r and r[0] == "ID"); H = rows[hi]; ix = {h: i for i, h in enumerate(H)}
data = collections.OrderedDict()
for r in rows[hi + 1:]:
    if len(r) < len(H): continue
    k = r[ix["ID"]]; d = data.setdefault(k, {"name": r[ix["Kernel Name"]], "grid": r[ix["Grid Size"]] if "Grid Size" in ix else ""})
    v = r[ix["Metric Value"]].replace(",", "")
    try: d[r[ix["Metric Name"]]] = float(v)
    except: pass
    d["unit_" + r[ix["Metric Name"]]] = r[ix["Metric Unit"]]
def us(d): 
    t = d["gpu__time_duration.sum"]; u = d["unit_gpu__time_duration.sum"]
    return t * {"nsecond": 1e-3, "usecond": 1, "msecond": 1e3, "second": 1e6}.get(u, 1e-3)
def by(d, m, mul=1):
    v = d.get(m, 0); u = d.get("unit_" + m, "")
    return v * {"Kbyte": 1e3, "Mbyte": 1e6, "byte": 1, "Gbyte": 1e9}.get(u, 1)
print(len(data), "kernels")
groups = collections.OrderedDict()
for k, d in data.items():
    n = d["name"]
    base = "cp_gemv_p" if n.startswith("cp_gemv_p") else "cp_gemv" if n.startswith("cp_gemv") else "cp_attn" if n.startswith("cp_attn") else "attn_split" if n.startswith("attn_split") else "k_add_rmsnorm" if "add_rmsnorm" in n else "sample" if "sample" in n else n[:40]
    key = (base, d["launch__grid_size"], d["launch__block_size"])
    groups.setdefault(key, []).append(d)
tot = sum(us(d) for g in groups.values() for d in g)
print("sum us", round(tot, 1))
S = lambda d, m: d.get(m, 0)
print(f"{'kernel':16s} {'grid':>5s} {'n':>4s} {'us':>6s} {'tot_us':>7s} {'%':>5s} {'DRAM%':>6s} {'SM%':>5s} {'occ%':>5s} {'L2hit':>5s} {'MB':>6s} {'GB/s':>6s} {'FLOP/B':>7s} {'issue%':>6s} {'LSb':>5s} {'bar':>5s} {'wait':>5s} {'mio':>5s} {'lg':>5s}")
for key, g in sorted(groups.items(), key=lambda kv: -sum(us(d) for d in kv[1])):
    n = len(g); t = sum(us(d) for d in g); a = lambda m: sum(S(d, m) for d in g) / n
    mb = sum(by(d, "dram__bytes_read.sum") + by(d, "dram__bytes_write.sum") for d in g) / n
    fl = sum(2 * S(d, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum") + S(d, "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum") + S(d, "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum") for d in g) / n
    print(f"{key[0]:16s} {int(key[1]):5d} {n:4d} {t/n:6.2f} {t:7.1f} {100*t/tot:5.1f} {a('dram__throughput.avg.pct_of_peak_sustained_elapsed'):6.1f} {a('sm__throughput.avg.pct_of_peak_sustained_elapsed'):5.1f} {a('sm__warps_active.avg.pct_of_peak_sustained_active'):5.1f} {a('lts__t_sector_hit_rate.pct'):5.1f} {mb/1e6:6.2f} {mb/(t/n)/1e3:6.1f} {fl/max(mb,1):7.2f} {a('smsp__issue_active.avg.pct_of_peak_sustained_active'):6.1f} {a('smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio'):5.2f} {a('smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio'):5.2f} {a('smsp__average_warps_issue_stalled_wait_per_issue_active.ratio'):5.2f} {a('smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio'):5.2f} {a('smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio'):5.2f}")
