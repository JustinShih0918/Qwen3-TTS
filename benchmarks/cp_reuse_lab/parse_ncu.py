import csv, sys, statistics
for f in sys.argv[1:]:
    rows = [r for r in csv.reader(open(f)) if len(r) > 12 and r[0].isdigit()]
    d = {}
    for r in rows: d.setdefault(r[0], {})[r[12]] = float(r[14].replace(',', ''))
    ids = sorted(d, key=int)
    # drop the prefill graph/launches: keep rows with kernel-time similar to median
    ms = [d[i].get("dram__bytes_read.sum", 0) for i in ids]
    print(f, "n=", len(ids), "median DRAM read MB/graph", round(statistics.median(ms)/1e6, 1),
          "hit%", round(statistics.median(d[i].get("lts__t_sector_op_read_hit_rate.pct", 0) for i in ids), 1),
          "gpu_ms", round(statistics.median(d[i].get("gpu__time_duration.sum", 0) for i in ids)/1e6, 3))
