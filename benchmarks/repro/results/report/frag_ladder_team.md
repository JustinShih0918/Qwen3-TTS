| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| team fast generator，無 Graph／Triton | 38.745（38.493–45.124） | — | 1.00× | 0.4843 | 181 | 2.06 |
| ＋Triton | 15.473（15.339–16.233） | ▼60.2%🟢 | 2.50× | 0.1960 | 82 | 2.06 |
| CUDA Graph（無 Triton） | 12.541（12.482–12.601） | ▼67.6%🟢 | 3.09× | 0.1631 | 78 | 2.08 |
| team fast path（Graph＋Triton） | 6.463（6.457–7.493） | ▼83.3%🟢 | 6.00× | 0.0864 | 48 | 2.08 |
