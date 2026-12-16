| 模式 | ms/step（talker，自然 EOS）↓ | RTF short／medium／long ↓ | decoder ms（medium）↓ | peak GiB ↓ |
|---|---:|---|---:|---:|
| HF 原版 generate（eager，bf16）（3 次） | 110.68 | 1.342／1.388／1.408 | 51 | 2.71 |
| team fast generator，無 Graph／Triton（3 次） | 45.38 | 0.586／0.568／0.562 | 52 | 2.97 |
| ＋Triton（3 次） | 15.43 | 0.201／0.196／0.196 | 52 | 2.97 |
| ＋CUDA Graph（無 Triton）（3 次） | 12.69 | 0.171／0.163／0.162 | 53 | 2.99 |
| team fast path（Graph＋Triton）（3 次） | 6.58 | 0.091／0.086／0.086 | 52 | 2.99 |
