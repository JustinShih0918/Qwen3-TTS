# speed_lab

偏速度的品質 trade-off 實驗（CP codebook 截斷、tail heads、early exit、Talker W4 + Tensor Core）。
報告與優先序：[`SPEED_TRADEOFF_zh-TW.md`](SPEED_TRADEOFF_zh-TW.md)；GPU 一鍵腳本：`./run_speed.sh test|timing|tv|codec|quality|all`。
CPU 測試：`python -m pytest benchmarks/speed_lab/tests -q`（需 torch；不需 GPU）。
所有 `SPEED_*` 預設關閉；不設時行為與 kopt 相同。
