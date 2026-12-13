"""Background GPU telemetry (SM / memory clock, temperature, power, utilization, throttle reasons) during a block.

Nothing in the earlier benchmarks recorded clocks, so a 1–2% shift between sessions could not be attributed to
the GPU state. This sampler uses NVML (pynvml / nvidia-ml-py) when importable and falls back to `nvidia-smi`.
It only *records*; locking clocks needs admin rights (see README), which the container usually does not have.
"""
import statistics
import subprocess
import threading
import time

# NVML clocks-event (throttle) reason bits we care about
REASONS = {0x1: "gpu_idle", 0x2: "app_clock_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
           0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake"}
BAD = 0x4 | 0x8 | 0x20 | 0x40 | 0x80


class Telemetry:
    def __init__(self, interval_s=0.2, device_index=0):
        self.interval = interval_s
        self.idx = device_index
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.backend = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.backend = "nvml"
        except Exception:
            self._nv = None
            self.backend = "nvidia-smi"

    def _sample(self):
        t = time.perf_counter()
        if self._nv is not None:
            nv, h = self._nv, self._h
            try:
                reasons = nv.nvmlDeviceGetCurrentClocksEventReasons(h)
            except Exception:
                try:
                    reasons = nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)
                except Exception:
                    reasons = 0
            return dict(t=t, sm=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                        mem=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
                        temp=nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                        power=nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
                        util=nv.nvmlDeviceGetUtilizationRates(h).gpu, reasons=int(reasons))
        out = subprocess.run(["nvidia-smi", "-i", str(self.idx),
                              "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,"
                              "clocks_event_reasons.active", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        v = [x.strip() for x in out.stdout.strip().split(",")]
        num = lambda s: float(s) if s.replace(".", "", 1).isdigit() else None
        reasons = int(v[5], 16) if len(v) > 5 and v[5].startswith("0x") else 0
        return dict(t=t, sm=num(v[0]), mem=num(v[1]), temp=num(v[2]), power=num(v[3]), util=num(v[4]), reasons=reasons)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(self._sample())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return summarize(self.samples, self.backend)


def summarize(samples, backend=None):
    if not samples:
        return dict(backend=backend, n=0)
    out = dict(backend=backend, n=len(samples))
    for k in ("sm", "mem", "temp", "power", "util"):
        vals = [s[k] for s in samples if s.get(k) is not None]
        if vals:
            out[k] = dict(mean=statistics.fmean(vals), min=min(vals), max=max(vals))
    bad = [s for s in samples if s.get("reasons", 0) & BAD]
    out["throttle_frac"] = len(bad) / len(samples)
    seen = 0
    for s in samples:
        seen |= s.get("reasons", 0)
    out["reasons_seen"] = [name for bit, name in REASONS.items() if seen & bit]
    return out
