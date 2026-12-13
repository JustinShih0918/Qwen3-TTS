import torch
x = torch.empty(512 * 2**20, dtype=torch.uint8, device="cuda"); y = torch.empty_like(x)
for _ in range(3): y.copy_(x)
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
e0.record()
for _ in range(20): y.copy_(x)
e1.record(); torch.cuda.synchronize(); t = e0.elapsed_time(e1) / 20 / 1e3
print("copy GB/s (r+w)", 2 * x.numel() / t / 1e9)
z = torch.empty(2**28, dtype=torch.float32, device="cuda"); 
e0.record()
for _ in range(20): s = z.sum()
e1.record(); torch.cuda.synchronize(); t = e0.elapsed_time(e1) / 20 / 1e3
print("read-only reduce GB/s", z.numel() * 4 / t / 1e9)
p = torch.cuda.get_device_properties(0); print(p.name, p.multi_processor_count, "SMs")
