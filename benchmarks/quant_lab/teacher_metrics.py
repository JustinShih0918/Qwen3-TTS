"""Teacher-forced BF16/quantized comparisons for Qwen3-TTS 12Hz.

KL uses the full tempered softmax and is null if a reference-supported token
is masked by the candidate. TV, JS and lost mass use the default top-k sampler
(temperature 0.9, k=50, p=1). TV equals the *minimum* disagreement probability
under couplings, not the disagreement with independent RNG streams.
"""
import torch


def _topk_dist(scores, k):
    # Preserve all ties at the kth score, as in fast_generate._top_k_top_p.
    if 0 < k < scores.shape[-1]:
        kth = scores.topk(k, dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < kth, -torch.inf)
    return scores.softmax(-1)


def _measure(a, b, top_k, temperature):
    """One scalar per valid row, except for counts and raw logit extrema."""
    fa, fb = a.isfinite(), b.isfinite()
    if not ((fa | a.isneginf()).all() and (fb | b.isneginf()).all()
            and fa.any(-1).all() and fb.any(-1).all()):
        raise ValueError("Invalid logits: NaN, +inf or all tokens suppressed")
    valid = fa & fb
    diff = (a - b).abs().masked_fill(~valid, 0.)
    a_t, b_t = a / temperature, b / temperature
    la, lb = a_t.log_softmax(-1), b_t.log_softmax(-1)
    kl = (la.exp() * (la - lb).masked_fill(~valid, 0.)).sum(-1).clamp_min(0.)
    p, q = _topk_dist(a_t, top_k), _topk_dist(b_t, top_k)
    mid = (p + q) / 2
    def entropy(v):
        return -torch.special.xlogy(v, v).sum(-1)
    return dict(
        count=valid.sum(-1), total=diff.sum(-1), maximum=diff.amax(-1),
        scale=a.abs().masked_fill(~valid, 0.).amax(-1),
        agree=(a.argmax(-1) == b.argmax(-1)).float(),
        mask_drift=(fa != fb).any(-1), kl_infinite=(fa & ~fb).any(-1), kl=kl,
        tv=0.5 * (p - q).abs().sum(-1),
        js=(entropy(mid) - (entropy(p) + entropy(q)) / 2).clamp_min(0.),
        support_drift=((p > 0) != (q > 0)).any(-1).float(),
        lost_mass=p.masked_fill(q > 0, 0.).sum(-1),
    )


def _summary(rows):
    n = int(rows["count"].sum())
    maximum = float(rows["maximum"].max()) if n else None
    scale = float(rows["scale"].max())
    infinite = int(rows["kl_infinite"].sum())
    return dict(
        valid_rows=len(rows["tv"]),
        max_abs=maximum, mean_abs=float(rows["total"].sum()) / n if n else None,
        rel=maximum / scale if scale else None, argmax_agree=float(rows["agree"].mean()),
        mask_drift_rows=int(rows["mask_drift"].sum()), kl_infinite_rows=infinite,
        kl_mean=None if infinite else float(rows["kl"].mean()),
        tv_mean=float(rows["tv"].mean()), tv_p99=float(rows["tv"].quantile(.99)),
        js_mean_nats=float(rows["js"].mean()),
        topk_support_drift_rate=float(rows["support_drift"].mean()),
        topk_ref_mass_lost=float(rows["lost_mass"].mean()),
    )


@torch.inference_mode()
def compare(ref, out, lengths, *, groups=15, top_k=50, temperature=0.9):
    """Compare lists of [B,V] logits. lengths excludes EOS and padding.

    Move bounded chunks to CPU to stay within the shared-GPU memory cap.
    The talker has one extra position (EOS decision) per sequence. CP has
    exactly groups predictions per valid frame in frame-major order.
    """
    lengths = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
    if lengths.ndim != 1 or not lengths.numel() or lengths.min() < 0 or lengths.max() < 1:
        raise ValueError("Expected a nonempty batch with at least one audio frame")
    if groups < 1 or temperature <= 0:
        raise ValueError("Invalid group count or temperature")
    results = {}
    frames = int(lengths.max())
    for name, steps in (("talker", frames + 1), ("cp", frames * groups)):
        if len(ref[name]) != steps or len(out[name]) != steps:
            raise ValueError(f"{name}: expected {steps} steps, got {len(ref[name])} and {len(out[name])}")
        time = torch.arange(steps)[:, None]
        mask = time <= lengths if name == "talker" else time // groups < lengths
        chunks = []
        for start in range(0, steps, 256):
            keep = mask[start:start + 256]
            a, b = [torch.stack(src[name][start:start + 256]).cpu() for src in (ref, out)]
            if a.shape != b.shape or a.ndim != 3 or a.shape[:2] != keep.shape:
                raise ValueError(f"{name}: invalid logits shapes {tuple(a.shape)} vs {tuple(b.shape)}")
            chunks.append(_measure(a[keep].double(), b[keep].double(), top_k, temperature))
        rows = {k: torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]}
        results[name] = dict(steps=steps, **_summary(rows))
        if name == "cp":
            depth = (time % groups).expand_as(mask)[mask]
            results[name]["by_codebook"] = {
                str(j + 1): _summary({k: v[depth == j] for k, v in rows.items()})
                for j in range(groups)
            }
    return results
