"""Local decision for synchronous NEXTN. All times in ms, estimates supplied before dispatch."""
from qwen35_f_fit import predict


def choose_step(model, method, b, ctx, wait, hist, current, switch_ms, residual_ms, budget_ms):
    """Prefer useful commits/time among tiers that fit the next output deadline."""
    candidates = []
    for k in (3, 4):
        ms, commits = predict(model, "decode", k, b, ctx, 0, wait, hist, method)
        if k != current:
            ms += switch_ms[current, k]
        risk_ms = ms + residual_ms[k]
        candidates.append((max(0, risk_ms - budget_ms), -commits/ms, k != current, k, risk_ms))
    _, _, _, step, reserved = min(candidates)
    return step, reserved


def schedule(prefill_ms, decode_ms, ttft_slack, stream_slack):
    """Return (chunk cap, conflict). Zero selects Decode first.

    prefill_ms maps currently feasible caps to conservative service times.
    ttft_slack already subtracts remaining Prefill service before first output.
    stream_slack is time left to the next output, before reserving Decode.
    """
    fits = [n for n,t in prefill_ms.items() if t + decode_ms <= stream_slack]
    if fits:
        return max(fits), False
    if decode_ms <= ttft_slack:
        return 0, False
    # Both goals cannot be guaranteed. Progress the urgent first request.
    return min(prefill_ms), True
