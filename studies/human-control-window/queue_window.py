"""
Control window of a reviewer who approves the requests of many agents.

    python studies/human-control-window/queue_window.py

Requests arrive at rate lambda (Poisson) and are reviewed one at a time in
order of arrival. A review takes W_req on average, exponentially distributed
(M/M/1). Each request has a deadline T after it arrives: an agent that has no
answer by then acts on its own. Two cases:

  stay    the reviewer works through every request, also those whose agent has
          already acted, so the time in the queue is exponential with rate
          (1 - rho) / W_req and the share reviewed in time is
          1 - exp(-(1 - rho) T / W_req) (needs rho < 1)
  leave   a request leaves the queue when its agent acts, also during its
          review (M/M/1 with deterministic impatience), simulated

The script reports the share reviewed in time and the shortest deadline T for
which it reaches 1 - ALPHA. For an idle reviewer and a 30 s deadline it also
gives the share with lognormal review times of the same mean.

Output: results/queue_results.txt
"""

import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W_REQ_S = 20.0          # illustrative mean review time
ALPHA = 0.05
RATES_PER_MIN = (1, 2, 3, 4)
DEADLINES_S = (30, 60, 90, 120, 180, 300, 600)
N_REQUESTS = 200000
SEED = 0


def share_stay(lam, T, w=W_REQ_S):
    rho = lam * w
    return 1.0 - math.exp(-(1.0 - rho) * T / w) if rho < 1 else 0.0


def share_leave(lam, T, w=W_REQ_S, n=N_REQUESTS, seed=SEED):
    rng = np.random.default_rng(seed)
    arrive = np.cumsum(rng.exponential(1.0 / lam, n))
    review = rng.exponential(w, n)
    free, ok = 0.0, 0
    for a, s in zip(arrive, review):
        start = max(a, free)
        if start >= a + T:          # the agent acted while the request waited
            continue
        if start + s <= a + T:
            ok += 1
            free = start + s
        else:                       # the agent acts during the review, which stops
            free = a + T
    return ok / n


def share_idle_lognormal(T, cv, w=W_REQ_S):
    """Idle reviewer, review time lognormal with mean w and coefficient of variation cv."""
    sig = math.sqrt(math.log(1.0 + cv * cv))
    mu = math.log(w) - sig * sig / 2.0
    return 0.5 * (1.0 + math.erf((math.log(T) - mu) / (sig * math.sqrt(2.0))))


def shortest_deadline(f, lam, hi=3000.0):
    if f(lam, hi) < 1 - ALPHA:
        return None
    lo = 0.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if f(lam, mid) >= 1 - ALPHA:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    lines = [f"[Review queue] mean review time {W_REQ_S:.0f} s (exponential), alpha {ALPHA}, "
             f"{N_REQUESTS} simulated requests per point (seed {SEED})"]
    for name, f in (("stay", share_stay), ("leave", share_leave)):
        for r in (0,) + RATES_PER_MIN:
            lam = max(r, 1e-6) / 60.0
            shares = ", ".join(f"T {T} s {100 * f(lam, T):.1f}%" for T in DEADLINES_S)
            t = shortest_deadline(f, lam)
            tmin = "none" if t is None else f"{t:.0f} s"
            lines.append(f"  {name}, {r} per minute (rho {lam * W_REQ_S:.2f}): shortest deadline {tmin}; {shares}")
    shares = ", ".join(f"CV {cv} {100 * share_idle_lognormal(30.0, cv):.1f}%" for cv in (0.3, 0.45, 0.6, 1.0))
    lines.append(f"  idle reviewer, T 30 s, lognormal review time with the same mean: {shares}")
    out = os.path.join(HERE, "results", "queue_results.txt")
    with open(out, "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
