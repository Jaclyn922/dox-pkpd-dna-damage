"""Step 5: local sensitivity of the best damage model (U2).

Each fitted parameter is changed by +10% and -10% on its own, the others stay at their best-fit
values, and we record how much the SSE increases. Large increases mean the fit depends strongly on
that parameter; tiny increases mean the data barely constrain it.
(This is a local, one-at-a-time analysis, not a profile likelihood: other parameters are not refitted.)

Needs:  results/dna-damage/damage_U2.json (from 04_damage_models.py)
Output: results/dna-damage/sensitivity_U2.json
"""
import numpy as np
import core

panels = core.load_panels()
fit = core.load_json("damage_U2.json")
p0 = fit["params"]


def sse(p):
    r = core.scaled_residuals(panels, lambda c, tt, s: core.simulate("U2", p, c, tt, s))
    return float(np.sum(r ** 2))


base = sse(p0)
delta = {}
for name in p0:
    delta[name] = []
    for f in (1.1, 0.9):
        p = dict(p0)
        p[name] = p0[name] * f
        delta[name].append(sse(p) - base)
    print(f"{name:6s}  +10%: {delta[name][0]:+.4f}   -10%: {delta[name][1]:+.4f}")
print(f"best-fit SSE = {base:.4f}")
print("saved", core.save_json(dict(base_SSE=base, delta_SSE={k: dict(plus10=v[0], minus10=v[1])
                                                               for k, v in delta.items()}), "sensitivity_U2.json"))
