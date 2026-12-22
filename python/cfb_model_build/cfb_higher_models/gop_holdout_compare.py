"""Near-holdout 2024-25: GOP sdv.ts constants today (48.459 / 2.711 / 17.1697) vs the refit (gop_net_adj_epa),
both flat on the republished net_adj_epa. Paired 2,000-game bootstrap, seed 0.

Run from python/ with CFB_HM_CACHE pointing at the fit's dedicated 2014-25 cache.
Keep that directory unchanged between fitting and scoring. Missing inputs fail closed.
If mixed engine markers prevented the combined fit, rerun fit-pregame with the
same seasons and holdout plus --gop-only and use its gop_pregame_fit.json here.

  python -m cfb_model_build.cfb_higher_models.gop_holdout_compare ../models/pregame_fit.json
"""

import json
import sys
from math import erf, sqrt

import numpy as np
import polars as pl

from cfb_model_build.cfb_higher_models.data import build_game_frame
from cfb_model_build.cfb_higher_models.fit_pregame import gop_frame_digest

with open(sys.argv[1], encoding="utf-8") as source:
    candidate = json.load(source)
fit = candidate["gop_net_adj_epa"]
if sorted(candidate["holdout_seasons"]) != [2024, 2025] or set(fit["seasons"]) & {
    2024,
    2025,
}:
    raise ValueError("The comparison requires 2024 and 2025 to be held out")
seasons = list(range(2014, 2026))
frame = build_game_frame(seasons, snapshot_only=True)
if "gop_frame_sha256" in candidate and candidate[
    "gop_frame_sha256"
] != gop_frame_digest(frame):
    raise ValueError("The cached games do not match the GOP fit")
ho = frame.filter(pl.col("season").is_in([2024, 2025]))
ho = ho.drop_nulls(["net_adj_epa_home", "net_adj_epa_away"])
diff = (ho["net_adj_epa_home"] - ho["net_adj_epa_away"]).to_numpy()
neutral = ho["neutral_site"].to_numpy().astype(bool)
y = ho["margin"].to_numpy()
won = ho["home_won"].to_numpy().astype(float)
phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))


def score(scale, hfa, sd):
    m = scale * diff + np.where(neutral, 0.0, hfa)
    p = phi(m / sd)
    slope = np.polyfit(m, y, 1)[0]
    return m, np.abs(m - y), (p - won) ** 2, slope


rng = np.random.default_rng(0)
idx = rng.integers(0, len(y), size=(2000, len(y)))
old = score(48.4590, 2.7110, 17.1697)
new = score(fit["net_points_scale"], fit["hfa_points"], fit["margin_sd"])
print(f"n={len(y)}")
for lab, (m, ae, br, sl) in (("sdv.ts today", old), ("refit", new)):
    print(
        f"{lab:13s} MAE {ae.mean():.4f}  Brier {br.mean():.4f}  calibration slope {sl:.3f}"
    )
for lab, a, b in (("dMAE", new[1], old[1]), ("dBrier", new[2], old[2])):
    d = a - b
    bs = d[idx].mean(axis=1)
    print(
        f"{lab} (refit - today) {d.mean():+.4f} [{np.quantile(bs, 0.025):+.4f}, {np.quantile(bs, 0.975):+.4f}]"
    )
