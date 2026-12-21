"""Leak-free same-season form (src/so_form_xf.py, FORM_WEIGHT env) PLUS same-season residual player effects
(src/so_form_rx.py), which need the stage-1 situation probabilities: residual_history is wrapped so its outputs get
rx_* columns computed from each frame's own s1_*. Requires --resid-hist. Same arguments as so_train.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import so_train  # noqa: E402
from so_form_xf import form_features  # noqa: E402
from so_form_rx import add_to  # noqa: E402

_orig_base = so_train.base_features
so_train.base_features = lambda df, players, venues: pd.concat([_orig_base(df, players, venues), form_features(df, players)], axis=1)
_orig_rh = so_train.residual_history


def residual_history_rx(Xb_fit, df_fit, y_fit, Xb_apply, df_apply, folds, **kw):
    rf, ra = _orig_rh(Xb_fit, df_fit, y_fit, Xb_apply, df_apply, folds, **kw)
    s1 = [f"s1_{c}" for c in so_train.CLASSES]
    rf = pd.concat([rf, add_to(df_fit.reset_index(drop=True), rf[s1].to_numpy())], axis=1)
    ra = [pd.concat([r, add_to(d.reset_index(drop=True), r[s1].to_numpy())], axis=1) for r, d in zip(ra, df_apply)]
    return rf, ra


so_train.residual_history = residual_history_rx
if __name__ == "__main__":
    so_train.main()
