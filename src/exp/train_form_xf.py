"""Run so_train.py with LEAK-FREE same-season form features (src/so_form_xf.py: 5-fold match-grouped cross-fitting
for training/validation seasons; test unchanged). Same arguments as so_train.py. FORM_WEIGHT=all|m3 env selects
the aggregation weights. Does not modify so_train.py or so_form.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import so_train  # noqa: E402
from so_form_xf import form_features  # noqa: E402

_orig = so_train.base_features
so_train.base_features = lambda df, players, venues: pd.concat([_orig(df, players, venues), form_features(df, players)], axis=1)
if __name__ == "__main__":
    so_train.main()
