"""Run so_train.py with same-season form features (src/so_form.py) added to the base features.
Same arguments as so_train.py. Does not modify so_train.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import so_train  # noqa: E402
from so_form import form_features  # noqa: E402

_orig = so_train.base_features


def base_plus_form(df, players, venues):
    return pd.concat([_orig(df, players, venues), form_features(df, players)], axis=1)


so_train.base_features = base_plus_form
if __name__ == "__main__":
    so_train.main()
