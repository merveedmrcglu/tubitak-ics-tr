"""Causal Morris features used in the repeated-seed experiment.
Rows are stably sorted by time. Windows include the current row and past rows only.
No attack labels are used as inputs. Median imputation is fitted on training only.
"""
import numpy as np
import pandas as pd
from scipy.io import arff
from morris_proposal_comparison import NETWORK, PROCESS, DATA

def load_features(forward_fill=False):
    raw, _ = arff.loadarff(DATA)
    df = pd.DataFrame(raw)
    for c in df:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)
    y = (df['binary result'].astype(str).str.strip() == '1').astype(np.uint8).to_numpy()
    base = {c: pd.to_numeric(df[c], errors='coerce') for c in NETWORK + PROCESS}
    if forward_fill:
        # Only values already observed at or before this packet are carried.
        for c in PROCESS:
            base[c] = base[c].ffill()
    extra = {}
    for c, s in base.items():
        extra[c+'__delta1'] = s.diff().fillna(0)
        for w in (5, 20):
            r = s.rolling(w, min_periods=1)
            extra[f'{c}__mean{w}'] = r.mean()
            extra[f'{c}__std{w}'] = r.std().fillna(0)
            extra[f'{c}__range{w}'] = r.max()-r.min()
    extra = pd.DataFrame(extra)
    groups = {'Ağ': NETWORK, 'Süreç': PROCESS, 'Füzyon': NETWORK+PROCESS}
    features = {}
    for name, cols in groups.items():
        selected = [c for c in extra if c.split('__')[0] in cols]
        features[name] = pd.concat([pd.DataFrame({c:base[c] for c in cols}), extra[selected]], axis=1)
    return df, y, features
