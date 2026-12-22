"""Explore residual aggregation on a saved LSTM-AE without test-label tuning."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from hai_lstm_ae_full_strict_10seed import LSTMAE, windows, get_features, DATA, OUT, WINDOW

@torch.inference_mode()
def residuals(model,x,device,step=1):
    w=windows(x,step); out=[]
    for i in range(0,len(w),256):
        b=torch.from_numpy(np.array(w[i:i+256],copy=True)).to(device)
        out.append((model(b)[:,-1]-b[:,-1]).square().cpu().numpy())
    return np.concatenate(out)

