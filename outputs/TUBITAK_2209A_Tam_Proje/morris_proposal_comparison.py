"""Proposal-aligned Morris comparison: IF, network/process XGBoost, early and late fusion.

Chronological 70/15/15 split. Model/threshold choices use train/validation only;
the final chronological test block is evaluated once after selection.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, average_precision_score)
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier


ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'work/morris/IanArffDataset.arff'
OUT=Path(__file__).resolve().parent
NETWORK=['address','function','length','crc rate','command response']
PROCESS=['setpoint','gain','reset rate','deadband','cycle time','rate','system mode','control scheme','pump','solenoid','pressure measurement']
SETS={'Ağ':NETWORK,'Süreç':PROCESS,'Erken füzyon':NETWORK+PROCESS}

def metrics(y,p,prob):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,p)),
      'attack_precision':float(precision_score(y,p,zero_division=0)),
      'attack_recall':float(recall_score(y,p,zero_division=0)),
      'attack_f1':float(f1_score(y,p,zero_division=0)),
      'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),
      'roc_auc':float(roc_auc_score(y,prob)), 'pr_auc':float(average_precision_score(y,prob)),
      'confusion_matrix':{'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}}

def best_threshold(y,prob):
    q=np.unique(np.r_[0.,np.quantile(prob,np.linspace(.001,.999,1000)),1.])
    scored=[(float(f1_score(y,prob>=t,average='macro',zero_division=0)),float(t)) for t in q]
    return max(scored,key=lambda z:z[0])[1]

