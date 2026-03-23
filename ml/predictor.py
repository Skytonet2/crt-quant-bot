"""
ml/predictor.py
Win-probability classifier. Filters CRT signals to only those with
statistically significant edge. Retrains periodically from journal.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb; HAS_XGB = True
except ImportError:
    HAS_XGB = False

from config.settings import AgentConfig

log = logging.getLogger("ml.predictor")


class MLPredictor:
    def __init__(self, cfg: AgentConfig):
        self.cfg       = cfg
        self.mc        = cfg.ml
        self._pipeline: Optional[Pipeline] = None
        self._trained  = False
        self._base     = 0.50
        self._cv_auc   = 0.50
        self._feat_names: List[str] = []
        self._path     = Path(self.mc.model_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def predict(self, vec: np.ndarray, feature_names: Optional[List[str]] = None) -> float:
        if not self._trained or self._pipeline is None:
            return self._base
        # Skip unreliable model (AUC < 0.55 = near random)
        if self._cv_auc < 0.55:
            log.debug(f"ML model unreliable (AUC={self._cv_auc:.3f}), returning base={self._base}")
            return self._base
        try:
            x = np.nan_to_num(vec.reshape(1, -1), nan=0.0)
            n_expected = self._pipeline.named_steps["scaler"].n_features_in_
            if x.shape[1] != n_expected:
                if feature_names and self._feat_names:
                    # Map trained feature names (feat_X) to live feature names (X)
                    trained = [n.replace("feat_", "") for n in self._feat_names]
                    indices = []
                    for tn in trained:
                        if tn in feature_names:
                            indices.append(feature_names.index(tn))
                    if len(indices) == n_expected:
                        x = x[:, indices]
                    else:
                        log.warning(f"Feature map failed: matched {len(indices)}/{n_expected}")
                        return self._base
                else:
                    log.warning(f"Feature count mismatch: got {x.shape[1]} need {n_expected}")
                    return self._base
            return float(np.clip(self._pipeline.predict_proba(x)[0][1], 0, 1))
        except Exception as e:
            log.warning(f"predict: {e}")
            return self._base

    def should_trade(self, p: float) -> bool:
        # If model is unreliable, don't block trades
        if self._cv_auc < 0.55:
            return True
        return p >= self.mc.min_p_win

    def train(
        self, X: np.ndarray, y: np.ndarray,
        feat_names: Optional[List[str]] = None,
    ) -> dict:
        if len(X) < self.mc.min_samples:
            log.warning(f"Only {len(X)} samples (need {self.mc.min_samples})")
            return {"status": "skipped", "n": len(X)}
        if feat_names: self._feat_names = feat_names
        X  = np.nan_to_num(X, nan=0.0)
        y  = np.array(y, dtype=int)
        log.info(f"Training ML: {len(X)} samples WR={y.mean():.2%}")

        model    = self._build_model()
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
        cv       = StratifiedKFold(n_splits=self.mc.cv_folds, shuffle=True, random_state=42)
        cv_auc   = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=2)
        pipeline.fit(X, y)
        self._pipeline = pipeline
        self._trained  = True
        self._base     = float(y.mean())
        self._cv_auc   = float(cv_auc.mean())
        self.save()
        metrics = {
            "status":   "trained",
            "n":        len(X),
            "wr":       float(y.mean()),
            "cv_auc":   float(cv_auc.mean()),
            "cv_std":   float(cv_auc.std()),
            "top_feats": self._importance()[:5],
        }
        log.info(f"ML trained: CV_AUC={cv_auc.mean():.3f}±{cv_auc.std():.3f}")
        return metrics

    def train_from_journal(self, df: pd.DataFrame) -> dict:
        feat_cols = [c for c in df.columns if c.startswith("feat_")]
        if not feat_cols or "profitable" not in df.columns:
            return {"status": "no_data"}
        clean = df[feat_cols + ["profitable"]].dropna()
        return self.train(clean[feat_cols].values, clean["profitable"].values,
                          feat_names=feat_cols)

    def save(self):
        try:
            joblib.dump({"pipeline": self._pipeline, "base": self._base,
                         "names": self._feat_names, "trained": self._trained,
                         "cv_auc": self._cv_auc},
                        self._path)
        except Exception as e: log.error(f"save: {e}")

    def load(self) -> bool:
        if not self._path.exists(): return False
        try:
            b = joblib.load(self._path)
            self._pipeline   = b["pipeline"]
            self._base       = b.get("base", 0.5)
            self._feat_names = b.get("names", [])
            self._trained    = b.get("trained", True)
            self._cv_auc     = b.get("cv_auc", 0.50)
            log.info(f"Model loaded from {self._path} (AUC={self._cv_auc:.3f})")
            return True
        except Exception as e:
            log.error(f"load: {e}"); return False

    def _build_model(self):
        mc = self.mc
        if mc.model_type == "xgboost" and HAS_XGB:
            return xgb.XGBClassifier(
                n_estimators=mc.xgb_n, max_depth=mc.xgb_depth,
                learning_rate=mc.xgb_lr, subsample=mc.xgb_subsample,
                colsample_bytree=mc.xgb_colsample,
                use_label_encoder=False, eval_metric="logloss",
                random_state=42, n_jobs=2)
        return RandomForestClassifier(
            n_estimators=mc.rf_n, max_depth=mc.rf_depth,
            min_samples_leaf=mc.rf_min_leaf, random_state=42, n_jobs=2)

    def _importance(self) -> List[Tuple[str, float]]:
        if not self._pipeline or not self._feat_names: return []
        try:
            imp = self._pipeline.named_steps["model"].feature_importances_
            return sorted(zip(self._feat_names, imp), key=lambda x: -x[1])
        except: return []
