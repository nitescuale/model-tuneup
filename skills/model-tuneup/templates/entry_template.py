"""Entry file for model-tuneup: one model version = one entry file (or one params set).

Copy this file, then make fit_predict reproduce the user's model as faithfully as possible
(same features, same preprocessing, same estimator). Everything that learns from data
(scaling, imputation, encoding, feature selection, resampling) must be fitted inside
fit_predict on train_df only: tuneup.py calls it once per fold.

Contract
  train_df : DataFrame with the target column
  X_valid  : DataFrame without the target column (never contains labels)
  params   : dict from `tuneup.py cv --params '{...}'`
  seed     : int, use it for every random_state
  target   : name of the target column
  returns  : 1-D array, len(X_valid). Binary: probability of the positive class. Regression: prediction.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_predict(train_df, X_valid, params, seed, target):
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=params.get("C", 1.0), max_iter=1000, random_state=seed))
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid[X_train.columns])[:, 1]
