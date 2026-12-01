"""Step 0 environment check: import all 7 libraries, print versions, fit TabNet on a dummy array."""
import sys
from importlib.metadata import version

import numpy as np
import pandas, sklearn, xgboost, shap, streamlit  # noqa: F401
import tensorflow as tf
import torch
from pytorch_tabnet.tab_model import TabNetClassifier

print("python", sys.version.split()[0])
for p in ["numpy", "pandas", "scikit-learn", "xgboost", "tensorflow", "torch",
          "pytorch-tabnet", "shap", "streamlit"]:
    print(f"  {p} {version(p)}")

rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 10)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(int)  # learnable rule, so a working fit beats chance
clf = TabNetClassifier(seed=0, verbose=0)
clf.fit(X[:1600], y[:1600], eval_set=[(X[1600:], y[1600:])], max_epochs=20, patience=0, batch_size=256)
acc = (clf.predict(X[1600:]) == y[1600:]).mean()
print("TabNet dummy accuracy:", round(acc, 3))
assert acc > 0.7, "TabNet trained but did not learn the dummy rule"

# Keras and XGBoost get one tiny fit too, so 'installs together' also means 'runs together'
m = tf.keras.Sequential([tf.keras.Input((10,)), tf.keras.layers.Dense(8, activation="relu"),
                         tf.keras.layers.Dense(1, activation="sigmoid")])
m.compile("adam", "binary_crossentropy")
m.fit(X, y, epochs=1, verbose=0)
xgboost.XGBClassifier(n_estimators=5).fit(X, y)
shap.TreeExplainer(xgboost.XGBClassifier(n_estimators=5).fit(X, y)).shap_values(X[:5])
print("Keras, XGBoost, SHAP smoke fits OK")
