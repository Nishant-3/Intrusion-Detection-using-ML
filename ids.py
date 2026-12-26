"""Data loading, preprocessing and the hybrid intrusion detector (NSL-KDD)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = """duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot
num_failed_logins logged_in num_compromised root_shell su_attempted num_root num_file_creations
num_shells num_access_files num_outbound_cmds is_host_login is_guest_login count srv_count
serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate
srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate
dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate
dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate
dst_host_srv_rerror_rate""".split()
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
SEED = 42


def load(path):
    df = pd.read_csv(path, header=None, names=FEATURES + ["label", "difficulty"])
    return df[FEATURES], df["label"]


def make_preprocessor():
    # log1p tames very large byte counts before scaling
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer
    return ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                              StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


class AnomalyDetectors:
    """Isolation Forest and autoencoder, both fitted on NORMAL traffic only."""

    def fit(self, X_normal, X_normal_val, false_alarm_rate=0.02):
        self.pca = PCA(n_components=0.95, random_state=SEED).fit(X_normal)
        self.forest = IsolationForest(n_estimators=200, random_state=SEED).fit(
            self.pca.transform(X_normal))
        self.autoencoder = MLPRegressor(hidden_layer_sizes=(64, 16, 64), max_iter=40,
                                        batch_size=256, random_state=SEED)
        self.autoencoder.fit(X_normal, X_normal)
        q = 1 - false_alarm_rate
        self.thresholds = {k: np.quantile(v, q) for k, v in self.scores(X_normal_val).items()}
        return self

    def scores(self, X):
        error = np.mean((X - self.autoencoder.predict(X)) ** 2, axis=1)
        return {"Isolation Forest": -self.forest.score_samples(self.pca.transform(X)),
                "Autoencoder": error}

    def predict(self, X):
        return {k: (v > self.thresholds[k]).astype(int) for k, v in self.scores(X).items()}


def hybrid_predict(supervised_model, anomaly, X):
    """Attack if the Random Forest OR the autoencoder flags the connection."""
    rf = (supervised_model.predict_proba(X)[:, 1] >= 0.5).astype(int)
    return rf | anomaly.predict(X)["Autoencoder"]
