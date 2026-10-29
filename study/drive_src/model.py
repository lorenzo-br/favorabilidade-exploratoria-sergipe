import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import gaussian_kde


class WeightsOfEvidenceClassifier(BaseEstimator, ClassifierMixin):
    """Classical Bayesian Weights of Evidence (WofE) multi-criteria prospectivity model using median binarization."""

    def __init__(self):
        self.w_plus_ = []
        self.w_minus_ = []
        self.prior_logit_ = 0.0
        self.bin_thresholds_ = []
        self.classes_ = np.array([0, 1])

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "WeightsOfEvidenceClassifier":
        X = np.asarray(X)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            self.classes_ = np.array([0, 1])

        N_pos = np.sum(y == 1)
        N_neg = np.sum(y == 0)
        p_prior = np.clip(N_pos / max(len(y), 1), 1e-6, 1.0 - 1e-6)
        self.prior_logit_ = float(np.log(p_prior / (1.0 - p_prior)))

        self.w_plus_ = []
        self.w_minus_ = []
        self.bin_thresholds_ = []

        for j in range(X.shape[1]):
            col = X[:, j]
            thresh = float(np.median(col))
            self.bin_thresholds_.append(thresh)
            B = col >= thresh

            n_b_pos = np.sum(B & (y == 1))
            n_b_neg = np.sum(B & (y == 0))
            n_notb_pos = np.sum((~B) & (y == 1))
            n_notb_neg = np.sum((~B) & (y == 0))

            p_b_given_pos = (n_b_pos + 0.5) / (N_pos + 1.0)
            p_b_given_neg = (n_b_neg + 0.5) / (N_neg + 1.0)
            p_notb_given_pos = (n_notb_pos + 0.5) / (N_pos + 1.0)
            p_notb_given_neg = (n_notb_neg + 0.5) / (N_neg + 1.0)

            w_plus = float(np.log(p_b_given_pos / p_b_given_neg))
            w_minus = float(np.log(p_notb_given_pos / p_notb_given_neg))

            self.w_plus_.append(w_plus)
            self.w_minus_.append(w_minus)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        logits = np.full(len(X), self.prior_logit_, dtype=float)
        for j in range(X.shape[1]):
            thresh = self.bin_thresholds_[j]
            B = X[:, j] >= thresh
            logits += np.where(B, self.w_plus_[j], self.w_minus_[j])

        probs_pos = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        return np.column_stack([1.0 - probs_pos, probs_pos])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)


def compute_confidence_mask(
    gpr_var: np.ndarray,
    sigma2_max: float,
    well_coords: np.ndarray,
    grid_coords: np.ndarray,
    h_bandwidth: float = 10000.0,
    rho_0: float = 2.5e-9,
) -> np.ndarray:
    """Computes explicit confidence mask: (1 - var/var_max) * (1 - exp(-rho_well / rho_0)) using exact metric kernel."""
    coords = np.asarray(well_coords, dtype=float)
    grid = np.asarray(grid_coords, dtype=float)

    if grid.ndim > 2:
        grid_2d = grid.reshape(-1, 2)
    else:
        grid_2d = grid

    diff = grid_2d[:, None, :] - coords[None, :, :]
    dist_sq = np.sum(diff**2, axis=-1)
    # Spatial point intensity (well density in wells per m^2 per spec §5.4 plain-language definition)
    rho_well = np.sum(
        np.exp(-0.5 * dist_sq / (h_bandwidth**2)) / (2.0 * np.pi * (h_bandwidth**2)),
        axis=1,
    )

    gpr_var_arr = np.asarray(gpr_var, dtype=float)
    var_term = np.clip(1.0 - (gpr_var_arr / max(float(sigma2_max), 1e-6)), a_min=0.0, a_max=1.0)
    density_term = 1.0 - np.exp(-rho_well / max(float(rho_0), 1e-12))

    if density_term.shape != var_term.shape and density_term.size == var_term.size:
        density_term = density_term.reshape(var_term.shape)

    return var_term * density_term


def train_evaluate_all_benchmarks(
    X: np.ndarray,
    y: np.ndarray,
    splits: list,
    weights: np.ndarray | None,
    mature_field_mask: np.ndarray,
    well_coords: np.ndarray,
    well_avg_toc: np.ndarray,
) -> dict:
    """Evaluates proposed models against Baseline 1 (Spatial Kriging of TOC), Baseline 2 (Structural), and Baseline 3 (WofE)."""
    X = np.asarray(X)
    y = np.asarray(y)
    mature_field_mask = np.asarray(mature_field_mask, dtype=bool)
    well_coords = np.asarray(well_coords)
    well_avg_toc = np.asarray(well_avg_toc)

    if weights is None:
        weights = np.ones(len(y), dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    benchmarks = {
        "Proposed_RF": RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
        "Proposed_XGB": xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss"),
        "Baseline_Structural": RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42),
        "Baseline_Naive_Kriging": GaussianProcessRegressor(),
        "Baseline_WofE": WeightsOfEvidenceClassifier(),
    }

    metrics = {name: {"y_true": [], "y_pred": []} for name in benchmarks}

    for train_idx, test_idx in splits:
        X_tr, y_tr, w_tr = X[train_idx], y[train_idx], weights[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        coords_tr, coords_te = well_coords[train_idx], well_coords[test_idx]
        toc_tr = well_avg_toc[train_idx]

        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue

        for name, clf in benchmarks.items():
            if name in ("Proposed_RF", "Proposed_XGB"):
                clf.fit(X_tr, y_tr, sample_weight=w_tr)
                prob = clf.predict_proba(X_te)[:, 1]
            elif name == "Baseline_Structural":
                X_tr_struct = X_tr[:, 1:] if X_tr.shape[1] > 1 else X_tr
                X_te_struct = X_te[:, 1:] if X_te.shape[1] > 1 else X_te
                clf.fit(X_tr_struct, y_tr, sample_weight=w_tr)
                prob = clf.predict_proba(X_te_struct)[:, 1]
            elif name == "Baseline_Naive_Kriging":
                valid_toc = np.isfinite(toc_tr)
                if np.sum(valid_toc) > 3:
                    clf.fit(coords_tr[valid_toc], toc_tr[valid_toc])
                    pred_toc = clf.predict(coords_te)
                    diff = np.clip(pred_toc - np.median(toc_tr[valid_toc]), -50.0, 50.0)
                    prob = 1.0 / (1.0 + np.exp(-diff))
                else:
                    prob = np.full(len(test_idx), 0.5)
            elif name == "Baseline_WofE":
                clf.fit(X_tr, y_tr)
                prob = clf.predict_proba(X_te)[:, 1]

            metrics[name]["y_true"].extend(y_te)
            metrics[name]["y_pred"].extend(prob)

    results = {}
    for name, data in metrics.items():
        if len(data["y_true"]) > 0 and len(np.unique(data["y_true"])) > 1:
            auc = float(roc_auc_score(data["y_true"], data["y_pred"]))
            pr_auc = float(average_precision_score(data["y_true"], data["y_pred"]))
            results[name] = {"roc_auc": auc, "pr_auc": pr_auc, "y_true": data["y_true"], "y_pred": data["y_pred"]}
        else:
            results[name] = {"roc_auc": 0.5, "pr_auc": 0.5, "y_true": [], "y_pred": []}

    if np.any(mature_field_mask) and np.any(~mature_field_mask):
        y_train_lfo = y[~mature_field_mask]
        y_test_lfo = y[mature_field_mask]
        if len(np.unique(y_train_lfo)) >= 2 and len(np.unique(y_test_lfo)) >= 2:
            clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
            clf.fit(X[~mature_field_mask], y_train_lfo, sample_weight=weights[~mature_field_mask] if weights is not None else None)
            lfo_prob = clf.predict_proba(X[mature_field_mask])[:, 1]
            lfo_auc = float(roc_auc_score(y_test_lfo, lfo_prob))
            results["Proposed_RF"]["LFO_Score"] = lfo_auc
        else:
            results["Proposed_RF"]["LFO_Score"] = np.nan
    else:
        results["Proposed_RF"]["LFO_Score"] = np.nan

    return results
