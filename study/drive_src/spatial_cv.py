import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from sergipe_hpm.gpr_charge import AnisotropicChargeGPR
from sergipe_hpm.migration import (
    compute_charge_accessibility_dijkstra,
    compute_fault_conductance,
)
from sergipe_hpm.wells import compute_exploration_ipw

try:
    from sergipe_hpm.model import WeightsOfEvidenceClassifier
except (ImportError, ModuleNotFoundError):
    from sklearn.base import BaseEstimator, ClassifierMixin

    class WeightsOfEvidenceClassifier(BaseEstimator, ClassifierMixin):
        """Classical Bayesian Weights of Evidence (WofE) multi-criteria prospectivity model with median thresholding."""

        def __init__(self):
            self.w_plus_ = []
            self.w_minus_ = []
            self.prior_logit_ = 0.0
            self.bin_thresholds_ = []

        def fit(
            self, X: np.ndarray, y: np.ndarray
        ) -> "WeightsOfEvidenceClassifier":
            N_pos = np.sum(y == 1)
            N_neg = np.sum(y == 0)
            p_prior = N_pos / max(len(y), 1)
            self.prior_logit_ = np.log(p_prior / max(1.0 - p_prior, 1e-6))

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

                w_plus = np.log(p_b_given_pos / p_b_given_neg)
                w_minus = np.log(p_notb_given_pos / p_notb_given_neg)

                self.w_plus_.append(w_plus)
                self.w_minus_.append(w_minus)

            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            logits = np.full(len(X), self.prior_logit_)
            for j in range(X.shape[1]):
                thresh = self.bin_thresholds_[j]
                B = X[:, j] >= thresh
                logits += np.where(B, self.w_plus_[j], self.w_minus_[j])

            probs_pos = 1.0 / (1.0 + np.exp(-logits))
            return np.column_stack([1.0 - probs_pos, probs_pos])


def get_spatial_block_keys(
    coords: np.ndarray, block_size_m: float = 15000.0
) -> list[tuple[int, int]]:
    """Computes stable coordinate integer tuple keys (bx, by) across any dataset."""
    coords_arr = np.asarray(coords, dtype=float)
    bx = np.floor(coords_arr[:, 0] / block_size_m).astype(int)
    by = np.floor(coords_arr[:, 1] / block_size_m).astype(int)
    return list(zip(bx.tolist(), by.tolist()))


class SpatialBlockCV:
    """Deterministic checkerboard spatial block cross-validation."""

    def __init__(
        self,
        n_splits: int = 5,
        block_size_m: float = 15000.0,
        random_state: int = 42,
    ):
        self.n_splits = n_splits
        self.block_size_m = block_size_m
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(
        self,
        coords: np.ndarray,
        y: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ):
        block_keys = get_spatial_block_keys(coords, self.block_size_m)
        all_indices = np.arange(len(coords))

        # Deterministic checkerboard fold assignment: (bx + by) % n_splits
        fold_assignments = np.array(
            [(bx + by) % self.n_splits for bx, by in block_keys]
        )

        for fold in range(self.n_splits):
            test_mask = fold_assignments == fold
            if np.all(~test_mask) or np.all(test_mask):
                continue
            test_idx = all_indices[test_mask]
            train_idx = all_indices[~test_mask]
            yield train_idx, test_idx


def sample_covariates_at_points(
    grids: list[np.ndarray],
    bounds: tuple[float, float, float, float],
    points: np.ndarray,
) -> np.ndarray:
    """Samples multi-channel covariate grids at given (X, Y) point locations."""
    minx, miny, maxx, maxy = bounds
    h, w = grids[0].shape
    points_arr = np.asarray(points, dtype=float)

    col = np.clip(
        np.floor((points_arr[:, 0] - minx) / (maxx - minx) * w).astype(int),
        0,
        w - 1,
    )
    row = np.clip(
        np.floor((maxy - points_arr[:, 1]) / (maxy - miny) * h).astype(int),
        0,
        h - 1,
    )

    sampled_channels = []
    for g in grids:
        vals = np.asarray(g[row, col], dtype=float)
        # Defense-in-depth: detect unphysical NoData sentinel values (> 1e10 or < -1e10)
        unphysical = np.abs(vals) > 1e10
        if np.any(unphysical):
            raise ValueError(
                f"Sampled covariate channel contains unphysical NoData sentinel values (e.g. {vals[unphysical][0]:.3e}). Ensure rasters are NoData-cleared before sampling."
            )
        sampled_channels.append(vals)

    features = np.column_stack(sampled_channels)
    return features


def run_fold_isolated_cv(
    wells_df: pd.DataFrame,
    control_spi_df: pd.DataFrame,
    structural_grids: list[np.ndarray],
    bounds: tuple[float, float, float, float],
    well_avg_toc: np.ndarray,
    block_size_m: float = 15000.0,
    n_splits: int = 5,
) -> dict:
    """Runs spatial block cross-validation with fold-isolated GPR, Dijkstra migration, and IPW refitting inside training blocks."""
    coords_wells = wells_df[["X_UTM", "Y_UTM"]].values
    y_wells = wells_df["Target"].values

    well_block_keys = get_spatial_block_keys(coords_wells, block_size_m)
    ctrl_coords = control_spi_df[["X", "Y"]].values
    ctrl_block_keys = get_spatial_block_keys(ctrl_coords, block_size_m)

    sbcv = SpatialBlockCV(n_splits=n_splits, block_size_m=block_size_m)
    splits = list(sbcv.split(coords_wells))
    if len(splits) == 0:
        raise ValueError("SpatialBlockCV produced 0 valid splits covering wells. Ensure block size and well distribution span multiple folds.")

    X_structural = sample_covariates_at_points(
        structural_grids, bounds, coords_wells
    )

    minx, miny, maxx, maxy = bounds
    dist_fault_m = structural_grids[0]
    ny, nx = dist_fault_m.shape
    res_x = (maxx - minx) / nx
    res_y = (maxy - miny) / ny
    conductance_grid = compute_fault_conductance(dist_fault_m)

    grid_x = minx + (np.arange(nx) + 0.5) * res_x
    grid_y = maxy - (np.arange(ny) + 0.5) * res_y
    xx, yy = np.meshgrid(grid_x, grid_y)
    grid_coords = np.column_stack([xx.ravel(), yy.ravel()])

    models = {
        "Proposed_RF": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        "Proposed_XGB": xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            eval_metric="logloss",
        ),
        "Baseline_Structural": RandomForestClassifier(
            n_estimators=100, max_depth=4, random_state=42
        ),
        "Baseline_Naive_Kriging": GaussianProcessRegressor(),
        "Baseline_WofE": WeightsOfEvidenceClassifier(),
    }

    metrics = {name: {"y_true": [], "y_pred": []} for name in models}

    for train_idx, test_idx in splits:
        train_blocks = set([well_block_keys[i] for i in train_idx])

        # Strictly select controls belonging to training blocks only
        ctrl_train_mask = np.array([k in train_blocks for k in ctrl_block_keys])
        ctrl_train = control_spi_df[ctrl_train_mask]

        if len(ctrl_train) < 3:
            raise ValueError(
                f"Spatial fold training blocks contain only {len(ctrl_train)} control boreholes (< 3). Ensure block partition assigns sufficient training controls."
            )

        gpr = AnisotropicChargeGPR()
        gpr.fit(ctrl_train[["X", "Y"]].values, ctrl_train["Q_exp"].values)

        charge_mean_flat = gpr.predict(grid_coords, return_std=False)
        charge_grid_fold = charge_mean_flat.reshape((ny, nx))
        access_grid_fold = compute_charge_accessibility_dijkstra(
            charge_grid_fold,
            conductance_grid,
            d0_m=15000.0,
            res_m=res_x,
        )

        charge_access_wells = sample_covariates_at_points(
            [access_grid_fold], bounds, coords_wells
        )

        w_train = compute_exploration_ipw(coords_wells[train_idx])

        X_tr = np.column_stack(
            [charge_access_wells[train_idx], X_structural[train_idx]]
        )
        X_te = np.column_stack(
            [charge_access_wells[test_idx], X_structural[test_idx]]
        )
        y_tr = y_wells[train_idx]
        y_te = y_wells[test_idx]

        if len(np.unique(y_tr)) > 1:
            for name, clf in models.items():
                if name in ("Proposed_RF", "Proposed_XGB"):
                    clf.fit(X_tr, y_tr, sample_weight=w_train)
                    prob = clf.predict_proba(X_te)[:, 1]
                elif name == "Baseline_Structural":
                    clf.fit(X_tr[:, 1:], y_tr, sample_weight=w_train)
                    prob = clf.predict_proba(X_te[:, 1:])[:, 1]
                elif name == "Baseline_Naive_Kriging":
                    valid_toc_tr = np.isfinite(well_avg_toc[train_idx])
                    if np.sum(valid_toc_tr) > 3:
                        clf.fit(
                            coords_wells[train_idx][valid_toc_tr],
                            well_avg_toc[train_idx][valid_toc_tr],
                        )
                        pred_toc = clf.predict(coords_wells[test_idx])
                        prob = 1.0 / (
                            1.0
                            + np.exp(
                                -(
                                    pred_toc
                                    - np.median(
                                        well_avg_toc[train_idx][valid_toc_tr]
                                    )
                                )
                            )
                        )
                    else:
                        prob = np.full(len(test_idx), 0.5)
                elif name == "Baseline_WofE":
                    clf.fit(X_tr, y_tr)
                    prob = clf.predict_proba(X_te)[:, 1]

                metrics[name]["y_true"].extend(y_te)
                metrics[name]["y_pred"].extend(prob)
        else:
            # Fallback for degenerate single-class training fold
            single_p = 1.0 if y_tr[0] == 1 else 0.0
            for name in models:
                metrics[name]["y_true"].extend(y_te)
                metrics[name]["y_pred"].extend(np.full(len(test_idx), single_p))

    results = {}
    for name, data in metrics.items():
        yt = data["y_true"]
        yp = data["y_pred"]
        if len(yt) != len(wells_df):
            raise ValueError(
                f"OOF predictions incomplete for {name}: received {len(yt)} predictions for {len(wells_df)} wells."
            )
        if len(yt) > 0 and len(np.unique(yt)) > 1:
            auc = float(roc_auc_score(yt, yp))
            pr_auc = float(average_precision_score(yt, yp))
            results[name] = {
                "roc_auc": auc,
                "pr_auc": pr_auc,
                "y_true": yt,
                "y_pred": yp,
            }
        else:
            results[name] = {
                "roc_auc": 0.5,
                "pr_auc": 0.5,
                "y_true": yt,
                "y_pred": yp,
            }

    return results


def run_ablation_cv(
    wells_df: pd.DataFrame,
    control_spi_df: pd.DataFrame,
    structural_grids: list[np.ndarray],
    bounds: tuple[float, float, float, float],
    block_size_m: float = 15000.0,
    n_splits: int = 5,
) -> dict:
    """Runs controlled component ablation study comparing E1 (Structural), E2 (Structural+Local Charge),
    E3 (Structural+Euclidean Access), and E4 (Structural+Dijkstra Access) under identical spatial folds and RF classifier."""
    coords_wells = wells_df[["X_UTM", "Y_UTM"]].values
    y_wells = wells_df["Target"].values

    well_block_keys = get_spatial_block_keys(coords_wells, block_size_m)
    ctrl_coords = control_spi_df[["X", "Y"]].values
    ctrl_block_keys = get_spatial_block_keys(ctrl_coords, block_size_m)

    sbcv = SpatialBlockCV(n_splits=n_splits, block_size_m=block_size_m)
    splits = list(sbcv.split(coords_wells))

    X_structural = sample_covariates_at_points(structural_grids, bounds, coords_wells)

    minx, miny, maxx, maxy = bounds
    dist_fault_m = structural_grids[0]
    ny, nx = dist_fault_m.shape
    res_x = (maxx - minx) / nx
    res_y = (maxy - miny) / ny
    conductance_grid = compute_fault_conductance(dist_fault_m)

    grid_x = minx + (np.arange(nx) + 0.5) * res_x
    grid_y = maxy - (np.arange(ny) + 0.5) * res_y
    xx, yy = np.meshgrid(grid_x, grid_y)
    grid_coords = np.column_stack([xx.ravel(), yy.ravel()])

    experiments = {
        "E1_Structural": {"y_true": [], "y_pred": []},
        "E2_ChargeLocal": {"y_true": [], "y_pred": []},
        "E3_EuclideanAccess": {"y_true": [], "y_pred": []},
        "E4_DijkstraAccess": {"y_true": [], "y_pred": []},
    }

    for train_idx, test_idx in splits:
        train_blocks = set([well_block_keys[i] for i in train_idx])
        ctrl_train_mask = np.array([k in train_blocks for k in ctrl_block_keys])
        ctrl_train = control_spi_df[ctrl_train_mask]

        if len(ctrl_train) < 3:
            raise ValueError("Training blocks contain insufficient control boreholes (< 3).")

        gpr = AnisotropicChargeGPR()
        gpr.fit(ctrl_train[["X", "Y"]].values, ctrl_train["Q_exp"].values)

        local_charge_wells = gpr.predict(coords_wells, return_std=False)

        charge_grid_flat = gpr.predict(grid_coords, return_std=False)
        charge_grid = charge_grid_flat.reshape((ny, nx))

        access_dijkstra_grid = compute_charge_accessibility_dijkstra(
            charge_grid, conductance_grid, d0_m=15000.0, res_m=res_x
        )
        access_dijkstra_wells = sample_covariates_at_points([access_dijkstra_grid], bounds, coords_wells)[:, 0]

        # E3: True analytical straight-line Euclidean distance from active kitchen sources to wells
        max_ch = np.max(charge_grid)
        src_rc = np.argwhere(charge_grid > 0.05 * max_ch)
        if len(src_rc) > 0:
            if len(src_rc) > 25:
                tot_mass = float(np.sum(charge_grid[src_rc[:, 0], src_rc[:, 1]]))
                stride = int(np.ceil(len(src_rc) / 25))
                sub_rc = src_rc[::stride]
                sub_mass = float(np.sum(charge_grid[sub_rc[:, 0], sub_rc[:, 1]]))
                scale_fac = tot_mass / max(sub_mass, 1e-12)
                src_w = charge_grid[sub_rc[:, 0], sub_rc[:, 1]] * scale_fac
                src_xy = np.column_stack([grid_x[sub_rc[:, 1]], grid_y[sub_rc[:, 0]]])
            else:
                src_w = charge_grid[src_rc[:, 0], src_rc[:, 1]]
                src_xy = np.column_stack([grid_x[src_rc[:, 1]], grid_y[src_rc[:, 0]]])

            diff_euc = coords_wells[:, None, :] - src_xy[None, :, :]
            d_euc = np.hypot(diff_euc[:, :, 0], diff_euc[:, :, 1])
            access_euclidean_wells = np.sum(src_w[None, :] * np.exp(-d_euc / 15000.0), axis=1)
        else:
            access_euclidean_wells = np.zeros(len(coords_wells))

        w_train = compute_exploration_ipw(coords_wells[train_idx])
        y_tr, y_te = y_wells[train_idx], y_wells[test_idx]

        feature_sets = {
            "E1_Structural": (X_structural[train_idx], X_structural[test_idx]),
            "E2_ChargeLocal": (
                np.column_stack([local_charge_wells[train_idx], X_structural[train_idx]]),
                np.column_stack([local_charge_wells[test_idx], X_structural[test_idx]]),
            ),
            "E3_EuclideanAccess": (
                np.column_stack([access_euclidean_wells[train_idx], X_structural[train_idx]]),
                np.column_stack([access_euclidean_wells[test_idx], X_structural[test_idx]]),
            ),
            "E4_DijkstraAccess": (
                np.column_stack([access_dijkstra_wells[train_idx], X_structural[train_idx]]),
                np.column_stack([access_dijkstra_wells[test_idx], X_structural[test_idx]]),
            ),
        }

        for exp_name, (X_tr, X_te) in feature_sets.items():
            clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
            clf.fit(X_tr, y_tr, sample_weight=w_train)
            prob = clf.predict_proba(X_te)[:, 1]
            experiments[exp_name]["y_true"].extend(y_te)
            experiments[exp_name]["y_pred"].extend(prob)

    results = {}
    for exp_name, data in experiments.items():
        yt, yp = data["y_true"], data["y_pred"]
        auc = float(roc_auc_score(yt, yp))
        pr_auc = float(average_precision_score(yt, yp))
        results[exp_name] = {
            "roc_auc": auc,
            "pr_auc": pr_auc,
            "y_true": yt,
            "y_pred": yp,
        }
    return results
