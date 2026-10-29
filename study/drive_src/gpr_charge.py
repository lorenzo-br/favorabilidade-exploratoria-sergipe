import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel


class AnisotropicChargeGPR:
    """Anisotropic Gaussian Process Regressor for 2D spatial charge modeling."""

    def __init__(
        self,
        length_scale_major: float = 25000.0,
        anisotropy_ratio: float = 2.0,
        azimuth_deg: float = 45.0,
        normalize_y: bool = True,
    ):
        self.length_scale_major = float(length_scale_major)
        self.anisotropy_ratio = float(anisotropy_ratio)
        self.azimuth_deg = float(azimuth_deg)
        self.normalize_y = normalize_y

        theta = np.radians(azimuth_deg)
        c, s = np.cos(theta), np.sin(theta)
        self.rot_matrix = np.array([[c, s], [-s, c]])
        self.scale_vector = np.array([1.0, self.anisotropy_ratio])

        kernel = Matern(
            length_scale=self.length_scale_major,
            length_scale_bounds=(1e2, 1e6),
            nu=2.5,
        ) + WhiteKernel(
            noise_level=1e-3,
            noise_level_bounds=(1e-5, 1e-1),
        )
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=self.normalize_y,
            n_restarts_optimizer=2,
            random_state=42,
        )

    def _transform_coords(self, coords: np.ndarray) -> np.ndarray:
        coords_arr = np.asarray(coords, dtype=float)
        rotated = np.dot(coords_arr, self.rot_matrix.T)
        return rotated * self.scale_vector

    def fit(self, coords: np.ndarray, y: np.ndarray) -> "AnisotropicChargeGPR":
        coords_arr = np.asarray(coords, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        coords_trans = self._transform_coords(coords_arr)
        self.model.fit(coords_trans, y_arr)
        return self

    def predict(self, coords: np.ndarray, return_std: bool = True) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
        coords_arr = np.asarray(coords, dtype=float)
        coords_trans = self._transform_coords(coords_arr)
        if return_std:
            mean, std = self.model.predict(coords_trans, return_std=True)
            mean_clipped = np.clip(mean, a_min=0.0, a_max=None)
            return mean_clipped, std ** 2
        mean = self.model.predict(coords_trans, return_std=False)
        return np.clip(mean, a_min=0.0, a_max=None)

    def get_prior_variance(self) -> float:
        """Returns total prior variance sigma2_max on the same scale as predictions."""
        scale = 1.0
        if self.normalize_y and hasattr(self.model, "_y_train_std"):
            scale = float(self.model._y_train_std) ** 2

        if hasattr(self.model, "kernel_") and self.model.kernel_ is not None:
            k = self.model.kernel_
            sigma_f2 = 1.0
            sigma_n2 = 1e-3
            if hasattr(k, "k1"):
                sigma_f2 = float(getattr(k.k1, "constant_value", 1.0))
            if hasattr(k, "k2"):
                sigma_n2 = float(getattr(k.k2, "noise_level", 1e-3))
            return (sigma_f2 + sigma_n2) * scale
        return 1.001 * scale


def fit_anisotropic_gpr(
    coords: np.ndarray,
    values: np.ndarray,
    length_scale_major: float = 25000.0,
    anisotropy_ratio: float = 2.0,
    azimuth_deg: float = 45.0,
    normalize_y: bool = True,
) -> AnisotropicChargeGPR:
    """Helper to instantiate and fit AnisotropicChargeGPR."""
    gpr = AnisotropicChargeGPR(
        length_scale_major=length_scale_major,
        anisotropy_ratio=anisotropy_ratio,
        azimuth_deg=azimuth_deg,
        normalize_y=normalize_y,
    )
    return gpr.fit(coords, values)
