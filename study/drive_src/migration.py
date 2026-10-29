from pathlib import Path
from typing import Sequence, Union
import numpy as np
import geopandas as gpd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra


def reproject_faults_sad69_to_sirgas(
    fault_shp_path: Union[str, Path],
    target_crs: str = "EPSG:31984"
) -> gpd.GeoDataFrame:
    """Assigns native SAD69 Geographic (EPSG:4618) if none present, and reprojects to target CRS."""
    gdf = gpd.read_file(Path(fault_shp_path))
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4618)
    return gdf.to_crs(target_crs)


def compute_fault_conductance(
    dist_fault_m: np.ndarray,
    delta_f: float = 1500.0,
    beta: float = 4.0
) -> np.ndarray:
    """Computes continuous fault conductance surface C(x,y) = 1.0 + beta * exp(-D_fault / delta_f)."""
    dist_fault_arr = np.asarray(dist_fault_m, dtype=float)
    return 1.0 + beta * np.exp(-dist_fault_arr / delta_f)


def build_cost_adjacency_matrix(cost_surface: np.ndarray, res_m: float = 250.0) -> sp.csr_matrix:
    """Builds vectorized 8-neighbor sparse adjacency matrix for raster cost surface."""
    cost_arr = np.asarray(cost_surface, dtype=float)
    h, w = cost_arr.shape
    num_nodes = h * w

    rows_list = []
    cols_list = []
    data_list = []
    r_idx, c_idx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    u = r_idx * w + c_idx

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr = r_idx + dr
            nc = c_idx + dc
            valid = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
            u_valid = u[valid]
            v_valid = nr[valid] * w + nc[valid]
            dist_step = np.sqrt(dr**2 + dc**2) * res_m
            step_cost = dist_step * 0.5 * (cost_arr[r_idx[valid], c_idx[valid]] + cost_arr[nr[valid], nc[valid]])
            rows_list.append(u_valid)
            cols_list.append(v_valid)
            data_list.append(step_cost)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    data = np.concatenate(data_list)
    return sp.coo_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes)).tocsr()


def compute_dijkstra_shortest_distance(
    cost_surface: np.ndarray,
    source_indices: Sequence[int],
    res_m: float = 250.0,
    adj_csr: sp.csr_matrix | None = None,
) -> np.ndarray:
    """Computes exact 8-neighbor shortest path distance matrix from source indices across cost surface."""
    cost_arr = np.asarray(cost_surface, dtype=float)
    h, w = cost_arr.shape
    num_nodes = h * w

    sources = list(source_indices)
    if not sources:
        return np.empty((0, num_nodes), dtype=float)

    if adj_csr is None:
        adj_csr = build_cost_adjacency_matrix(cost_arr, res_m=res_m)

    dist_matrix = dijkstra(adj_csr, indices=sources)
    return dist_matrix


def compute_charge_accessibility_dijkstra(
    charge_grid: np.ndarray,
    conductance_grid: np.ndarray,
    d0_m: float = 15000.0,
    res_m: float = 250.0,
    batch_size: int = 50,
    max_sources: int | None = 25,
) -> np.ndarray:
    """Computes fault-conducted charge accessibility field using batched Dijkstra shortest paths across 8-neighbor raster."""
    charge_arr = np.asarray(charge_grid, dtype=float)
    conductance_arr = np.asarray(conductance_grid, dtype=float)
    if charge_arr.shape != conductance_arr.shape:
        raise ValueError(
            f"Shape mismatch: charge_grid {charge_arr.shape} vs conductance_grid {conductance_arr.shape}"
        )
    h, w = charge_arr.shape

    max_charge = np.max(charge_arr)
    if max_charge <= 0.0:
        return np.zeros_like(charge_arr)

    cost_surface = 1.0 / np.clip(conductance_arr, 1.0, 10.0)

    sources = np.argwhere(charge_arr > 0.05 * max_charge)
    if len(sources) == 0:
        return np.zeros_like(charge_arr)

    if max_sources is not None and len(sources) > max_sources:
        total_active_mass = float(np.sum(charge_arr[sources[:, 0], sources[:, 1]]))
        stride = int(np.ceil(len(sources) / max_sources))
        sub_idx = np.arange(0, len(sources), stride)
        sources_sub = sources[sub_idx]
        sub_sample_mass = float(np.sum(charge_arr[sources_sub[:, 0], sources_sub[:, 1]]))
        scale_factor = total_active_mass / max(sub_sample_mass, 1e-12)
        source_indices = [int(r * w + c) for r, c in sources_sub]
        source_weights = [charge_arr[r, c] * scale_factor for r, c in sources_sub]
    else:
        source_indices = [int(r * w + c) for r, c in sources]
        source_weights = [charge_arr[r, c] for r, c in sources]

    adj_csr = build_cost_adjacency_matrix(cost_surface, res_m=res_m)

    access_flat = np.zeros(h * w, dtype=float)
    # Process all sources in memory-bounded batches to prevent O(S * N) memory explosion on large grids
    for start_idx in range(0, len(source_indices), batch_size):
        end_idx = min(start_idx + batch_size, len(source_indices))
        batch_src = source_indices[start_idx:end_idx]
        batch_w = source_weights[start_idx:end_idx]
        batch_dist = compute_dijkstra_shortest_distance(cost_surface, batch_src, res_m=res_m, adj_csr=adj_csr)
        for i, w_charge in enumerate(batch_w):
            access_flat += w_charge * np.exp(-batch_dist[i, :] / d0_m)

    return access_flat.reshape((h, w))
