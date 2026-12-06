"""Modern high-dimensional trajectory and topological inference for spectral manifolds.

Implements:
1. Elastic Principal Graphs / Trees (ElPiGraph; Albergante et al. 2018, arXiv:1804.07580)
   comparing 1D principal curves (H0) vs. branching principal trees (H1) with parallel
   bootstrap bifurcation stability (B = 200).
2. Multiscale Diffusion Pseudotime (DPT; Haghverdi et al. 2016, Nature Methods 13, 845)
   with multi-anchor invariance checks.
3. Vietoris-Rips Persistent Homology (H0, H1) via Ripser (Bauer 2021, arXiv:1908.02518)
   on stratified subsamples to test continuous manifold vs. discrete islands (H2).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import networkx as nx
import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def _build_elastic_matrices(n_nodes: int, edges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Build edge Laplacian L_edge and harmonic star-bending matrix H_star (Albergante+18)."""
    L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        L[u, u] += 1.0
        L[v, v] += 1.0
        L[u, v] -= 1.0
        L[v, u] -= 1.0
        adj[u].append(v)
        adj[v].append(u)

    H = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for v in range(n_nodes):
        deg = len(adj[v])
        if deg >= 2:
            # Penalty || y_v - (1/deg) * sum_{u in N(v)} y_u ||^2 = || c^T Y ||^2
            c = np.zeros(n_nodes, dtype=np.float64)
            c[v] = 1.0
            for u in adj[v]:
                c[u] = -1.0 / deg
            H += np.outer(c, c)
    return L, H


def _solve_node_positions(
    X: np.ndarray,
    Y: np.ndarray,
    edges: list[tuple[int, int]],
    lam: float,
    mu: float,
    n_em: int = 8,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Optimize node coordinates Y by EM (assign -> closed-form regularized linear solve)."""
    n_pts = X.shape[0]
    n_nodes = Y.shape[0]
    L, H = _build_elastic_matrices(n_nodes, edges)
    reg = lam * L + mu * H
    Y_curr = Y.copy()
    labels = np.zeros(n_pts, dtype=np.int32)

    for _ in range(n_em):
        d2 = cdist(X, Y_curr, metric="sqeuclidean")
        labels = np.argmin(d2, axis=1).astype(np.int32)
        counts = np.bincount(labels, minlength=n_nodes).astype(np.float64)
        rhs = np.zeros_like(Y_curr)
        np.add.at(rhs, labels, X)
        # Scale data term by 1 / n_pts so lam, mu are sample-size invariant
        A = np.diag(counts / n_pts) + reg + 1e-6 * np.eye(n_nodes)
        Y_new = np.linalg.solve(A, rhs / n_pts)
        if np.max(np.abs(Y_new - Y_curr)) < 1e-4:
            Y_curr = Y_new
            break
        Y_curr = Y_new

    d2 = cdist(X, Y_curr, metric="sqeuclidean")
    labels = np.argmin(d2, axis=1).astype(np.int32)
    mse = float(np.mean(d2[np.arange(n_pts), labels]))
    edge_e = float(np.trace(Y_curr.T @ L @ Y_curr))
    star_e = float(np.trace(Y_curr.T @ H @ Y_curr))
    energy = mse + lam * edge_e + mu * star_e
    return Y_curr, labels, mse, energy


def fit_elastic_principal_graph(
    X: np.ndarray,
    max_nodes: int = 25,
    lam: float = 0.01,
    mu: float = 0.1,
    allow_branching: bool = True,
    subsample_fit: int = 6000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Fit an Elastic Principal Graph (1D curve or branching tree; Albergante et al. 2018).

    Starts from the 2-node principal axis segment and grows greedily using topological
    grammar operations (edge bisection and leaf addition) up to `max_nodes`.
    """
    rng = np.random.default_rng(seed)
    n_all, d = X.shape
    if n_all > subsample_fit:
        idx_fit = rng.choice(n_all, size=subsample_fit, replace=False)
        X_fit = X[idx_fit].astype(np.float64)
    else:
        X_fit = X.astype(np.float64)

    # Initialize 2 nodes along first principal axis
    mu_x = X_fit.mean(axis=0)
    xc = X_fit - mu_x
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    v1 = vt[0]
    sd1 = float(np.std(xc @ v1))
    Y = np.vstack([mu_x - 0.5 * sd1 * v1, mu_x + 0.5 * sd1 * v1])
    edges: list[tuple[int, int]] = [(0, 1)]
    Y, _, mse, energy = _solve_node_positions(X_fit, Y, edges, lam, mu, n_em=10)

    while len(Y) < max_nodes:
        n_cur = len(Y)
        deg = np.zeros(n_cur, dtype=int)
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1

        best_cand = None
        best_e = float("inf")

        # Grammar Op 1: Bisect any existing edge (u, v) -> (u, new), (new, v)
        for ei, (u, v) in enumerate(edges):
            mid = 0.5 * (Y[u] + Y[v])
            Y_try = np.vstack([Y, mid])
            e_try = edges[:ei] + edges[ei + 1 :] + [(u, n_cur), (n_cur, v)]
            Y_opt, _, m_opt, e_opt = _solve_node_positions(X_fit, Y_try, e_try, lam, mu, n_em=5)
            if e_opt < best_e:
                best_e = e_opt
                best_cand = (Y_opt, e_try, m_opt, e_opt)

        # Grammar Op 2: Add leaf to a node (only leaf nodes if allow_branching=False; any node if True)
        # Compute per-node residual centroid to place new leaf toward unexplained variance
        d2_cur = cdist(X_fit, Y, metric="sqeuclidean")
        lab_cur = np.argmin(d2_cur, axis=1)
        for v in range(n_cur):
            if (not allow_branching) and deg[v] >= 2:
                continue
            pts_v = X_fit[lab_cur == v]
            if len(pts_v) < 10:
                continue
            # Pick direction of maximum residual variance around node v
            diffs = pts_v - Y[v]
            far_pt = pts_v[int(np.argmax(np.sum(diffs * diffs, axis=1)))]
            new_pos = 0.5 * (Y[v] + far_pt)
            Y_try = np.vstack([Y, new_pos])
            e_try = edges + [(v, n_cur)]
            Y_opt, _, m_opt, e_opt = _solve_node_positions(X_fit, Y_try, e_try, lam, mu, n_em=5)
            if e_opt < best_e:
                best_e = e_opt
                best_cand = (Y_opt, e_try, m_opt, e_opt)

        if best_cand is None:
            break
        Y, edges, mse, energy = best_cand

    # Final high-accuracy EM pass and assignment of ALL n_all points
    Y, _, _, _ = _solve_node_positions(X_fit, Y, edges, lam, mu, n_em=15)
    # Assign full dataset in chunks to stay lean on RAM
    node_assign = np.zeros(n_all, dtype=np.int32)
    sq_err = np.zeros(n_all, dtype=np.float64)
    for s in range(0, n_all, 8000):
        e = min(s + 8000, n_all)
        d2 = cdist(X[s:e], Y, metric="sqeuclidean")
        node_assign[s:e] = np.argmin(d2, axis=1)
        sq_err[s:e] = d2[np.arange(e - s), node_assign[s:e]]
    full_mse = float(np.mean(sq_err))

    # Build NetworkX tree, extract branch nodes (deg >= 3) and decompose into branches
    G = nx.Graph()
    G.add_nodes_from(range(len(Y)))
    for u, v in edges:
        G.add_edge(u, v, weight=float(np.linalg.norm(Y[u] - Y[v])))

    branch_nodes = [v for v, d_v in G.degree() if d_v >= 3]
    leaf_nodes = [v for v, d_v in G.degree() if d_v == 1]

    # Segment tree into branches (connected components after removing branch nodes, each edge path)
    branch_id_per_node = _segment_tree_branches(G, branch_nodes)
    point_branch = branch_id_per_node[node_assign]
    branch_counts = np.bincount(point_branch)
    branch_fracs = branch_counts / float(n_all)
    n_sig_branches = int(np.sum(branch_fracs >= 0.10))

    # Curvilinear tree distance from root leaf (largest-degree path endpoint / node 0 leaf)
    root_node = leaf_nodes[0] if leaf_nodes else 0
    path_lens = nx.single_source_dijkstra_path_length(G, root_node, weight="weight")
    node_curve_coord = np.array([path_lens.get(v, 0.0) for v in range(len(Y))], dtype=np.float64)
    if node_curve_coord.max() > 0:
        node_curve_coord /= node_curve_coord.max()
    point_curve_coord = node_curve_coord[node_assign].astype(np.float32)

    return {
        "Y": Y.astype(np.float32),
        "edges": edges,
        "node_assign": node_assign,
        "point_branch": point_branch.astype(np.int32),
        "branch_id_per_node": branch_id_per_node.astype(np.int32),
        "branch_nodes": branch_nodes,
        "leaf_nodes": leaf_nodes,
        "n_branch_nodes": len(branch_nodes),
        "n_branches_total": int(len(branch_counts)),
        "n_significant_branches_ge10pct": n_sig_branches,
        "branch_fracs": branch_fracs.tolist(),
        "mse_full": full_mse,
        "energy_fit": float(energy),
        "point_curve_coord": point_curve_coord,
    }


def _segment_tree_branches(G: nx.Graph, branch_nodes: list[int]) -> np.ndarray:
    """Assign every node in a tree to a contiguous branch ID separated by branch points (deg>=3)."""
    n_nodes = G.number_of_nodes()
    if not branch_nodes:
        return np.zeros(n_nodes, dtype=np.int32)

    branch_set = set(branch_nodes)
    labels = np.full(n_nodes, -1, dtype=np.int32)
    cur_b = 0

    # Connected components of G \ branch_nodes define pure branch arms
    G_sub = G.subgraph([v for v in G.nodes() if v not in branch_set])
    comps = sorted(nx.connected_components(G_sub), key=lambda c: (-len(c), min(c)))
    for comp in comps:
        for v in comp:
            labels[v] = cur_b
        cur_b += 1

    # Assign each branch node to the largest neighboring branch (or a junction core if desired)
    for b in branch_nodes:
        nbr_labs = [labels[u] for u in G.neighbors(b) if labels[u] >= 0]
        if nbr_labs:
            labels[b] = min(nbr_labs)  # lowest ID = largest arm
        else:
            labels[b] = 0
    return labels


def bootstrap_elpigraph_stability(
    X: np.ndarray,
    max_nodes: int = 25,
    lam: float = 0.01,
    mu: float = 0.1,
    n_boot: int = 200,
    subsample_fit: int = 3500,
    seed: int = 1337,
    n_jobs: int = 8,
) -> dict[str, Any]:
    """Parallel bootstrap stability test for ElPiGraph bifurcations (H0 vs. H1)."""
    def _one_boot(b_idx: int) -> tuple[int, int, float, float]:
        res_branch = fit_elastic_principal_graph(
            X,
            max_nodes=max_nodes,
            lam=lam,
            mu=mu,
            allow_branching=True,
            subsample_fit=subsample_fit,
            seed=seed + 1000 + b_idx,
        )
        res_1d = fit_elastic_principal_graph(
            X,
            max_nodes=max_nodes,
            lam=lam,
            mu=mu,
            allow_branching=False,
            subsample_fit=subsample_fit,
            seed=seed + 1000 + b_idx,
        )
        return (
            res_branch["n_branch_nodes"],
            res_branch["n_significant_branches_ge10pct"],
            res_branch["mse_full"],
            res_1d["mse_full"],
        )

    out = Parallel(n_jobs=n_jobs)(delayed(_one_boot)(b) for b in range(n_boot))
    n_bn = np.array([o[0] for o in out])
    n_sig_b = np.array([o[1] for o in out])
    mse_br = np.array([o[2] for o in out])
    mse_1d = np.array([o[3] for o in out])
    rel_gain = (mse_1d - mse_br) / np.maximum(mse_1d, 1e-12)

    return {
        "n_boot": int(n_boot),
        "frac_has_branch_node": float(np.mean(n_bn >= 1)),
        "frac_ge2_sig_branches": float(np.mean(n_sig_b >= 2)),
        "frac_ge3_sig_branches": float(np.mean(n_sig_b >= 3)),
        "median_n_branch_nodes": float(np.median(n_bn)),
        "median_n_sig_branches": float(np.median(n_sig_b)),
        "median_mse_branch": float(np.median(mse_br)),
        "median_mse_1d": float(np.median(mse_1d)),
        "median_rel_mse_gain": float(np.median(rel_gain)),
        "ci95_rel_mse_gain": [float(np.percentile(rel_gain, 2.5)), float(np.percentile(rel_gain, 97.5))],
    }


def compute_diffusion_pseudotime(
    evals: np.ndarray,
    phi: np.ndarray,
    root_idx: int,
) -> np.ndarray:
    """Multiscale Diffusion Pseudotime (DPT; Haghverdi et al. 2016, Nature Methods 13, 845)."""
    weights = evals / np.maximum(1.0 - evals, 1e-6)
    diff = (phi - phi[root_idx : root_idx + 1, :]) * weights[None, :]
    dpt = np.sqrt(np.sum(diff * diff, axis=1))
    p99 = float(np.percentile(dpt, 99.5))
    if p99 > 0:
        dpt = np.clip(dpt / p99, 0.0, 1.0)
    return dpt.astype(np.float32)


def compute_multi_anchor_dpt(
    evals: np.ndarray,
    phi: np.ndarray,
    psi: np.ndarray,
    giant_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute DPT from 3 extremal diffusion anchors and check rank-ordering coherence."""
    idx_g = np.nonzero(giant_mask)[0]
    root_min_psi1 = int(idx_g[np.argmin(psi[idx_g, 0])])
    root_max_psi1 = int(idx_g[np.argmax(psi[idx_g, 0])])
    root_max_psi2 = int(idx_g[np.argmax(psi[idx_g, 1])])

    dpt_a = compute_diffusion_pseudotime(evals, phi, root_min_psi1)
    dpt_b = compute_diffusion_pseudotime(evals, phi, root_max_psi1)
    dpt_c = compute_diffusion_pseudotime(evals, phi, root_max_psi2)

    rho_ab = float(spearmanr(dpt_a[idx_g], dpt_b[idx_g]).statistic)
    rho_ac = float(spearmanr(dpt_a[idx_g], dpt_c[idx_g]).statistic)
    return {
        "dpt_primary": dpt_a,
        "dpt_anchor_max_psi1": dpt_b,
        "dpt_anchor_max_psi2": dpt_c,
        "root_indices": [root_min_psi1, root_max_psi1, root_max_psi2],
        "spearman_opposite_anchors": rho_ab,
        "spearman_orthogonal_anchor": rho_ac,
    }


def compute_persistent_homology_tda(
    X: np.ndarray,
    n_subsample: int = 3000,
    n_repeats: int = 20,
    maxdim: int = 1,
    seed: int = 1337,
    n_jobs: int = 8,
) -> dict[str, Any]:
    """Compute Vietoris-Rips H0 and H1 persistent homology via Ripser (Bauer 2021)."""
    from ripser import ripser

    def _one_tda(r_idx: int) -> dict[str, float]:
        rng = np.random.default_rng(seed + 5000 + r_idx)
        pick = rng.choice(len(X), size=min(n_subsample, len(X)), replace=False)
        dgms = ripser(X[pick], maxdim=maxdim)["dgms"]
        # H0 finite deaths (drop single inf component)
        h0 = dgms[0]
        h0_fin = np.sort(h0[np.isfinite(h0[:, 1]), 1])[::-1]
        h0_max = float(h0_fin[0]) if len(h0_fin) > 0 else 0.0
        h0_p99 = float(np.percentile(h0_fin, 99)) if len(h0_fin) > 10 else 0.0
        h0_med = float(np.median(h0_fin)) if len(h0_fin) > 0 else 1e-6
        # H1 lifetimes (death - birth)
        h1_life = np.sort(dgms[1][:, 1] - dgms[1][:, 0])[::-1] if (maxdim >= 1 and len(dgms[1]) > 0) else np.array([0.0])
        return {
            "h0_max_death": h0_max,
            "h0_p99_death": h0_p99,
            "h0_median_death": h0_med,
            "h0_gap_ratio_max_over_p99": h0_max / max(h0_p99, 1e-8),
            "h1_max_lifetime": float(h1_life[0]),
            "h1_n_features_gt_h0med": int(np.sum(h1_life > h0_med)),
        }

    reps = Parallel(n_jobs=n_jobs)(delayed(_one_tda)(r) for r in range(n_repeats))
    summary: dict[str, Any] = {"n_repeats": int(n_repeats), "n_subsample": int(n_subsample)}
    for key in reps[0].keys():
        vals = np.array([d[key] for d in reps], dtype=np.float64)
        summary[f"{key}_median"] = float(np.median(vals))
        summary[f"{key}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    return summary
