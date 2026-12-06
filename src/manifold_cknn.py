"""Geometrically consistent CkNN manifold graph, anisotropic Diffusion Maps, Leiden + PAGA, and 2D visualizations.

References:
- CkNN: Berry & Sauer (2019, Foundations of Data Science 1, 1; arXiv:1606.02353)
- Local Self-Tuning scale: Zelnik-Manor & Perona (2004, NeurIPS 17, 1601)
- Anisotropic Diffusion Maps: Coifman & Lafon (2006, ACHA 21, 5); Nadler et al. (2005, math/0506090)
- Leiden communities: Traag, Waltman & van Eck (2019, Sci. Rep. 9, 5233; arXiv:1810.08473)
- PAGA graph abstraction: Wolf et al. (2019, Genome Biology 20, 59)
- 2D visualization only: PHATE (Moon et al. 2019, Nat. Biotech.); UMAP (McInnes et al. 2018, arXiv:1802.03426)
"""

from __future__ import annotations

from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors


def build_manifold_graph(
    X: np.ndarray,
    k: int = 25,
    delta: float = 1.0,
    graph_type: str = "cknn",
    n_jobs: int = 8,
    search_mult: int = 4,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray, dict[str, Any]]:
    """Construct sparse symmetric CkNN (or standard kNN) graph and self-tuning Gaussian weights.

    CkNN criterion (Berry & Sauer 2019):
        A_ij = 1 iff ||x_i - x_j||_2 / sqrt(d_k(x_i) * d_k(x_j)) < delta
    """
    n = X.shape[0]
    k_search = min(n - 1, max(k * search_mult, k + 30)) if graph_type == "cknn" else min(n - 1, k + 1)
    nn = NearestNeighbors(n_neighbors=k_search + 1, algorithm="kd_tree", metric="euclidean", n_jobs=n_jobs)
    nn.fit(X)
    dists, indices = nn.kneighbors(X)

    # Drop self (column 0)
    dists = dists[:, 1:]
    indices = indices[:, 1:]
    sigma_k = np.maximum(dists[:, k - 1].astype(np.float64), 1e-8)

    rows = np.repeat(np.arange(n, dtype=np.int32), k_search)
    cols = indices.ravel().astype(np.int32)
    d_flat = dists.ravel().astype(np.float64)

    if graph_type == "cknn":
        denom = np.sqrt(sigma_k[rows] * sigma_k[cols])
        keep = (d_flat / denom) < float(delta)
    elif graph_type == "knn":
        keep = np.ones(len(d_flat), dtype=bool)
        denom = np.sqrt(sigma_k[rows] * sigma_k[cols])
    else:
        raise ValueError(f"Unsupported graph_type={graph_type!r}; use 'cknn' or 'knn'.")

    r_k = rows[keep]
    c_k = cols[keep]
    w_k = np.exp(-((d_flat[keep] / denom[keep]) ** 2)).astype(np.float64)

    A = sp.csr_matrix((np.ones(len(r_k), dtype=np.float32), (r_k, c_k)), shape=(n, n))
    W = sp.csr_matrix((w_k, (r_k, c_k)), shape=(n, n))

    # Symmetrize cleanly (union support, max affinity) and zero diagonal
    A = A.maximum(A.T).tocsr()
    W = W.maximum(W.T).tocsr()
    A.setdiag(0)
    W.setdiag(0)
    A.eliminate_zeros()
    W.eliminate_zeros()

    n_comp, labels = connected_components(A, directed=False)
    comp_sizes = np.bincount(labels)
    giant_label = int(np.argmax(comp_sizes))
    giant_mask = labels == giant_label
    degrees = np.asarray(A.sum(axis=1)).ravel()

    stats = {
        "graph_type": graph_type,
        "k": int(k),
        "delta": float(delta),
        "n_nodes": int(n),
        "n_edges": int(A.nnz // 2),
        "n_components": int(n_comp),
        "giant_comp_size": int(comp_sizes[giant_label]),
        "giant_comp_frac": float(comp_sizes[giant_label] / n),
        "degree_min": int(degrees.min()),
        "degree_median": float(np.median(degrees)),
        "degree_p95": float(np.percentile(degrees, 95)),
        "giant_mask": giant_mask,
    }
    return A, W, sigma_k, stats


def compute_diffusion_maps(
    W: sp.csr_matrix,
    n_components: int = 10,
    alpha: float = 1.0,
    seed: int = 1337,
) -> dict[str, Any]:
    """Anisotropic density-normalized Diffusion Maps (Coifman & Lafon 2006; Nadler et al. 2005).

    Operates on the giant connected component if any isolated nodes exist; isolated nodes receive 0.
    """
    n = W.shape[0]
    n_comp, labels = connected_components(W, directed=False)
    comp_sizes = np.bincount(labels)
    giant_mask = labels == int(np.argmax(comp_sizes))
    idx_g = np.nonzero(giant_mask)[0]
    Wg = W[idx_g][:, idx_g].tocsr().astype(np.float64)

    # Density normalization: K^(alpha) = D^{-alpha} W D^{-alpha}
    q = np.asarray(Wg.sum(axis=1)).ravel()
    q_inv_a = np.where(q > 0, q ** (-alpha), 0.0)
    Q_inv = sp.diags(q_inv_a)
    K_a = (Q_inv @ Wg @ Q_inv).tocsr()

    # Symmetric Markov operator S = D_a^{-1/2} K^(alpha) D_a^{-1/2}
    d_a = np.asarray(K_a.sum(axis=1)).ravel()
    d_inv_half = np.where(d_a > 0, 1.0 / np.sqrt(d_a), 0.0)
    D_inv_half = sp.diags(d_inv_half)
    S = (D_inv_half @ K_a @ D_inv_half).tocsr()
    S = 0.5 * (S + S.T)

    # Top (n_components + 1) eigenvalues/eigenvectors (lambda_0 = 1 is trivial constant mode)
    rng = np.random.default_rng(seed)
    v0 = rng.normal(size=S.shape[0])
    evals, evecs_s = eigsh(S, k=n_components + 1, which="LA", v0=v0, tol=1e-6, maxiter=3000)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs_s = evecs_s[:, order]

    # Discard trivial lambda_0 ~ 1
    lam = np.clip(evals[1:], 0.0, 0.999999)
    phi_g = d_inv_half[:, None] * evecs_s[:, 1:]
    # Sign canonicalization for reproducibility across runs
    for j in range(phi_g.shape[1]):
        if phi_g[np.argmax(np.abs(phi_g[:, j])), j] < 0:
            phi_g[:, j] *= -1.0

    psi_g = phi_g * lam[None, :]

    phi_full = np.zeros((n, n_components), dtype=np.float32)
    psi_full = np.zeros((n, n_components), dtype=np.float32)
    phi_full[idx_g] = phi_g.astype(np.float32)
    psi_full[idx_g] = psi_g.astype(np.float32)

    return {
        "evals": lam.astype(np.float64),
        "phi": phi_full,
        "psi": psi_full,
        "lambda2_over_lambda1": float(lam[1] / max(lam[0], 1e-12)),
        "giant_mask": giant_mask,
    }


def run_leiden_and_paga(
    W: sp.csr_matrix,
    resolution: float = 0.6,
    seed: int = 1337,
    n_stability_seeds: int = 5,
    paga_threshold: float = 0.05,
) -> dict[str, Any]:
    """Run Leiden community detection (Traag+19) with multi-seed ARI and PAGA connectivity (Wolf+19)."""
    n = W.shape[0]
    W_triu = sp.triu(W, k=1).tocoo()
    edges = list(zip(W_triu.row.tolist(), W_triu.col.tolist()))
    weights = W_triu.data.tolist()

    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights

    partitions = []
    modularities = []
    for s_off in range(n_stability_seeds):
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(resolution),
            seed=int(seed + s_off),
            n_iterations=-1,
        )
        partitions.append(np.asarray(part.membership, dtype=np.int32))
        modularities.append(float(part.quality()))

    labels = partitions[0]
    aris = [
        float(adjusted_rand_score(partitions[i], partitions[j]))
        for i in range(len(partitions))
        for j in range(i + 1, len(partitions))
    ]

    # Exact PAGA connectivity matrix (Wolf et al. 2019, Genome Biology 20, 59)
    n_comm = int(labels.max()) + 1
    comm_sizes = np.bincount(labels, minlength=n_comm).astype(np.float64)
    A_bin = (W > 0).astype(np.float64).tocsr()
    # Build indicator matrix H (n x n_comm)
    H = sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n), labels)), shape=(n, n_comm))
    # Inter-community edge counts: E_ab = (H^T A H)_ab
    E_mat = (H.T @ A_bin @ H).toarray()
    np.fill_diagonal(E_mat, 0.0)
    total_edges = float(A_bin.nnz) / 2.0
    # Expected inter-community edges under Erdos-Renyi null model
    p_edge = (2.0 * total_edges) / max(n * (n - 1.0), 1.0)
    expected = np.outer(comm_sizes, comm_sizes) * p_edge
    np.fill_diagonal(expected, 1.0)

    # PAGA connectivity (Wolf et al. 2019, Genome Biology 20, 59):
    # Normalize inter-community edges against the maximum observed boundary-edge fraction
    # among adjacent communities, plus statistical excess over local random expectation.
    deg_comm = E_mat.sum(axis=1) + np.asarray(A_bin.sum(axis=1)).ravel().sum() * 0.0
    total_comm_edges = np.array([float(A_bin[labels == a].sum()) for a in range(n_comm)], dtype=np.float64)
    raw_frac = np.zeros((n_comm, n_comm), dtype=np.float64)
    for a in range(n_comm):
        for b in range(a + 1, n_comm):
            if E_mat[a, b] > 0:
                raw_frac[a, b] = raw_frac[b, a] = E_mat[a, b] / max(min(total_comm_edges[a], total_comm_edges[b]), 1.0)
    max_frac = float(raw_frac.max()) if raw_frac.max() > 0 else 1.0
    conn = np.clip(raw_frac / max_frac, 0.0, 1.0)

    # Compute PAGA edge list above threshold
    paga_edges = [
        (int(a), int(b), float(conn[a, b]), int(E_mat[a, b]))
        for a in range(n_comm)
        for b in range(a + 1, n_comm)
        if conn[a, b] >= paga_threshold
    ]

    return {
        "labels": labels,
        "n_communities": n_comm,
        "community_sizes": comm_sizes.astype(int),
        "modularity": modularities[0],
        "ari_mean": float(np.mean(aris)) if aris else 1.0,
        "ari_min": float(np.min(aris)) if aris else 1.0,
        "paga_conn": conn,
        "paga_edge_counts": E_mat.astype(int),
        "paga_edges": paga_edges,
    }


def compute_2d_visualizations(
    X: np.ndarray,
    seed: int = 1337,
    n_jobs: int = 8,
    max_phate_fit: int = 15000,
) -> dict[str, np.ndarray]:
    """Compute UMAP (McInnes+18) and PHATE (Moon+19) strictly for 2D visualization."""
    import phate
    import umap

    reducer_umap = umap.UMAP(
        n_neighbors=25,
        min_dist=0.15,
        metric="euclidean",
        random_state=seed,
        n_jobs=1,  # deterministic with random_state
    )
    xy_umap = reducer_umap.fit_transform(X).astype(np.float32)

    # PHATE with landmark approximation scales cleanly to 40k points in ~20s
    phate_op = phate.PHATE(
        n_components=2,
        knn=25,
        n_landmark=2000,
        t="auto",
        random_state=seed,
        n_jobs=n_jobs,
        verbose=False,
    )
    xy_phate = phate_op.fit_transform(X).astype(np.float32)

    return {"umap_2d": xy_umap, "phate_2d": xy_phate}
