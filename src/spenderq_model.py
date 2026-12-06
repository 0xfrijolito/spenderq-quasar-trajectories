"""SpenderQ: Redshift-invariant spectrum autoencoder with iterative absorption masking.

Implements the Spender architecture (Melchior et al. 2023, AJ 166, 74; arXiv:2211.07890),
similarity & redshift-consistency invariance losses (Liang et al. 2023a, AJ 166, 75;
arXiv:2302.02496), and SpenderQ iterative absorption masking + 5-model deep ensemble
(Hahn et al. 2025, arXiv:2506.18986), adapted to DESI DR1 AGN spectra in 0.10 <= z <= 0.80.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import orthogonal_procrustes


class SpeculatorActivation(nn.Module):
    """Smooth learnable activation from Alsing et al. (2020) / Melchior et al. (2023)."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.beta = nn.Parameter(torch.ones(n_features))
        self.gamma = nn.Parameter(torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.gamma + (1.0 - self.gamma) * torch.sigmoid(self.beta * x)) * x


class SpenderEncoder(nn.Module):
    """Convolutional + attention-pooling encoder (Melchior et al. 2023, Section 2.1)."""

    def __init__(self, latent_dim: int = 10, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 128, kernel_size=5, padding=2)
        self.norm1 = nn.InstanceNorm1d(128, affine=True)
        self.act1 = nn.PReLU(128)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=5)

        self.conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.norm2 = nn.InstanceNorm1d(256, affine=True)
        self.act2 = nn.PReLU(256)
        self.pool2 = nn.MaxPool1d(kernel_size=11, stride=11)

        self.conv3 = nn.Conv1d(256, 512, kernel_size=21, padding=10)
        self.norm3 = nn.InstanceNorm1d(512, affine=True)
        self.act3 = nn.PReLU(512)

        self.mlp = nn.Sequential(
            nn.Linear(256, 128),
            nn.PReLU(128),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.PReLU(64),
            nn.Linear(64, latent_dim),
        )
        self.scale = 1.0 / math.sqrt(256.0)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # y: (B, L_obs)
        x = y.unsqueeze(1)
        x = self.pool1(self.act1(self.norm1(self.conv1(x))))
        x = self.pool2(self.act2(self.norm2(self.conv2(x))))
        x = self.act3(self.norm3(self.conv3(x)))  # (B, 512, L')
        h, k = torch.split(x, 256, dim=1)
        attn = torch.softmax(k * self.scale, dim=-1)
        pooled = torch.sum(h * attn, dim=-1)  # (B, 256)
        return self.mlp(pooled)


class SpenderDecoder(nn.Module):
    """Rest-frame spectrum generator with differentiable redshift resampling."""

    def __init__(
        self,
        wave_rest: np.ndarray,
        wave_obs: np.ndarray,
        latent_dim: int = 10,
        hidden: tuple[int, int, int] = (64, 256, 1024),
    ) -> None:
        super().__init__()
        n_rest = len(wave_rest)
        self.register_buffer("wave_rest", torch.as_tensor(wave_rest, dtype=torch.float32))
        self.register_buffer("wave_obs", torch.as_tensor(wave_obs, dtype=torch.float32))
        self.w_min = float(wave_rest[0])
        self.w_step = float(wave_rest[1] - wave_rest[0])
        self.n_rest = n_rest

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden[0]),
            SpeculatorActivation(hidden[0]),
            nn.Linear(hidden[0], hidden[1]),
            SpeculatorActivation(hidden[1]),
            nn.Linear(hidden[1], hidden[2]),
            SpeculatorActivation(hidden[2]),
            nn.Linear(hidden[2], n_rest),
        )

    def decode_rest(self, s: torch.Tensor) -> torch.Tensor:
        """Predict intrinsic rest-frame spectrum on wave_rest grid: (B, N_rest)."""
        return self.net(s)

    def rest_to_obs(self, f_rest: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable linear interpolation of rest-frame spectra to observed DESI grid."""
        # wave_query: (B, L_obs) = wave_obs / (1 + z)
        w_query = self.wave_obs.unsqueeze(0) / (1.0 + z.unsqueeze(1))
        pos = (w_query - self.w_min) / self.w_step
        in_bounds = (pos >= 0.0) & (pos <= float(self.n_rest - 2))
        pos_c = torch.clamp(pos, 0.0, float(self.n_rest - 2))
        idx0 = torch.clamp(pos_c.long(), 0, self.n_rest - 2)
        frac = pos_c - idx0.to(pos_c.dtype)
        f0 = torch.gather(f_rest, 1, idx0)
        f1 = torch.gather(f_rest, 1, idx0 + 1)
        f_obs = (1.0 - frac) * f0 + frac * f1
        return f_obs * in_bounds.to(f_obs.dtype), in_bounds

    def forward(self, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_rest = self.decode_rest(s)
        f_obs, in_bounds = self.rest_to_obs(f_rest, z)
        return f_obs, f_rest, in_bounds


class SpenderQ(nn.Module):
    """Full SpenderQ autoencoder (Melchior+23; Liang+23a; Hahn+25)."""

    def __init__(self, wave_rest: np.ndarray, wave_obs: np.ndarray, latent_dim: int = 10) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = SpenderEncoder(latent_dim=latent_dim)
        self.decoder = SpenderDecoder(wave_rest=wave_rest, wave_obs=wave_obs, latent_dim=latent_dim)

    def encode(self, y: torch.Tensor) -> torch.Tensor:
        return self.encoder(y)

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.encode(y)
        f_obs, f_rest, in_bounds = self.decoder(s, z)
        return s, f_obs, f_rest, in_bounds


def fidelity_loss(
    y: torch.Tensor,
    y_hat: torch.Tensor,
    w: torch.Tensor,
    in_bounds: torch.Tensor,
) -> torch.Tensor:
    """Inverse-variance weighted Huber-stabilized chi-squared fidelity loss."""
    eff_w = w * in_bounds.to(w.dtype)
    # Clip extreme ivar spikes (> 1e4) to prevent single-pixel gradient explosion
    eff_w = torch.clamp(eff_w, min=0.0, max=1e4)
    diff2 = eff_w * (y - y_hat).pow(2)
    # Soft-clamp per-pixel chi2 contribution at 2500 for robustness against cosmic rays/unmasked artifacts
    diff2 = 2500.0 * torch.tanh(diff2 / 2500.0)
    n_valid = torch.clamp((eff_w > 0).sum(dim=1), min=1.0)
    return 0.5 * (diff2.sum(dim=1) / n_valid).mean()


def similarity_loss(
    s: torch.Tensor,
    f_rest: torch.Tensor,
    overlap_slice: slice,
) -> torch.Tensor:
    """Locality-preserving similarity loss (Liang et al. 2023a, Eq. 6) on common rest-frame overlap."""
    # Subsample 64 pairs via random permutation for O(B) efficiency
    b = s.shape[0]
    if b < 4:
        return s.new_tensor(0.0)
    perm = torch.roll(torch.arange(b, device=s.device), shifts=1)
    # Latent distance normalized by latent_dim
    ds2 = (s - s[perm]).pow(2).mean(dim=1)
    # Spectral distance on common overlap [3275, 5455] A (detached target geometry)
    fr = f_rest[:, overlap_slice].detach()
    df2 = (fr - fr[perm]).pow(2).mean(dim=1)
    sim_s = torch.sigmoid(ds2)
    sim_f = torch.sigmoid(df2 / 0.25)
    return F.mse_loss(sim_s, sim_f)


def consistency_loss(
    model: SpenderQ,
    s: torch.Tensor,
    f_rest: torch.Tensor,
    z: torch.Tensor,
    noise_std: torch.Tensor | None = None,
    sub_batch: int = 64,
) -> torch.Tensor:
    """Scale-invariant redshift-consistency loss (Liang et al. 2023a, Eq. 7; Hahn et al. 2025).

    Re-redshifts a sub-batch of reconstructed rest-frame spectra to random redshifts z' drawn
    from the batch, re-encodes them, and minimizes variance-normalized MSE so the encoder
    cannot shrink latent norms to evade redshift invariance.
    """
    b = s.shape[0]
    if b < 4:
        return s.new_tensor(0.0)
    k = min(b, sub_batch)
    perm_z = torch.randperm(b, device=s.device)[:k]
    z_aug = z[perm_z]
    with torch.no_grad():
        y_aug, in_b = model.decoder.rest_to_obs(f_rest[:k].detach(), z_aug)
        if noise_std is not None:
            y_aug = y_aug + torch.randn_like(y_aug) * noise_std[:k].unsqueeze(1) * in_b.to(y_aug.dtype)
    s_aug = model.encode(y_aug)
    lat_var = s.detach().var(dim=0, unbiased=False).mean().clamp(min=1e-3)
    return F.mse_loss(s_aug, s[:k].detach()) / lat_var


@torch.no_grad()
def update_spenderq_absorption_mask(
    model: SpenderQ,
    flux_np: np.ndarray,
    ivar_base_np: np.ndarray,
    z_np: np.ndarray,
    sn_np: np.ndarray,
    wave_obs_np: np.ndarray,
    device: str,
    batch_size: int = 256,
    sigma_thresh: float = 3.0,
    rebin_min_aa: float = 4.0,
) -> tuple[np.ndarray, float]:
    """SpenderQ iterative absorption masking (Hahn et al. 2025, Section 2).

    Coarsely rebins observed and reconstructed spectra to delta_lambda = max(4 A, 8 / SNR),
    flags spectral regions where f_obs < f_hat - c * sigma (c = 3.0 redward of Ly-alpha),
    and returns updated inverse-variance weight array with newly masked pixels set to 0.
    """
    model.eval()
    n_spec, n_pix = flux_np.shape
    w_step = float(wave_obs_np[1] - wave_obs_np[0])
    ivar_new = ivar_base_np.copy()
    newly_masked = 0
    total_valid = int((ivar_base_np > 0).sum())

    for s in range(0, n_spec, batch_size):
        e = min(s + batch_size, n_spec)
        yb = torch.from_numpy(flux_np[s:e]).to(device, non_blocking=True)
        zb = torch.from_numpy(z_np[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            _, yhat, _, in_b = model(yb, zb)
        yhat_np = yhat.float().cpu().numpy()
        inb_np = in_b.cpu().numpy()

        for j in range(e - s):
            idx = s + j
            iv = ivar_base_np[idx]
            valid = (iv > 0.0) & inb_np[j]
            if valid.sum() < 50:
                continue
            fl = flux_np[idx]
            yh = yhat_np[j]
            # Coarse rebin width per Hahn et al. (2025): max(4 A, 8/SNR) in rest frame -> obs pixels
            dlam_rest = max(rebin_min_aa, 8.0 / max(float(sn_np[idx]), 1.0))
            bin_px = max(5, int(round(dlam_rest * (1.0 + float(z_np[idx])) / w_step)))
            n_bins = n_pix // bin_px
            if n_bins < 5:
                continue
            lim = n_bins * bin_px
            v_mat = valid[:lim].reshape(n_bins, bin_px)
            w_mat = np.where(v_mat, iv[:lim].reshape(n_bins, bin_px), 0.0)
            w_sum = w_mat.sum(axis=1)
            ok_bin = w_sum > 0
            # Weighted coarse average of flux and reconstruction
            f_bar = np.zeros(n_bins, dtype=np.float64)
            yh_bar = np.zeros(n_bins, dtype=np.float64)
            sig_bar = np.full(n_bins, np.inf, dtype=np.float64)
            f_bar[ok_bin] = (w_mat[ok_bin] * fl[:lim].reshape(n_bins, bin_px)[ok_bin]).sum(axis=1) / w_sum[ok_bin]
            yh_bar[ok_bin] = (w_mat[ok_bin] * yh[:lim].reshape(n_bins, bin_px)[ok_bin]).sum(axis=1) / w_sum[ok_bin]
            sig_bar[ok_bin] = 1.0 / np.sqrt(w_sum[ok_bin])
            # Absorption flag: observed flux lies significantly BELOW reconstruction
            abs_bin = ok_bin & (f_bar < (yh_bar - sigma_thresh * sig_bar))
            if abs_bin.any():
                px_mask = np.repeat(abs_bin, bin_px)
                newly_masked += int((ivar_new[idx, :lim][px_mask] > 0).sum())
                ivar_new[idx, :lim][px_mask] = 0.0

    frac_masked = newly_masked / max(total_valid, 1)
    return ivar_new, frac_masked


@dataclass
class TrainHistory:
    seed: int
    iter_val_losses: list[float]
    iter_mask_fracs: list[float]
    final_val_loss: float


def train_single_spenderq(
    flux_np: np.ndarray,
    ivar_np: np.ndarray,
    z_np: np.ndarray,
    sn_np: np.ndarray,
    split_np: np.ndarray,
    wave_obs_np: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    device: str,
    save_path: Path | None = None,
    verbose: bool = True,
) -> tuple[SpenderQ, TrainHistory]:
    """Train one SpenderQ ensemble member with 4-iteration absorption masking on GPU/CPU."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    sq_cfg = cfg["spenderq"]
    latent_dim = int(sq_cfg["latent_dim"])
    w_min = float(sq_cfg["rest_wave_min_aa"])
    w_max = float(sq_cfg["rest_wave_max_aa"])
    w_step = float(sq_cfg["rest_wave_step_aa"])
    wave_rest = np.arange(w_min, w_max + 0.5 * w_step, w_step, dtype=np.float32)

    ov_lo = int(round((float(cfg["selection"]["overlap_rest_min_aa"]) - w_min) / w_step))
    ov_hi = int(round((float(cfg["selection"]["overlap_rest_max_aa"]) - w_min) / w_step))
    overlap_slice = slice(max(0, ov_lo), min(len(wave_rest), ov_hi))

    model = SpenderQ(wave_rest=wave_rest, wave_obs=wave_obs_np, latent_dim=latent_dim).to(device)
    batch_size = int(cfg["hardware"]["batch_size"])
    use_amp = bool(cfg["hardware"].get("mixed_precision", True)) and device.startswith("cuda")
    w_sim = float(sq_cfg["loss_weight_sim"])
    w_cons = float(sq_cfg["loss_weight_cons"])
    n_iters = int(sq_cfg["n_mask_iterations"])
    ep_sched = sq_cfg.get("epochs_per_iter", [int(sq_cfg["max_epochs_per_iter"])] * n_iters)
    lr = float(sq_cfg["lr"])

    idx_tr = np.nonzero(split_np == 0)[0]
    idx_va = np.nonzero(split_np == 1)[0]
    ivar_curr = ivar_np.copy()

    iter_val_losses: list[float] = []
    iter_mask_fracs: list[float] = []
    rng = np.random.default_rng(seed)

    for it in range(n_iters):
        n_ep_it = int(ep_sched[it]) if it < len(ep_sched) else int(ep_sched[-1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr * (0.7 ** it), weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_ep_it, eta_min=1e-5)

        best_val = float("inf")
        best_state = None
        patience = 0

        for ep in range(n_ep_it):
            model.train()
            perm = rng.permutation(idx_tr)
            for s in range(0, len(perm), batch_size):
                b_idx = perm[s : s + batch_size]
                if len(b_idx) < 8:
                    continue
                yb = torch.from_numpy(flux_np[b_idx]).to(device, non_blocking=True)
                wb = torch.from_numpy(ivar_curr[b_idx]).to(device, non_blocking=True)
                zb = torch.from_numpy(z_np[b_idx]).to(device, non_blocking=True)
                noise_b = torch.from_numpy(1.0 / np.clip(sn_np[b_idx], 3.0, 100.0)).to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    lat, yhat, f_rest, in_b = model(yb, zb)
                    l_fid = fidelity_loss(yb, yhat, wb, in_b)
                    l_sim = similarity_loss(lat, f_rest, overlap_slice) if w_sim > 0 else lat.new_tensor(0.0)
                    l_cons = consistency_loss(model, lat, f_rest, zb, noise_b) if w_cons > 0 else lat.new_tensor(0.0)
                    loss = l_fid + w_sim * l_sim + w_cons * l_cons

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            # Validation fidelity loss
            model.eval()
            val_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for s in range(0, len(idx_va), batch_size):
                    b_idx = idx_va[s : s + batch_size]
                    yb = torch.from_numpy(flux_np[b_idx]).to(device, non_blocking=True)
                    wb = torch.from_numpy(ivar_curr[b_idx]).to(device, non_blocking=True)
                    zb = torch.from_numpy(z_np[b_idx]).to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        _, yhat, _, in_b = model(yb, zb)
                        lv = fidelity_loss(yb, yhat, wb, in_b).item()
                    val_sum += lv * len(b_idx)
                    val_n += len(b_idx)
            val_loss = val_sum / max(val_n, 1)
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 6:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        iter_val_losses.append(float(best_val))

        # Iterative SpenderQ absorption masking for next iteration
        if it < n_iters - 1:
            ivar_curr, f_mask = update_spenderq_absorption_mask(
                model,
                flux_np,
                ivar_np,
                z_np,
                sn_np,
                wave_obs_np,
                device=device,
                batch_size=batch_size,
                sigma_thresh=float(sq_cfg["mask_sigma_redward_lya"]),
                rebin_min_aa=float(sq_cfg["rebin_min_aa"]),
            )
            iter_mask_fracs.append(float(f_mask))
        else:
            iter_mask_fracs.append(iter_mask_fracs[-1] if iter_mask_fracs else 0.0)

        if verbose:
            print(
                f"  [SpenderQ seed={seed}] iter {it+1}/{n_iters} | val_fid={best_val:.4f} | masked_abs={100*iter_mask_fracs[-1]:.2f}%",
                flush=True,
            )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "wave_rest": wave_rest,
                "wave_obs": wave_obs_np.astype(np.float32),
                "latent_dim": latent_dim,
                "seed": seed,
                "iter_val_losses": iter_val_losses,
                "iter_mask_fracs": iter_mask_fracs,
            },
            save_path,
        )

    del ivar_curr
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return model, TrainHistory(seed=seed, iter_val_losses=iter_val_losses, iter_mask_fracs=iter_mask_fracs, final_val_loss=iter_val_losses[-1])


@torch.no_grad()
def encode_and_evaluate(
    model: SpenderQ,
    flux_np: np.ndarray,
    ivar_np: np.ndarray,
    z_np: np.ndarray,
    wave_obs_np: np.ndarray,
    ov_min: float,
    ov_max: float,
    device: str,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Encode spectra to latent vectors and compute per-object reconstruction metrics."""
    model.eval()
    n = len(flux_np)
    use_amp = device.startswith("cuda")
    latents = np.zeros((n, model.latent_dim), dtype=np.float32)
    chi2_red = np.zeros(n, dtype=np.float32)
    rel_err_med = np.zeros(n, dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        yb = torch.from_numpy(flux_np[s:e]).to(device, non_blocking=True)
        zb = torch.from_numpy(z_np[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            lat, yhat, _, in_b = model(yb, zb)
        latents[s:e] = lat.float().cpu().numpy()
        yh_np = yhat.float().cpu().numpy()
        inb_np = in_b.cpu().numpy()
        fl_np = flux_np[s:e]
        iv_np = ivar_np[s:e]

        for j in range(e - s):
            w_r = wave_obs_np / (1.0 + float(z_np[s + j]))
            m = (iv_np[j] > 0.0) & inb_np[j] & (w_r >= ov_min) & (w_r <= ov_max)
            if m.sum() > 20:
                res = fl_np[j, m] - yh_np[j, m]
                chi2_red[s + j] = float(np.median(iv_np[j, m] * (res ** 2)) / 0.4549364)  # robust median chi2
                # Smoothed continuum relative residual (15-pixel boxcar ~12 A to suppress pixel photon noise)
                k = 15
                if m.sum() >= k:
                    ker = np.ones(k) / k
                    f_sm = np.convolve(fl_np[j, m], ker, mode="valid")
                    yh_sm = np.convolve(yh_np[j, m], ker, mode="valid")
                    pos = np.abs(f_sm) > 0.1
                    if pos.any():
                        rel_err_med[s + j] = float(np.median(np.abs(yh_sm[pos] - f_sm[pos]) / np.abs(f_sm[pos])))
    return {"latents": latents, "chi2_red": chi2_red, "rel_err_med": rel_err_med}


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (Kornblith et al. 2019) between two latent matrices."""
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    num = float(np.sum(xty * xty))
    den = math.sqrt(float(np.sum(xtx * xtx)) * float(np.sum(yty * yty)))
    return num / max(den, 1e-12)


def align_ensemble_latents(member_latents: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Standardize and Procrustes-align ensemble latent spaces to member 0; return mean, std, pairwise CKAs."""
    normed = []
    for z_mat in member_latents:
        mu = z_mat.mean(axis=0, keepdims=True)
        sd = np.where(z_mat.std(axis=0, keepdims=True) > 1e-8, z_mat.std(axis=0, keepdims=True), 1.0)
        normed.append(((z_mat - mu) / sd).astype(np.float64))

    ref = normed[0]
    aligned = [ref]
    ckas = []
    for k in range(1, len(normed)):
        r_mat, _ = orthogonal_procrustes(normed[k], ref)
        al = normed[k] @ r_mat
        aligned.append(al)
        ckas.append(linear_cka(ref, al))

    stack = np.stack(aligned, axis=0)  # (M, N, D)
    mean_lat = stack.mean(axis=0).astype(np.float32)
    std_lat = stack.std(axis=0).astype(np.float32)
    return mean_lat, std_lat, ckas
