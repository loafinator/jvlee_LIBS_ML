from __future__ import annotations

"""
jvlee_LIBS_ML > utils > plotting.py

Function definitions for plotting prediction evaluation plots.
"""

print('plotting.py loading...')

# region Imports
import gc
import sys
import torch

# region as
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# endregion

# region from
from typing import Optional, Tuple, Dict, Any
from matplotlib.animation import FuncAnimation
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setup import add_project_root_to_path
add_project_root_to_path(parent_generation=1)

from utils import (
    get_worker_logger,
    log,
    logging,
    get_h5_ds,
    check_h5_compositions
)
# endregion
# endregion

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Montserrat", "Arial", "Helvetica", "DejaVu Sans"],
    "font.weight": "medium",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "mathtext.fontset": "dejavusans",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def analyze_and_plot_peaks(file_path_or_data, threshold=65535, output_path='ms9_peak_histogram.png', delimiter=None):
    """
    Computes per-row max peaks and saves linear and log-scale histograms to a file.
    """
    # Load data
    if isinstance(file_path_or_data, str):
        if file_path_or_data.endswith('.npy'):
            data = np.load(file_path_or_data)
        else:
            df = pd.read_csv(file_path_or_data, delimiter=delimiter, engine='python')
            data = df.select_dtypes(include=[np.number]).values
    elif isinstance(file_path_or_data, pd.DataFrame):
        data = file_path_or_data.select_dtypes(include=[np.number]).values
    else:
        data = np.asarray(file_path_or_data)

    # 1. Compute per-row peak
    row_peaks = np.max(data, axis=1)

    # 2. Print Summary Statistics
    total_rows = len(row_peaks)
    above_thresh = np.sum(row_peaks > threshold)
    pct_above = (above_thresh / total_rows) * 100

    print("=" * 40)
    print("      PER-ROW PEAK DIAGNOSTIC")
    print("=" * 40)
    print(f"Total Rows:               {total_rows}")
    print(f"Rows > {threshold:,}:        {above_thresh} ({pct_above:.2f}%)")
    print(f"Min Peak Value:           {np.min(row_peaks):,.2f}")
    print(f"Median Peak Value:        {np.median(row_peaks):,.2f}")
    print(f"Max Peak Value:           {np.max(row_peaks):,.2f}")
    print("=" * 40)

    # 3. Generate Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Linear Scale Histogram
    axes[0].hist(row_peaks, bins=50, color='#2b5c8f', edgecolor='black', alpha=0.75)
    axes[0].axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold ({threshold:,})')
    axes[0].set_title('Per-Row Peak Histogram (Linear Scale)')
    axes[0].set_xlabel('Max Peak Intensity per Row')
    axes[0].set_ylabel('Row Count')
    axes[0].legend()
    axes[0].grid(True, linestyle=':', alpha=0.6)

    # Plot 2: Log X-Scale Histogram
    positive_peaks = row_peaks[row_peaks > 0]
    if len(positive_peaks) > 0:
        log_bins = np.logspace(np.log10(positive_peaks.min()), np.log10(positive_peaks.max()), 50)
        axes[1].hist(positive_peaks, bins=log_bins, color='#d95f02', edgecolor='black', alpha=0.75)
        axes[1].set_xscale('log')
        axes[1].axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold ({threshold:,})')
        axes[1].set_title('Per-Row Peak Histogram (Log X-Scale)')
        axes[1].set_xlabel('Max Peak Intensity per Row (Log Scale)')
        axes[1].set_ylabel('Row Count')
        axes[1].legend()
        axes[1].grid(True, linestyle=':', alpha=0.6)

    # Save image and close memory buffer
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {output_path}")

# --- Usage ---
# analyze_and_plot_peaks('path_to_ms9_file.csv', output_path='ms9_histogram.png')


def animate_training(history, max_epochs, plot_animation=True):
    if not plot_animation:
        return None, None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Progress')
    ax.set_xlim(0, max_epochs + 1)
    ax.set_ylim(0, max(history['train_losses'] or [1]) * 1.1)

    train_line, = ax.plot([], [], 'b-', label='Train Loss')
    val_line = None
    if history.get('val_losses'):
        val_line, = ax.plot([], [], 'r-', label='Val Loss')
    ax.legend()
    ax.grid(True)

    def update(frame):
        train_line.set_data(range(1, frame + 2), history['train_losses'][:frame + 1])
        if val_line:
            val_line.set_data(range(1, frame + 2), history['val_losses'][:frame + 1])
        ax.relim()
        ax.autoscale_view()
        return (train_line, val_line) if val_line else (train_line,)

    ani = FuncAnimation(
        fig=fig,
        func=update,
        frames=max_epochs,
        interval=500,
        repeat=False,
        blit=True,
        cache_frame_data=False
    )

    plt.show(block=False)  # non-blocking


def r2_calcs(
        y_true,
        y_pred
):
    active_cols = [j for j in range(y_true.shape[1]) if np.var(y_true[:, j]) > 1e-6]
    if not active_cols:
        return 0.0
    
    # multioutput='raw_values' calculates R^2 per element column
    r2_per_elem = r2_score(y_true[:, active_cols], y_pred[:, active_cols], multioutput='raw_values')
    return float(np.mean(r2_per_elem))


def evaluate_and_plot_kfold(
    h5_path: str | Path,
    master_table_path: str | Path,
    model_prefix: str | Path,
    split_path: str | Path,
    model_cls: Any,
    scaler_cls: Any,
    dataset_cls: Any,
    load_data_fn: Any,
    num_folds: int = 5,
    batch_size: int = 128,
    output_dir: str | Path = "plots/oof",
    log_path: str | Path | None = None,
    device: str = "cuda",
    model_tag: str = "oof_eval",
    max_wt_percent: float = 12.0,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if log_path is None:
        log_path = Path("/lustre/home/leejv2/git_repos/jvlee_LIBS_ML/LIBS/logs/p3vae_logs/default.txt").resolve()
    logger = get_worker_logger(Path(log_path).stem)

    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")
    log(logger=logger, msg=f"Running Out-Of-Fold (OOF) Validation Evaluation on: {device_obj}")

    # 1. Load Data & Fold Splits
    data = load_data_fn(str(h5_path))
    splits = np.load(split_path)
    cv_idx = splits["cv_idx"]
    cv_fold_id = splits["cv_fold_id"]

    wl_grid = torch.from_numpy(data["wavelengths"]).to(device_obj)
    target_names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in data["names"]]

    input_dim = data["y"].shape[-1]
    n_elements = data["X"].shape[-1]
    N_cv = len(cv_idx)

    # Allocators for Out-Of-Fold predictions across all CV samples
    oof_pred_conc = np.zeros((N_cv, n_elements), dtype=np.float32)
    oof_recon_spec = np.zeros((N_cv, input_dim), dtype=np.float32)
    oof_phys_spec = np.zeros((N_cv, input_dim), dtype=np.float32)
    oof_res_spec = np.zeros((N_cv, input_dim), dtype=np.float32)

    evaluated_mask = np.zeros(N_cv, dtype=bool)

    # 2. Predict on each fold's designated validation set
    for k in range(num_folds):
        ckpt_path = Path(f"{model_prefix}_fold{k}.pt")
        if not ckpt_path.exists():
            log(logger=logger, msg=f"⚠️ Warning: Checkpoint for fold {k} not found ({ckpt_path.name}). Skipping fold.")
            continue

        # Get relative validation indices within the cv_idx pool
        val_mask_k = (cv_fold_id == k)
        val_sub_idx = np.where(val_mask_k)[0]
        val_global_idx = cv_idx[val_sub_idx]

        log(logger=logger, msg=f"Running Fold {k} validation inference ({len(val_global_idx)} samples)...")
        checkpoint = torch.load(ckpt_path, map_location=device_obj)

        model = model_cls(
            input_dim=input_dim,
            n_elements=n_elements,
            wl_grid=wl_grid,
            master_table_path=master_table_path,
            n_broadening=1,
        ).to(device_obj)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        model.eval()

        scaler = scaler_cls()
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

        # Transform validation spectra for Fold k using Fold k's fitted scaler
        val_spectra_scaled = scaler.transform(data["y"][val_global_idx])
        val_ds = dataset_cls(
            val_spectra_scaled, 
            data["X"][val_global_idx], 
            data["is_synth"][val_global_idx], 
            np.arange(len(val_global_idx))
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        fold_c, fold_r, fold_p, fold_res = [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                spectra = batch["spectrum"].to(device_obj)
                out = model(spectra)
                
                fold_c.append(out["concentrations"].cpu().numpy())
                fold_r.append(scaler.inverse_transform(out["reconstructed_spectrum"].cpu().numpy()))
                fold_p.append(scaler.inverse_transform(out["ideal_physics_spectrum"].cpu().numpy()))
                fold_res.append(scaler.inverse_transform(out["matrix_residual"].cpu().numpy()))

        # Assign predictions to OOF arrays at the specific validation indices
        oof_pred_conc[val_sub_idx] = np.concatenate(fold_c, axis=0)
        oof_recon_spec[val_sub_idx] = np.concatenate(fold_r, axis=0)
        oof_phys_spec[val_sub_idx] = np.concatenate(fold_p, axis=0)
        oof_res_spec[val_sub_idx] = np.concatenate(fold_res, axis=0)
        evaluated_mask[val_sub_idx] = True

        del model, checkpoint, fold_c, fold_r, fold_p, fold_res, val_spectra_scaled, val_loader
        gc.collect()
        if device_obj.type == 'cuda':
            torch.cuda.empty_cache()

    if not np.any(evaluated_mask):
        raise RuntimeError("No valid model checkpoints were evaluated!")

    # 3. Unscale Concentrations (Convert 0.0 - 1.0 back to physical wt%)
    true_conc_wt = np.asarray(data["X"][cv_idx][evaluated_mask]) * max_wt_percent
    pred_conc_wt = oof_pred_conc[evaluated_mask] * max_wt_percent

    true_spectra = np.asarray(data["y"][cv_idx][evaluated_mask])
    wl = data["wavelengths"]

    log(logger=logger, msg=f"Successfully generated OOF predictions for {np.sum(evaluated_mask)} CV samples.")

    # =========================================================================
    # PLOT 1: Concentration Parity Grid (Pred vs True wt%)
    # =========================================================================
    active_elem_idx = [j for j in range(n_elements) if true_conc_wt[:, j].max() > 1e-5]
    n_active = len(active_elem_idx)
    cols = 4
    rows = int(np.ceil(n_active / cols)) if n_active > 0 else 1

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.8, rows * 3.4))
    axes_flat = np.atleast_1d(axes).flatten()

    for idx_plot, j in enumerate(active_elem_idx):
        ax = axes_flat[idx_plot]
        name = target_names[j]
        y_true = true_conc_wt[:, j]
        y_pred = pred_conc_wt[:, j]

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2) + 1e-8
        r2 = 1.0 - (ss_res / ss_tot)
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

        ax.scatter(y_true, y_pred, alpha=0.35, s=10, color="#1f77b4", edgecolors="none")
        max_v = max(np.max(y_true), np.max(y_pred))
        min_v = min(np.min(y_true), np.min(y_pred))
        ax.plot([min_v, max_v], [min_v, max_v], "k--", alpha=0.7, lw=1)
        ax.set_title(f"{name}\nPooled OOF $R^2$: {r2:.3f} | RMSE: {rmse:.3f} wt% | MAE: {mae:.3f} wt%", fontsize=9, fontweight="bold")
        ax.set_xlabel("True wt%", fontsize=8)
        ax.set_ylabel("Pred wt%", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.6)

    for idx_plot in range(n_active, len(axes_flat)):
        fig.delaxes(axes_flat[idx_plot])

    plt.tight_layout()
    parity_path = output_dir / f"{model_tag}_oof_concentration_parity_grid.png"
    plt.savefig(parity_path, dpi=300)
    plt.close()
    log(logger=logger, msg=f"Saved OOF Concentration Parity Plot to: {parity_path}")

    # =========================================================================
    # PLOT 2: Spectral Reconstruction & Physics Breakdown Overlay
    # =========================================================================
    sample_idx = np.random.randint(0, len(true_spectra))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(wl, true_spectra[sample_idx], label="Measured Spectrum", color="black", alpha=0.7, lw=1)
    ax1.plot(wl, oof_recon_spec[sample_idx], label="OOF Model Reconstruction", color="crimson", alpha=0.8, lw=1)
    ax1.set_ylabel("Intensity (a.u.)", fontsize=10)
    ax1.set_title(f"OOF Validation Sample #{sample_idx} - Spectral Reconstruction", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(wl, oof_phys_spec[sample_idx], label="OOF Physics Component (NIST Lines)", color="forestgreen", lw=1)
    ax2.plot(wl, oof_res_spec[sample_idx], label="OOF Matrix Residual Component", color="orange", lw=1)
    ax2.set_xlabel("Wavelength (nm)", fontsize=10)
    ax2.set_ylabel("Intensity (a.u.)", fontsize=10)
    ax2.set_title("P3VAE Decoded Physics vs. Residual Breakdown", fontsize=11)
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    spec_path = output_dir / f"{model_tag}_oof_sample_{sample_idx}_spectral_breakdown.png"
    plt.savefig(spec_path, dpi=300)
    plt.close()
    log(logger=logger, msg=f"Saved OOF Spectral Breakdown Plot to: {spec_path}")

    # =========================================================================
    # STRATIFIED DIAGNOSTICS: Non-Zero vs. Zero Background Performance
    # =========================================================================
    print("\n====================================================================================================")
    print(f" Pooled Out-Of-Fold (OOF) Performance Across {num_folds} Folds ({np.sum(evaluated_mask)} Shots)")
    print("====================================================================================================")
    eps = 0.001
    HOST_ELEMENTS = {'Li', 'K', 'Cl'}

    for j in active_elem_idx:
        name = target_names[j]
        if name in HOST_ELEMENTS:
            continue

        y_true = true_conc_wt[:, j]
        y_pred = pred_conc_wt[:, j]

        mae_all = np.mean(np.abs(y_true - y_pred))
        rmse_all = np.sqrt(np.mean((y_true - y_pred) ** 2))
        r2_all = r2_score(y_true, y_pred)

        mask_nz = y_true > eps
        mask_z = y_true <= eps

        if np.sum(mask_nz) > 0:
            y_true_nz = y_true[mask_nz]
            y_pred_nz = y_pred[mask_nz]
            r2_nz = r2_score(y_true_nz, y_pred_nz)
            rmse_nz = np.sqrt(mean_squared_error(y_true_nz, y_pred_nz))
            mae_nz = np.mean(np.abs(y_true_nz - y_pred_nz))
            n_nz = np.sum(mask_nz)
        else:
            r2_nz, rmse_nz, mae_nz, n_nz = 0.0, 0.0, 0.0, 0

        if np.sum(mask_z) > 0:
            y_pred_z = y_pred[mask_z]
            tnr = np.mean(y_pred_z <= eps)
            fpr = np.mean(y_pred_z > eps)
        else:
            tnr, fpr = 1.0, 0.0

        print(
            f"Element {name:<5} | Pooled R^2: {r2_all:7.3f} | "
            f"Non-Zero R^2: {r2_nz:7.3f} (RMSE: {rmse_nz:.4f}, n={n_nz}) | "
            f"Zero Specificity (TNR): {tnr * 100:5.1f}% | FPR: {fpr * 100:4.1f}%"
        )
    print("====================================================================================================\n")


def plot_residual_history(
        history: Dict[str, Any],
        save_path: Optional[str] = None,
        show: bool = True
) -> None:
    means = history.get('val_residuals_mean')
    stds = history.get('val_residuals_std')
    if not means:
        print("No residual history to plot.")
        return
    
    epochs = range(1, len(means) + 1)
    means = np.array(means)
    stds = np.array(stds)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(epochs, means, 'k-o', linewidth=1.5, label='Mean residual (pred − true)')
    ax.fill_between(epochs, means - stds, means + stds, alpha=0.25, color='steelblue', label='±1 std')
    ax.axhline(0, color='red', linewidth=1, linestyle='--', label='Zero bias')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Residual (scaled units)')
    ax.set_title('Per-Epoch Validation Residual — Mean ± 1 Std')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
 
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Residual history plot saved to {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_predicted_vs_actual(
        wavelengths:    np.ndarray,
        y_actual_raw:   np.ndarray,
        y_predicted:    np.ndarray,
        sample_indices: list,
        sample_labels:  Optional[list] = None,
        save_path:      Optional[str]  = None,
        show:           bool = True,
        ncols:          int  = 2,
) -> None:
    n      = len(sample_indices)
    nrows  = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows), squeeze=False)
    fig.suptitle('Predicted vs Actual Spectra (physical units)', fontsize=13, y=1.01)
 
    for plot_idx, sample_idx in enumerate(sample_indices):
        row, col = divmod(plot_idx, ncols)
        ax       = axes[row][col]
 
        actual    = y_actual_raw[sample_idx]
        predicted = y_predicted[plot_idx]
 
        label = sample_labels[plot_idx] if sample_labels else f'Sample {sample_idx}'
 
        ax.plot(wavelengths, actual,    color='steelblue', linewidth=1.0,
                alpha=0.85, label='Actual')
        ax.plot(wavelengths, predicted, color='tomato',    linewidth=1.0,
                alpha=0.85, linestyle='--', label='Predicted')
 
        ax_res = ax.twinx()
        ax_res.fill_between(wavelengths, predicted - actual, 0,
                            alpha=0.15, color='purple', label='Residual')
        ax_res.set_ylabel('Residual', color='purple', fontsize=8)
        ax_res.tick_params(axis='y', labelcolor='purple', labelsize=7)
        ax_res.axhline(0, color='purple', linewidth=0.5, linestyle=':')
 
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Wavelength')
        ax.set_ylabel('Intensity')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
 
    for empty_idx in range(n, nrows * ncols):
        row, col = divmod(empty_idx, ncols)
        axes[row][col].set_visible(False)
 
    plt.tight_layout()
 
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Spectral overlay plot saved to {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_peak_error_heatmap(
        wavelengths:  np.ndarray,
        y_actual_raw: np.ndarray,
        y_predicted:  np.ndarray,
        sample_labels: Optional[list] = None,
        save_path:    Optional[str]  = None,
        show:         bool = True,
) -> None:
    n          = len(y_predicted)
    rel_errors = np.zeros((n, len(wavelengths)), dtype=np.float32)
    for i in range(n):
        denom            = np.maximum(y_actual_raw[i].max(), 1e-6)
        rel_errors[i]    = (y_actual_raw[i] - y_predicted[i]) / denom
 
    fig, ax = plt.subplots(figsize=(14, max(3, 0.5 * n)))
    im = ax.imshow(rel_errors, aspect='auto', cmap='RdBu_r',
                   vmin=-1, vmax=1,
                   extent=(float(wavelengths[0]), float(wavelengths[-1]), float(n - 0.5), float(-0.5)))
 
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label('(actual - pred) / max(actual)')
 
    ax.set_xlabel('Wavelength')
    ax.set_ylabel('Sample')
    ax.set_title('Relative Prediction Error Heatmap')
 
    if sample_labels:
        ax.set_yticks(range(n))
        ax.set_yticklabels(sample_labels, fontsize=8)
 
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Heatmap saved to {save_path}")
    if show:
        plt.show()
    plt.close(fig)

def _load_metrics_from_npz(npz_path):
    """Extract or compute forward (4 elements) and reverse (6 spectra) R2 and RMSE."""
    data = np.load(Path(npz_path).resolve(), allow_pickle=True)
    keys = set(data.files)
    out = {}

    # Option A: Pre-computed metric arrays stored directly in the .npz
    if {"fwd_r2", "fwd_rmse"}.issubset(keys):
        out["fwd_r2"] = np.asarray(data["fwd_r2"], dtype=float)[:4]
        out["fwd_rmse"] = np.asarray(data["fwd_rmse"], dtype=float)[:4]
    # Option B: Out-of-fold concentration predictions (N, >=4)
    elif {"y_true_cv", "y_pred_cv"}.issubset(keys) or {"y_true", "y_pred"}.issubset(keys):
        yt_key = "y_true_cv" if "y_true_cv" in keys else "y_true"
        yp_key = "y_pred_cv" if "y_pred_cv" in keys else "y_pred"
        y_true = np.asarray(data[yt_key], dtype=float)[:, :4]
        y_pred = np.asarray(data[yp_key], dtype=float)[:, :4]

        ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
        ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2, axis=0)
        out["fwd_r2"] = 1.0 - (ss_res / np.maximum(ss_tot, 1e-12))
        out["fwd_rmse"] = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))

    # Option A (Reverse): Pre-computed metric arrays
    if {"rev_r2", "rev_rmse"}.issubset(keys):
        out["rev_r2"] = np.asarray(data["rev_r2"], dtype=float)[:6]
        out["rev_rmse_e3"] = np.asarray(data["rev_rmse"], dtype=float)[:6] * 1e3
    # Option B (Reverse): 6 representative test spectra (6, 10000)
    elif {"x_true_plot_cv", "x_pred_plot_cv"}.issubset(keys) or {"x_true_plot", "x_pred_plot"}.issubset(keys):
        xt_key = "x_true_plot_cv" if "x_true_plot_cv" in keys else "x_true_plot"
        xp_key = "x_pred_plot_cv" if "x_pred_plot_cv" in keys else "x_pred_plot"
        x_true = np.asarray(data[xt_key], dtype=float)[:6]
        x_pred = np.asarray(data[xp_key], dtype=float)[:6]

        ss_res_x = np.sum((x_true - x_pred) ** 2, axis=1)
        ss_tot_x = np.sum((x_true - np.mean(x_true, axis=1, keepdims=True)) ** 2, axis=1)
        out["rev_r2"] = 1.0 - (ss_res_x / np.maximum(ss_tot_x, 1e-12))
        out["rev_rmse_e3"] = np.sqrt(np.mean((x_true - x_pred) ** 2, axis=1)) * 1e3

    return out

def r2_rmse_2x2(
        input_npz,
        pls_npz=None,
        cnn_npz=None,
        mlp_npz=None,
        out_dir=None,
):
    input_npz = Path(input_npz).resolve()
    save_dir = Path(out_dir).resolve() if out_dir is not None else input_npz.parent
    save_dir.mkdir(parents=True, exist_ok=True)

    # =============================================================================
    # 1. Load Metrics from .npz (with Table 2 Baselines as Defaults for PLS/CNN/MLP)
    # =============================================================================
    fwd_labels = ["Ce", "Gd", "Sm", "U"]
    rev_labels = ["Ce", "Gd", "Sm", "U", "Complex", "Trace"]

    fwd_r2 = {
        "PLS":    np.array([0.838,  0.294, -0.104, 0.328]),
        "ConvNN": np.array([0.961,  0.562,  0.029, 0.551]),  # 1D CNN
    }
    fwd_rmse = {
        "PLS":    np.array([0.451, 0.689, 0.578, 0.686]),
        "ConvNN": np.array([0.222, 0.543, 0.542, 0.561]),     # 1D CNN
    }
    rev_r2 = {
        "PLS":    np.array([0.703, 0.201,  0.227,  0.075, 0.669, 0.877]),
        "ConvNN": np.array([0.760, 0.591, -4.211, -0.365, 0.973, 0.971]),  # MLP
    }
    rev_rmse_e3 = {
        "PLS":    np.array([5.31, 8.78,  5.83,  9.51, 5.74, 3.48]),
        "ConvNN": np.array([4.41, 6.28, 22.20, 11.60, 1.65, 1.70]),        # MLP (x10^-3)
    }

    # Optional baseline overrides from .npz caches
    if pls_npz is not None:
        pls_m = _load_metrics_from_npz(pls_npz)
        if "fwd_r2" in pls_m:
            fwd_r2["PLS"], fwd_rmse["PLS"] = pls_m["fwd_r2"], pls_m["fwd_rmse"]
        if "rev_r2" in pls_m:
            rev_r2["PLS"], rev_rmse_e3["PLS"] = pls_m["rev_r2"], pls_m["rev_rmse_e3"]

    if cnn_npz is not None:
        cnn_m = _load_metrics_from_npz(cnn_npz)
        if "fwd_r2" in cnn_m:
            fwd_r2["ConvNN"], fwd_rmse["ConvNN"] = cnn_m["fwd_r2"], cnn_m["fwd_rmse"]

    if mlp_npz is not None:
        mlp_m = _load_metrics_from_npz(mlp_npz)
        if "rev_r2" in mlp_m:
            rev_r2["ConvNN"], rev_rmse_e3["ConvNN"] = mlp_m["rev_r2"], mlp_m["rev_rmse_e3"]

    # Primary p3VAE metrics from input_npz
    p3_m = _load_metrics_from_npz(input_npz)
    if "fwd_r2" not in p3_m or "rev_r2" not in p3_m:
        raise KeyError(
            f"{input_npz.name} is missing required prediction arrays "
            "('y_true_cv'/'y_pred_cv' and 'x_true_plot_cv'/'x_pred_plot_cv')."
        )
    fwd_r2["p3VAE"] = p3_m["fwd_r2"]
    fwd_rmse["p3VAE"] = p3_m["fwd_rmse"]
    rev_r2["p3VAE"] = p3_m["rev_r2"]
    rev_rmse_e3["p3VAE"] = p3_m["rev_rmse_e3"]

    # Print extracted p3VAE Table 2 values for verification
    print(f"\nComputed p3VAE metrics from {input_npz.name}:")
    print("  Forward R2  :", dict(zip(fwd_labels, np.round(fwd_r2["p3VAE"], 3))))
    print("  Forward RMSE:", dict(zip(fwd_labels, np.round(fwd_rmse["p3VAE"], 3))))
    print("  Reverse R2  :", dict(zip(rev_labels, np.round(rev_r2["p3VAE"], 3))))
    print("  Reverse RMSE (x1e-3):", dict(zip(rev_labels, np.round(rev_rmse_e3["p3VAE"], 2))))

    # =============================================================================
    # 2. Publication Styling & Colorblind-Safe Palette
    # =============================================================================
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9.5,
        "axes.linewidth": 0.9,
    })

    STYLES = {
        "PLS":    dict(color="#4E79A7", marker="s", s=52, dx=-0.16, zorder=3, label="PLS (Forward / Reverse)"),
        "ConvNN": dict(color="#F28E2B", marker="^", s=60, dx=0.00,  zorder=4, label="Conventional NN (1D CNN / MLP)"),
        "p3VAE":  dict(color="#C0392B", marker="o", s=62, dx=0.16,  zorder=5, label="p³VAE (Proposed)"),
    }

    def plot_grouped_points(ax, labels, data_dict, ylabel, title, ylim=None, ref_lines=None):
        x = np.arange(len(labels))

        vals_matrix = np.array([data_dict[m] for m in STYLES])
        y_min = vals_matrix.min(axis=0)
        y_max = vals_matrix.max(axis=0)
        if ylim is not None:
            y_min = np.clip(y_min, ylim[0], ylim[1])
            y_max = np.clip(y_max, ylim[0], ylim[1])
        # ax.vlines(x, y_min, y_max, color="#CCCCCC", linewidth=1.1, zorder=1)

        if ref_lines:
            for y_ref, ls in ref_lines:
                ax.axhline(y_ref, color="#888888", linestyle=ls, linewidth=0.9, zorder=1)

        for model_key, st in STYLES.items():
            y = np.asarray(data_dict[model_key], dtype=float)
            mask = np.ones_like(y, dtype=bool)
            if ylim is not None:
                mask = (y >= ylim[0]) & (y <= ylim[1])
            ax.scatter(
                x[mask] + st["dx"], # type: ignore
                y[mask],
                color=st["color"],
                marker=st["marker"],
                s=st["s"],
                edgecolors="black",
                linewidths=0.6,
                zorder=st["zorder"],
                label=st["label"],
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.55, len(labels) - 0.45)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # =============================================================================
    # 3. Build 2x2 Figure
    # =============================================================================
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # (a) Forward R^2
    plot_grouped_points(
        ax_a, fwd_labels, fwd_r2,
        ylabel=r"Coefficient of Determination ($R^2$)",
        title="(a) Forward Quantification — $R^2$",
        ylim=(-0.22, 1.08),
        ref_lines=[(0.0, "--"), (1.0, ":")],
    )

    # (b) Forward RMSE
    plot_grouped_points(
        ax_b, fwd_labels, fwd_rmse,
        ylabel="RMSE (wt%)",
        title="(b) Forward Quantification — RMSE",
        ylim=(0.0, 0.78),
    )

    # (c) Reverse R^2 (clip at -0.55 and annotate any outlier below axis bound)
    c_ylim = (-0.55, 1.08)
    plot_grouped_points(
        ax_c, rev_labels, rev_r2,
        ylabel=r"Coefficient of Determination ($R^2$)",
        title=r"(c) Reverse Spectral Prediction — $R^2$",
        ylim=c_ylim,
        ref_lines=[(0.0, "--"), (1.0, ":")],
    )
    for model_key, vals in rev_r2.items():
        short_name = "MLP" if model_key == "ConvNN" else model_key
        for idx, val in enumerate(vals):
            if val < c_ylim[0]:
                ax_c.annotate(
                    f"{short_name}: {val:.2f}",
                    xy=(idx + STYLES[model_key]["dx"], c_ylim[0] + 0.02), # type: ignore
                    xytext=(idx + 0.35, c_ylim[0] + 0.21),
                    fontsize=8.2,
                    fontweight="bold",
                    color="#B85D00",
                    arrowprops=dict(arrowstyle="->", color=STYLES[model_key]["color"], lw=1.2),
                )

    # (d) Reverse RMSE (clip at 13.5e-3 and annotate any outlier above axis bound)
    d_ylim = (0.0, 13.5)
    plot_grouped_points(
        ax_d, rev_labels, rev_rmse_e3,
        ylabel=r"Spectral RMSE ($\times 10^{-3}$ a.u.)",
        title="(d) Reverse Spectral Prediction — RMSE",
        ylim=d_ylim,
    )
    for model_key, vals in rev_rmse_e3.items():
        short_name = "MLP" if model_key == "ConvNN" else model_key
        for idx, val in enumerate(vals):
            if val > d_ylim[1]:
                ax_d.annotate(
                    f"{short_name}: {val:.1f}",
                    xy=(idx + STYLES[model_key]["dx"], d_ylim[1] - 0.2), # type: ignore
                    xytext=(idx + 0.35, d_ylim[1] - 2.1),
                    fontsize=8.2,
                    fontweight="bold",
                    color="#B85D00",
                    arrowprops=dict(arrowstyle="->", color=STYLES[model_key]["color"], lw=1.2),
                )

    # Shared top legend
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    plt.tight_layout(rect=(0, 0, 1, 0.93))

    png_path = save_dir / "Figure2_Model_Comparison.png"
    pdf_path = save_dir / "Figure2_Model_Comparison.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved {png_path} (600 DPI) and {pdf_path}")
    plt.close(fig)

def plot_figure2(save_path="figure2_model_comparison.png"):
    # Forward prediction metrics (Spectra -> Concentration)
    fwd_labels = ["Ce", "Gd", "Sm", "U"]
    fwd_r2 = {
        "PLS":    [0.838, 0.294, -0.104, 0.328],
        "1D CNN": [0.961, 0.562,  0.029, 0.551],
        "p³VAE":  [0.965, 0.568,  0.000, 0.563],
    }
    fwd_rmse = {
        "PLS":    [0.451, 0.689, 0.578, 0.686],
        "1D CNN": [0.222, 0.543, 0.542, 0.561],
        "p³VAE":  [0.211, 0.539, 0.550, 0.553],
    }

    # Spectral reconstruction / reverse prediction metrics
    rev_labels = ["Ce", "Gd", "Sm", "U", "Complex", "Trace"]
    rev_r2 = {
        "PLS":   [0.703, 0.201,  0.227,  0.075, 0.669, 0.877],
        "MLP":   [0.760, 0.591, -4.211, -0.365, 0.973, 0.971],
        "p³VAE": [0.954, 0.918,  0.781,  0.966, 0.984, 0.996],
    }
    # Scaled by 1e3 for clean axis ticks (× 10^-3 a.u.)
    rev_rmse = {
        "PLS":   [5.31, 8.78,  5.83,  9.51, 5.74, 3.48],
        "MLP":   [4.41, 6.28, 22.20, 11.60, 1.65, 1.70],
        "p³VAE": [2.10, 2.81,  4.55,  1.84, 1.28, 0.60],
    }

    colors = {
        "PLS": "#7f8c8d",      # Muted slate gray
        "1D CNN": "#2980b9",   # Steel blue
        "MLP": "#2980b9",      # Steel blue (conventional NN baseline)
        "p³VAE": "#c0392b",    # Deep crimson (proposed model)
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    bar_w = 0.26

    # --- Panel (a): Forward R² ---
    ax = axes[0, 0]
    x = np.arange(len(fwd_labels))
    for i, model in enumerate(["PLS", "1D CNN", "p³VAE"]):
        ax.bar(x + (i - 1) * bar_w, fwd_r2[model], width=bar_w,
               label=model, color=colors[model], edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(fwd_labels)
    ax.set_ylabel("$R^2$")
    ax.set_ylim(-0.22, 1.12)
    ax.set_title("(a) Forward Prediction ($R^2$)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    # --- Panel (b): Forward RMSE ---
    ax = axes[0, 1]
    for i, model in enumerate(["PLS", "1D CNN", "p³VAE"]):
        ax.bar(x + (i - 1) * bar_w, fwd_rmse[model], width=bar_w,
               label=model, color=colors[model], edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(fwd_labels)
    ax.set_ylabel("RMSE (wt%)")
    ax.set_ylim(0, 0.82)
    ax.set_title("(b) Forward Prediction (RMSE)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    # --- Panel (c): Spectral Reconstruction R² ---
    ax = axes[1, 0]
    x_rev = np.arange(len(rev_labels))
    for i, model in enumerate(["PLS", "MLP", "p³VAE"]):
        vals = rev_r2[model]
        bars = ax.bar(x_rev + (i - 1) * bar_w, vals, width=bar_w,
                      label=model, color=colors[model], edgecolor="black", linewidth=0.5)
        # Annotate off-scale negative MLP values so Sm (-4.211) doesn't squash the y-axis
        for bar, v in zip(bars, vals):
            if v < -0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, -0.46, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5, color="#1f618d", fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x_rev)
    ax.set_xticklabels(rev_labels)
    ax.set_ylabel("$R^2$")
    ax.set_ylim(-0.5, 1.15)
    ax.set_title("(c) Spectral Reconstruction / Reverse Prediction ($R^2$)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    # --- Panel (d): Spectral Reconstruction RMSE ---
    ax = axes[1, 1]
    for i, model in enumerate(["PLS", "MLP", "p³VAE"]):
        ax.bar(x_rev + (i - 1) * bar_w, rev_rmse[model], width=bar_w,
               label=model, color=colors[model], edgecolor="black", linewidth=0.5)
    ax.set_xticks(x_rev)
    ax.set_xticklabels(rev_labels)
    ax.set_ylabel("RMSE ($\\times 10^{-3}$ a.u.)")
    ax.set_yscale("log")
    ax.set_ylim(0.4, 35)
    ax.set_title("(d) Spectral Reconstruction / Reverse Prediction (RMSE)")
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved {save_path}")

def plot_figure2_blackwhite(save_path="figure2_model_comparison.png"):
    # Forward prediction metrics (Spectra -> Concentration)
    fwd_labels = ["Ce", "Gd", "Sm", "U"]
    fwd_r2 = {
        "PLS":    np.array([0.838, 0.294, -0.104, 0.328]),
        "ConvNN": np.array([0.961, 0.562,  0.029, 0.551]),  # 1D CNN
        "p3VAE":  np.array([0.965, 0.568,  0.000, 0.563]),
    }
    fwd_rmse = {
        "PLS":    np.array([0.451, 0.689, 0.578, 0.686]),
        "ConvNN": np.array([0.222, 0.543, 0.542, 0.561]),  # 1D CNN
        "p3VAE":  np.array([0.211, 0.539, 0.550, 0.553]),
    }

    # Spectral reconstruction / reverse prediction metrics
    rev_labels = ["Ce", "Gd", "Sm", "U", "Complex", "Trace"]
    rev_r2 = {
        "PLS":    np.array([0.703, 0.201,  0.227,  0.075, 0.669, 0.877]),
        "ConvNN": np.array([0.760, 0.591, -4.211, -0.365, 0.973, 0.971]),  # MLP
        "p3VAE":  np.array([0.954, 0.918,  0.781,  0.966, 0.984, 0.996]),
    }
    rev_rmse = {
        "PLS":    np.array([5.31, 8.78,  5.83,  9.51, 5.74, 3.48]),
        "ConvNN": np.array([4.41, 6.28, 22.20, 11.60, 1.65, 1.70]),  # MLP (×10^-3)
        "p3VAE":  np.array([2.10, 2.81,  4.55,  1.84, 1.28, 0.60]),
    }

    # Colorblind-safe AND grayscale-distinct palette (light -> medium -> dark luminance)
    styles = {
        "PLS":    dict(color="#A6CEE3", marker="s", s=58*1.25, dx=-0.16, zorder=3,
                       label="PLS (Forward / Reverse)"),
        "ConvNN": dict(color="#F28E2B", marker="^", s=68*1.25, dx=0.00,  zorder=4,
                       label="Conventional NN (1D CNN / MLP)"),
        "p3VAE":  dict(color="#8B1E24", marker="o", s=68*1.25, dx=0.16,  zorder=5,
                       label="p³VAE (Proposed)"),
    }

    def draw_dumbbell_panel(ax, labels, data_dict, ylabel, title, ylim=None, log_y=False, ref_zero=False):
        x = np.arange(len(labels))
        matrix = np.vstack([data_dict[k] for k in styles])
        y_min = matrix.min(axis=0)
        y_max = matrix.max(axis=0)
        if ylim is not None:
            y_min = np.clip(y_min, ylim[0], ylim[1])
            y_max = np.clip(y_max, ylim[0], ylim[1])

        # Vertical range stem linking models at each category
        # ax.vlines(x, y_min, y_max, color="#B0B0B0", linewidth=1.3, zorder=1)

        if ref_zero:
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)

        for key, st in styles.items():
            vals = data_dict[key]
            mask = np.ones_like(vals, dtype=bool)
            if ylim is not None:
                mask = (vals >= ylim[0]) & (vals <= ylim[1])
            ax.scatter(
                x[mask] + st["dx"], # type: ignore
                vals[mask],
                color=st["color"],
                marker=st["marker"],
                s=st["s"],
                edgecolors="black",
                linewidths=0.85,
                zorder=st["zorder"],
                label=st["label"],
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.55, len(labels) - 0.45)
        if log_y:
            ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.grid(axis="y", which="both" if log_y else "major", linestyle=":", alpha=0.45, zorder=0)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.4))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # (a) Forward R^2
    draw_dumbbell_panel(
        ax_a, fwd_labels, fwd_r2,
        ylabel="$R^2$",
        title="(a) Forward Concentration Prediction ($R^2$)",
        ylim=(-0.22, 1.10),
        ref_zero=True,
    )

    # (b) Forward RMSE
    draw_dumbbell_panel(
        ax_b, fwd_labels, fwd_rmse,
        ylabel="RMSE (wt%)",
        title="(b) Forward Concentration Prediction (RMSE)",
        ylim=(0.0, 0.78),
    )

    # (c) Spectral Reconstruction R^2
    c_ylim = (-0.55, 1.12)
    draw_dumbbell_panel(
        ax_c, rev_labels, rev_r2,
        ylabel="$R^2$",
        title="(c) Spectral Reconstruction / Reverse Prediction ($R^2$)",
        ylim=c_ylim,
        ref_zero=True,
    )
    # Callout annotation for off-scale MLP Sm (-4.211)
    for idx, val in enumerate(rev_r2["ConvNN"]):
        if val < c_ylim[0]:
            ax_c.annotate(
                f"MLP\n({val:.2f})",
                xy=(idx, c_ylim[0] + 0.01),
                xytext=(idx, c_ylim[0] + 0.24),
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
            )

    # (d) Spectral Reconstruction RMSE (Log scale avoids clipping MLP Sm = 22.2)
    draw_dumbbell_panel(
        ax_d, rev_labels, rev_rmse,
        ylabel="RMSE ($\\times 10^{-3}$ a.u.)",
        title="(d) Spectral Reconstruction / Reverse Prediction (RMSE)",
        ylim=(0.4, 35.0),
        log_y=True,
    )

    # Shared legend at top
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        prop={"size": 10.5, "weight": "bold"},  # Increases font size and makes it bold
        markerscale=1.25,                      # Scales up the square, triangle, and circle icons in the legend
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
    )

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")

def plot_figure3(npz_path, save_path="figure3_spectral_reconstruction.png"):
    """
    Plots representative experimental and p3VAE reconstructed LIBS spectra
    from the 6-sample evaluation arrays stored in the .npz archive.
    """
    data = np.load(Path(npz_path).resolve(), allow_pickle=True)
    keys = set(data.files)
    print("Available keys in .npz:", sorted(keys))

    def get_key(candidates):
        for k in candidates:
            if k in keys:
                return np.asarray(data[k], dtype=float)
        return None

    wavelengths = get_key(["wavelengths", "wl", "lambda", "grid"])
    if wavelengths is None:
        wavelengths = np.linspace(250.0, 1000.0, 10000)

    X_true = get_key(["x_true_plot_cv", "x_true_plot", "X_true", "x_true"])
    X_pred = get_key(["x_pred_plot_cv", "x_pred_plot", "X_pred", "x_pred"])
    S_phys = get_key(["s_phys_plot_cv", "x_phys_plot_cv", "S_phys", "s_phys", "oof_phys_spec"])
    S_mat  = get_key(["s_mat_plot_cv", "x_mat_plot_cv", "S_mat", "s_mat", "oof_res_spec"])

    if X_true is None or X_pred is None:
        raise KeyError(
            f"Could not find spectrum arrays in {npz_path}. Available keys: {sorted(keys)}"
        )

    # Row order in x_true_plot_cv: [0: Ce, 1: Gd, 2: Sm, 3: U, 4: Complex, 5: Trace]
    target_cases = [
        {"row": 0, "label": "(a) Pure Ce (Sample 352, 2.84 wt% Ce)"},
        {"row": 3, "label": "(b) Pure U (Sample 19216, 3.27 wt% U)"},
        {"row": 4, "label": "(c) Complex Mixture (Sample 0, 0.96 wt% Ce + 0.96 wt% Gd)"},
        {"row": 5, "label": "(d) Trace Dopant (Sample 57626, 0.03 wt% Ce)"},
    ]

    fig, axes = plt.subplots(
        len(target_cases), 1, figsize=(10.5, 9.5), sharex=True, constrained_layout=True
    )

    for ax, case in zip(axes, target_cases):
        r = case["row"]
        y_t = X_true[r].squeeze()
        y_p = X_pred[r].squeeze()

        ss_res = np.sum((y_t - y_p) ** 2)
        ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
        r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
        rmse = np.sqrt(np.mean((y_t - y_p) ** 2))

        ax.plot(wavelengths, y_t, color="black", linewidth=0.9, alpha=0.85, label="Experimental Spectrum")
        ax.plot(
            wavelengths, y_p, color="#c0392b", linestyle="--", linewidth=0.9,
            label="$p^3$VAE Reconstruction ($S_{\\mathrm{phys}} + S_{\\mathrm{mat}}$)"
        )

        if S_phys is not None and len(S_phys) > r:
            ax.plot(
                wavelengths, S_phys[r].squeeze(), color="#2980b9", linestyle=":",
                linewidth=0.85, alpha=0.85, label="Physics Decoder ($S_{\\mathrm{phys}}$)"
            )
        if S_mat is not None and len(S_mat) > r:
            ax.plot(
                wavelengths, S_mat[r].squeeze(), color="#27ae60",
                linewidth=1.0, alpha=0.85, label="Matrix Decoder ($S_{\\mathrm{mat}}$)"
            )

        ax.set_ylabel("Norm. Intensity")
        ax.set_title(f"{case['label']}  |  $R^2 = {r2:.3f}$, RMSE $= {rmse:.2e}$ a.u.")
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, ncol=2)
    axes[-1].set_xlabel("Wavelength (nm)")
    axes[-1].set_xlim(250, 1000)

    out = Path(save_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")

if __name__ == '__main__':
    print('Hi')

    # analyze_and_plot_peaks(
    #     file_path_or_data='/lustre/home/leejv2/git_repos/jvlee_LIBS_ML/LIBS/data/backups/csvs/Awilliams/DATA BACKUP/Backup 9-12-2016/Spectra/Molten Salt Aerosol/MS14 5 wt_ CeCl3/Data/MS14 Rep 5.csv',
    #     threshold=65535,
    #     output_path='/lustre/home/leejv2/git_repos/jvlee_LIBS_ML/LIBS/data/backups/csvs/plots/MS14_Rep5_peak_histogram.png'
    # )

    # 1. Generate Figure 2 immediately from your updated Table 2 metrics
    plot_figure2_blackwhite("/lustre/home/leejv2/git_repos/jvlee_LIBS_ML/LIBS/plots/tech-notes/figure2_model_comparison.png")

    # 2. Point this to your saved .npz file to generate Figure 3
    # plot_figure3("/lustre/home/leejv2/git_repos/jvlee_LIBS_ML/LIBS/plots/p3VAE/npzs/processed-data_20261120/exp/703/p3vae_predictions_20261120.npz", "/lustre/home/leejv2/git_repos/jvlee_LIBS_ML/LIBS/plots/tech-notes/figure3_spectral_reconstruction.png")
