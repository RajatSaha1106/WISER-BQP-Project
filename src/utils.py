import numpy as np
import matplotlib.pyplot as plt
import torch

def count_parameters(model):
    """Counts the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def plot_pde_solutions(x_grid, t_grid, u_exact, u_pred, title, save_path=None):
    """
    Plots the Exact Solution, Predicted Solution, and Absolute Error side-by-side
    as 2D heatmaps.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Colorbar range
    vmin = min(u_exact.min(), u_pred.min())
    vmax = max(u_exact.max(), u_pred.max())
    
    # Exact Solution
    im0 = axes[0].pcolormesh(t_grid, x_grid, u_exact, cmap="rainbow", shading="auto", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Exact Solution ({title})")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("x")
    fig.colorbar(im0, ax=axes[0])
    
    # Predicted Solution
    im1 = axes[1].pcolormesh(t_grid, x_grid, u_pred, cmap="rainbow", shading="auto", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"Predicted Solution ({title})")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("x")
    fig.colorbar(im1, ax=axes[1])
    
    # Absolute Error
    error = np.abs(u_exact - u_pred)
    im2 = axes[2].pcolormesh(t_grid, x_grid, error, cmap="viridis", shading="auto")
    axes[2].set_title("Absolute Error")
    axes[2].set_xlabel("t")
    axes[2].set_ylabel("x")
    fig.colorbar(im2, ax=axes[2])
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

def plot_training_history(loss_history, res_history, l2_history, title, save_path=None):
    """
    Plots total loss, residual loss, and L2 relative error profiles over epochs.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs_loss = [h[0] for h in loss_history]
    losses = [h[1] for h in loss_history]
    res_losses = [h[1] for h in res_history]
    
    epochs_l2 = [h[0] for h in l2_history]
    l2_errors = [h[1] for h in l2_history]
    
    # Loss curves
    axes[0].plot(epochs_loss, losses, label="Total Loss", color="crimson", lw=2)
    axes[0].plot(epochs_loss, res_losses, label="Residual Loss", color="orange", lw=1.5, ls="--")
    axes[0].set_yscale("log")
    axes[0].set_title(f"Training Loss Profiles ({title})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, which="both", ls=":")
    axes[0].legend()
    
    # L2 relative error curve
    axes[1].plot(epochs_l2, l2_errors, label="Relative L2 Error", color="royalblue", lw=2)
    axes[1].set_yscale("log")
    axes[1].set_title(f"Accuracy Progression ({title})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Relative L2 Error")
    axes[1].grid(True, which="both", ls=":")
    axes[1].legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

def plot_fourier_psd(freqs, psd_exact, psd_pred, title, save_path=None):
    """
    Plots the Fourier Power Spectral Density of prediction vs. exact solution.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(freqs, psd_exact, label="Exact Solution", color="black", lw=2)
    plt.plot(freqs, psd_pred, label="Model Prediction", color="crimson", lw=1.5, ls="--")
    plt.yscale("log")
    plt.title(f"Fourier Power Spectral Density ({title})")
    plt.xlabel("Spatial Frequency (k)")
    plt.ylabel("Power Spectrum (PSD)")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

def plot_loss_landscape_contour(alpha_grid, beta_grid, loss_grid, title, save_path=None):
    """
    Plots 2D contour levels and a 3D surface representation of the loss landscape.
    """
    fig = plt.figure(figsize=(14, 6))
    
    # 2D Contour
    ax1 = fig.add_subplot(1, 2, 1)
    # Log scale contour levels for high dynamic range
    contour = ax1.contourf(alpha_grid, beta_grid, np.log10(loss_grid), levels=20, cmap="viridis")
    ax1.set_title(f"Loss Landscape Log-Contour ({title})")
    ax1.set_xlabel("Direction 1 (alpha)")
    ax1.set_ylabel("Direction 2 (beta)")
    fig.colorbar(contour, ax=ax1, label="Log10(Loss)")
    
    # 3D Surface
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    surf = ax2.plot_surface(alpha_grid, beta_grid, np.log10(loss_grid), cmap="viridis", edgecolor="none", alpha=0.9)
    ax2.set_title(f"Loss Landscape 3D View ({title})")
    ax2.set_xlabel("Direction 1")
    ax2.set_ylabel("Direction 2")
    ax2.set_zlabel("Log10(Loss)")
    fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=5)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

def plot_barren_plateaus_variance(results, save_path=None):
    """
    Plots the variance of gradients w.r.t VQC parameters to demonstrate barren plateaus.
    """
    plt.figure(figsize=(8, 5))
    
    n_qubits_list = sorted(list(results.keys()))
    # Extract layers from the first qubit's results
    n_layers_list = sorted(list(results[n_qubits_list[0]].keys()))
    
    for n_layers in n_layers_list:
        vars_y = [results[n_qubits][n_layers]["var"] for n_qubits in n_qubits_list]
        plt.plot(n_qubits_list, vars_y, marker="o", label=f"VQC Layers = {n_layers}", lw=2)
        
    plt.yscale("log")
    plt.title("VQC Gradient Variance vs. Number of Qubits")
    plt.xlabel("Number of Qubits")
    plt.ylabel("Variance of Gradients (log scale)")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

def plot_xai_sensitivity(x_grid, t_grid, u_val, u_x_sensitivity, u_t_sensitivity, title, save_path=None):
    """
    Plots the sensitivity of model prediction w.r.t input variables x and t.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Model Output
    im0 = axes[0].pcolormesh(t_grid, x_grid, u_val, cmap="rainbow", shading="auto")
    axes[0].set_title(f"Model Output u ({title})")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("x")
    fig.colorbar(im0, ax=axes[0])
    
    # X-Sensitivity
    im1 = axes[1].pcolormesh(t_grid, x_grid, u_x_sensitivity, cmap="magma", shading="auto")
    axes[1].set_title(f"Spatial Sensitivity |du/dx|")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("x")
    fig.colorbar(im1, ax=axes[1])
    
    # T-Sensitivity
    im2 = axes[2].pcolormesh(t_grid, x_grid, u_t_sensitivity, cmap="magma", shading="auto")
    axes[2].set_title(f"Temporal Sensitivity |du/dt|")
    axes[2].set_xlabel("t")
    axes[2].set_ylabel("x")
    fig.colorbar(im2, ax=axes[2])
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()
