import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

# Add workspace to system path
workspace_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, workspace_dir)

from src.pdes import HeatEquation1D, BurgersEquation1D
from src.models import ClassicalPINN, QAPINN
from src.training import PINNTrainer
from src.analysis import (
    analyze_spectral_bias,
    evaluate_loss_landscape,
    analyze_barren_plateaus,
    analyze_feature_sensitivity
)
from src.utils import (
    count_parameters,
    plot_pde_solutions,
    plot_training_history,
    plot_fourier_psd,
    plot_loss_landscape_contour,
    plot_barren_plateaus_variance,
    plot_xai_sensitivity
)

def run_experiments():
    # Create results folder
    results_dir = os.path.join(workspace_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    print(f"Results will be saved in: {results_dir}\n")

    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    # ----------------------------------------------------
    # EXP-1: Heat Equation Baseline Comparison
    # ----------------------------------------------------
    print("=" * 60)
    print("EXP-1: Heat Equation Baseline Comparison")
    print("=" * 60)
    heat_pde = HeatEquation1D(alpha=0.1)
    
    # Grid for plotting
    x_val = np.linspace(heat_pde.x_min, heat_pde.x_max, 100)
    t_val = np.linspace(heat_pde.t_min, heat_pde.t_max, 100)
    x_grid, t_grid = np.meshgrid(x_val, t_val)
    u_exact_heat = heat_pde.exact_solution(x_grid, t_grid)

    # 1. Classical PINN
    print("\n--- Training Classical PINN on Heat Eq ---")
    c_pinn_heat = ClassicalPINN(layers=[2, 30, 30, 1])
    print(f"Parameters: {count_parameters(c_pinn_heat)}")
    trainer_c_heat = PINNTrainer(c_pinn_heat, heat_pde, lr=0.01)
    loss_c_h, res_c_h, l2_c_h = trainer_c_heat.fit(epochs=250, log_interval=50)

    # Evaluate on grid
    x_grid_t = torch.tensor(x_grid.flatten()[:, None], dtype=torch.float32)
    t_grid_t = torch.tensor(t_grid.flatten()[:, None], dtype=torch.float32)
    with torch.no_grad():
        u_pred_c_heat = c_pinn_heat(x_grid_t, t_grid_t).numpy().reshape(100, 100)

    # Plot Classical solutions
    plot_pde_solutions(
        x_grid, t_grid, u_exact_heat, u_pred_c_heat, 
        "Classical PINN Heat", 
        save_path=os.path.join(results_dir, "heat_pinn_solution.png")
    )

    # 2. QAPINN (VQC in middle/hidden)
    print("\n--- Training QAPINN (Hidden VQC) on Heat Eq ---")
    # Layers: [2, 10, 4, 1] means:
    # 2 (input) -> pre-mlp Linear(2,10) -> Linear(10,4) -> VQC(4 qubits) -> post-mlp Linear(4,1)
    q_pinn_heat = QAPINN(layers=[2, 10, 4, 1], n_qubits=4, n_vqc_layers=2, vqc_position="hidden")
    print(f"Parameters: {count_parameters(q_pinn_heat)}")
    trainer_q_heat = PINNTrainer(q_pinn_heat, heat_pde, lr=0.01)
    loss_q_h, res_q_h, l2_q_h = trainer_q_heat.fit(epochs=250, log_interval=50)

    with torch.no_grad():
        u_pred_q_heat = q_pinn_heat(x_grid_t, t_grid_t).numpy().reshape(100, 100)

    # Plot QAPINN solutions
    plot_pde_solutions(
        x_grid, t_grid, u_exact_heat, u_pred_q_heat, 
        "QAPINN Heat", 
        save_path=os.path.join(results_dir, "heat_qapinn_solution.png")
    )

    # 3. Plot Training History comparison
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot([h[0] for h in loss_c_h], [h[1] for h in loss_c_h], label="PINN (Classical)", color="black", lw=1.5)
    plt.plot([h[0] for h in loss_q_h], [h[1] for h in loss_q_h], label="QAPINN (Hybrid)", color="crimson", lw=1.5)
    plt.yscale("log")
    plt.title("Total Loss Comparison (Heat Eq)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, ls=":")

    plt.subplot(1, 2, 2)
    plt.plot([h[0] for h in l2_c_h], [h[1] for h in l2_c_h], label="PINN (Classical)", color="black", lw=1.5)
    plt.plot([h[0] for h in l2_q_h], [h[1] for h in l2_q_h], label="QAPINN (Hybrid)", color="crimson", lw=1.5)
    plt.yscale("log")
    plt.title("Relative L2 Error Comparison (Heat Eq)")
    plt.xlabel("Epoch")
    plt.ylabel("Relative L2 Error")
    plt.legend()
    plt.grid(True, ls=":")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "heat_baseline_comparison.png"), dpi=150)
    plt.close()


    # ----------------------------------------------------
    # EXP-2: Burgers' Equation Baseline Comparison
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("EXP-2: Burgers' Equation Baseline Comparison")
    print("=" * 60)
    burgers_pde = BurgersEquation1D(nu=0.01 / np.pi)
    
    # Solve exact
    x_val_b = np.linspace(burgers_pde.x_min, burgers_pde.x_max, 100)
    t_val_b = np.linspace(burgers_pde.t_min, burgers_pde.t_max, 100)
    x_grid_b, t_grid_b = np.meshgrid(x_val_b, t_val_b)
    print("Computing exact solution grid for Burgers (this may take a few seconds)...")
    u_exact_burgers = burgers_pde.exact_solution(x_grid_b, t_grid_b)

    # 1. Classical PINN
    print("\n--- Training Classical PINN on Burgers' Eq ---")
    c_pinn_burgers = ClassicalPINN(layers=[2, 30, 30, 1])
    trainer_c_burgers = PINNTrainer(c_pinn_burgers, burgers_pde, lr=0.01)
    loss_c_b, res_c_b, l2_c_b = trainer_c_burgers.fit(epochs=300, log_interval=50)

    x_grid_bt = torch.tensor(x_grid_b.flatten()[:, None], dtype=torch.float32)
    t_grid_bt = torch.tensor(t_grid_b.flatten()[:, None], dtype=torch.float32)
    with torch.no_grad():
        u_pred_c_burgers = c_pinn_burgers(x_grid_bt, t_grid_bt).numpy().reshape(100, 100)

    plot_pde_solutions(
        x_grid_b, t_grid_b, u_exact_burgers, u_pred_c_burgers, 
        "Classical PINN Burgers", 
        save_path=os.path.join(results_dir, "burgers_pinn_solution.png")
    )

    # 2. QAPINN
    print("\n--- Training QAPINN on Burgers' Eq ---")
    q_pinn_burgers = QAPINN(layers=[2, 10, 4, 1], n_qubits=4, n_vqc_layers=2, vqc_position="hidden")
    trainer_q_burgers = PINNTrainer(q_pinn_burgers, burgers_pde, lr=0.01)
    loss_q_b, res_q_b, l2_q_b = trainer_q_burgers.fit(epochs=300, log_interval=50)

    with torch.no_grad():
        u_pred_q_burgers = q_pinn_burgers(x_grid_bt, t_grid_bt).numpy().reshape(100, 100)

    plot_pde_solutions(
        x_grid_b, t_grid_b, u_exact_burgers, u_pred_q_burgers, 
        "QAPINN Burgers", 
        save_path=os.path.join(results_dir, "burgers_qapinn_solution.png")
    )

    # 3. Plot Burgers Comparison History
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot([h[0] for h in loss_c_b], [h[1] for h in loss_c_b], label="PINN (Classical)", color="black", lw=1.5)
    plt.plot([h[0] for h in loss_q_b], [h[1] for h in loss_q_b], label="QAPINN (Hybrid)", color="crimson", lw=1.5)
    plt.yscale("log")
    plt.title("Total Loss Comparison (Burgers' Eq)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, ls=":")

    plt.subplot(1, 2, 2)
    plt.plot([h[0] for h in l2_c_b], [h[1] for h in l2_c_b], label="PINN (Classical)", color="black", lw=1.5)
    plt.plot([h[0] for h in l2_q_b], [h[1] for h in l2_q_b], label="QAPINN (Hybrid)", color="crimson", lw=1.5)
    plt.yscale("log")
    plt.title("Relative L2 Error Comparison (Burgers' Eq)")
    plt.xlabel("Epoch")
    plt.ylabel("Relative L2 Error")
    plt.legend()
    plt.grid(True, ls=":")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "burgers_baseline_comparison.png"), dpi=150)
    plt.close()


    # ----------------------------------------------------
    # EXP-3: QAPINN Depth and Qubit Count Study
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("EXP-3: QAPINN Depth and Qubit Study")
    print("=" * 60)
    qubit_choices = [2, 4, 6]
    depth_choices = [1, 2, 4]
    
    depth_results = {}
    for n_q in qubit_choices:
        depth_results[n_q] = {}
        for d_v in depth_choices:
            print(f"Training QAPINN with qubits={n_q}, depth={d_v} on Heat Equation...")
            model = QAPINN(layers=[2, 8, n_q, 1], n_qubits=n_q, n_vqc_layers=d_v, vqc_position="hidden")
            trainer = PINNTrainer(model, heat_pde, lr=0.01)
            # Short training to save time
            trainer.fit(epochs=100, log_interval=100)
            final_l2 = trainer.evaluate_l2()
            print(f"  --> Final L2 Error: {final_l2:.5f}")
            depth_results[n_q][d_v] = final_l2

    # Plot depth/qubit study
    plt.figure(figsize=(8, 5))
    for d_v in depth_choices:
        errors = [depth_results[n_q][d_v] for n_q in qubit_choices]
        plt.plot(qubit_choices, errors, marker="s", label=f"VQC Depth = {d_v}", lw=2)
    plt.yscale("log")
    plt.title("Effect of Qubit Count & VQC Depth (Heat Eq)")
    plt.xlabel("Number of Qubits")
    plt.ylabel("Relative L2 Error (after 100 epochs)")
    plt.xticks(qubit_choices)
    plt.grid(True, ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "vqc_depth_study.png"), dpi=150)
    plt.close()


    # ----------------------------------------------------
    # EXP-4: Data Encoding & Spectral Bias (Fourier Analysis)
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("EXP-4: Data Encoding and Spectral Bias Analysis")
    print("=" * 60)
    # Train QAPINN with Angle Encoding
    print("Training QAPINN with Angle Encoding...")
    q_angle = QAPINN(layers=[2, 10, 4, 1], n_qubits=4, n_vqc_layers=2, encoding_type="angle")
    trainer_angle = PINNTrainer(q_angle, heat_pde, lr=0.01)
    trainer_angle.fit(epochs=200, log_interval=200)

    # Train QAPINN with IQP Encoding
    print("Training QAPINN with IQP Encoding...")
    q_iqp = QAPINN(layers=[2, 10, 4, 1], n_qubits=4, n_vqc_layers=2, encoding_type="iqp")
    trainer_iqp = PINNTrainer(q_iqp, heat_pde, lr=0.01)
    trainer_iqp.fit(epochs=200, log_interval=200)

    # Fourier Spectral analysis at t=0.5
    freqs, psd_exact, psd_angle = analyze_spectral_bias(q_angle, heat_pde, t_val=0.5)
    _, _, psd_iqp = analyze_spectral_bias(q_iqp, heat_pde, t_val=0.5)
    
    # Plot FFT PSDs
    plt.figure(figsize=(9, 5))
    plt.plot(freqs[:20], psd_exact[:20], label="Analytical Exact Solution", color="black", lw=2.5)
    plt.plot(freqs[:20], psd_angle[:20], label="QAPINN (Angle Encoding)", color="crimson", lw=1.5, ls="--")
    plt.plot(freqs[:20], psd_iqp[:20], label="QAPINN (IQP Encoding)", color="royalblue", lw=1.5, ls="-.")
    plt.yscale("log")
    plt.title("Spatial Fourier Spectrum of Solutions at t = 0.5")
    plt.xlabel("Spatial Frequency (k)")
    plt.ylabel("Power Spectral Density")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "vqc_encoding_spectral_bias.png"), dpi=150)
    plt.close()


    # ----------------------------------------------------
    # EXP-5: Entanglement Comparison
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("EXP-5: Entanglement Structures Comparison")
    print("=" * 60)
    entanglements = ["linear", "circular", "none"]
    entangle_results = {}
    for ent in entanglements:
        print(f"Training QAPINN with manual ansatz & entanglement='{ent}' on Burgers...")
        model = QAPINN(
            layers=[2, 10, 4, 1], 
            n_qubits=4, 
            n_vqc_layers=2, 
            vqc_position="hidden",
            ansatz_type="manual",
            entanglement_type=ent
        )
        trainer = PINNTrainer(model, burgers_pde, lr=0.01)
        trainer.fit(epochs=150, log_interval=150)
        final_l2 = trainer.evaluate_l2()
        print(f"  --> Final L2 Error: {final_l2:.5f}")
        entangle_results[ent] = final_l2

    # Save results summary to log
    with open(os.path.join(results_dir, "entanglement_results.txt"), "w") as f:
        f.write("Entanglement Structures Comparison:\n")
        for ent, err in entangle_results.items():
            f.write(f"  Entanglement: {ent:8s} | Relative L2 Error: {err:.6f}\n")


    # ----------------------------------------------------
    # EXP-6: Barren Plateaus Gradient Statistics
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("EXP-6: Barren Plateaus Analysis")
    print("=" * 60)
    n_qubits_bp = [2, 4, 6, 8]
    n_layers_bp = [1, 2, 4]
    
    print("Calculating gradient variances at initialization for different qubit/depth configurations...")
    bp_results = analyze_barren_plateaus(heat_pde, QAPINN, n_qubits_bp, n_layers_bp, n_trials=30)
    
    plot_barren_plateaus_variance(bp_results, save_path=os.path.join(results_dir, "barren_plateaus.png"))


    # ----------------------------------------------------
    # EXP-7: Loss Landscape Mapping
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("EXP-7: Loss Landscape Visualization")
    print("=" * 60)
    # Using the pre-trained Heat Eq models (c_pinn_heat and q_pinn_heat)
    print("Mapping loss landscape for Classical PINN...")
    a_c, b_c, loss_grid_c = evaluate_loss_landscape(c_pinn_heat, heat_pde, x_range=(-1.0, 1.0), y_range=(-1.0, 1.0), n_grid=15)
    plot_loss_landscape_contour(a_c, b_c, loss_grid_c, "Classical PINN", save_path=os.path.join(results_dir, "loss_landscape_pinn.png"))
    
    print("Mapping loss landscape for QAPINN...")
    a_q, b_q, loss_grid_q = evaluate_loss_landscape(q_pinn_heat, heat_pde, x_range=(-1.0, 1.0), y_range=(-1.0, 1.0), n_grid=15)
    plot_loss_landscape_contour(a_q, b_q, loss_grid_q, "QAPINN (Hybrid)", save_path=os.path.join(results_dir, "loss_landscape_qapinn.png"))


    # ----------------------------------------------------
    # XAI: Feature Sensitivity Analysis
    # ----------------------------------------------------
    print("\n" + "=" * 60)
    print("Explainable AI (XAI): Feature Sensitivity mapping")
    print("=" * 60)
    # Classical PINN sensitivity
    x_g, t_g, u_val_c, u_x_sens_c, u_t_sens_c = analyze_feature_sensitivity(c_pinn_heat, heat_pde)
    plot_xai_sensitivity(x_g, t_g, u_val_c, u_x_sens_c, u_t_sens_c, "Classical PINN", save_path=os.path.join(results_dir, "xai_sensitivity_pinn.png"))
    
    # QAPINN sensitivity
    _, _, u_val_q, u_x_sens_q, u_t_sens_q = analyze_feature_sensitivity(q_pinn_heat, heat_pde)
    plot_xai_sensitivity(x_g, t_g, u_val_q, u_x_sens_q, u_t_sens_q, "QAPINN (Hybrid)", save_path=os.path.join(results_dir, "xai_sensitivity_qapinn.png"))

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"Results saved in: {results_dir}")
    print("=" * 60)

if __name__ == "__main__":
    run_experiments()
