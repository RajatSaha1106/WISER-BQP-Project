import torch
import numpy as np
import copy
from src.training import compute_derivatives

# 1. Spectral / Fourier Analysis
def analyze_spectral_bias(model, pde, t_val, n_points=512):
    """
    Computes the spatial Fourier spectrum of the model prediction and the
    exact solution at a specific time t_val.
    """
    x = np.linspace(pde.x_min, pde.x_max, n_points)
    t = np.full_like(x, t_val)
    
    u_exact = pde.exact_solution(x[:, None], t[:, None]).flatten()
    
    x_t = torch.tensor(x[:, None], dtype=torch.float32)
    t_t = torch.tensor(t[:, None], dtype=torch.float32)
    
    with torch.no_grad():
        u_pred = model(x_t, t_t).numpy().flatten()
        
    # Spatial step size
    dx = (pde.x_max - pde.x_min) / (n_points - 1)
    
    # Compute FFT
    fft_exact = np.fft.rfft(u_exact)
    fft_pred = np.fft.rfft(u_pred)
    
    # Power spectral density
    psd_exact = np.abs(fft_exact)**2
    psd_pred = np.abs(fft_pred)**2
    
    # Frequencies
    freqs = np.fft.rfftfreq(n_points, d=dx)
    
    return freqs, psd_exact, psd_pred


# 2. Loss Landscape Mapping
def generate_random_directions(model):
    """
    Generates two random direction vectors, delta and eta, that are
    filter-wise/parameter-wise normalized to have the same norm as the model parameters.
    """
    delta = []
    eta = []
    for p in model.parameters():
        d = torch.randn_like(p)
        e = torch.randn_like(p)
        
        # Normalize to match parameter norm
        p_norm = torch.norm(p)
        d_norm = torch.norm(d)
        e_norm = torch.norm(e)
        
        if d_norm > 0:
            d = d * (p_norm / d_norm)
        if e_norm > 0:
            e = e * (p_norm / e_norm)
            
        delta.append(d)
        eta.append(e)
    return delta, eta

def evaluate_loss_landscape(model, pde, x_range=(-1.0, 1.0), y_range=(-1.0, 1.0), n_grid=21):
    """
    Computes a 2D loss grid by perturbing the parameters of the model
    along two random directions delta and eta.
    """
    # Sample evaluation batch (held constant for the landscape)
    x_res, t_res = pde.sample_domain(300)
    x_res = torch.tensor(x_res, dtype=torch.float32)
    t_res = torch.tensor(t_res, dtype=torch.float32)
    
    x_init, t_init, u_init = pde.sample_initial(100)
    x_init = torch.tensor(x_init, dtype=torch.float32)
    t_init = torch.tensor(t_init, dtype=torch.float32)
    u_init = torch.tensor(u_init, dtype=torch.float32)
    
    x_bound, t_bound, u_bound = pde.sample_boundary(100)
    x_bound = torch.tensor(x_bound, dtype=torch.float32)
    t_bound = torch.tensor(t_bound, dtype=torch.float32)
    u_bound = torch.tensor(u_bound, dtype=torch.float32)

    # Save original parameters
    orig_params = [p.clone().detach() for p in model.parameters()]
    delta, eta = generate_random_directions(model)
    
    alpha_vals = np.linspace(x_range[0], x_range[1], n_grid)
    beta_vals = np.linspace(y_range[0], y_range[1], n_grid)
    loss_grid = np.zeros((n_grid, n_grid))
    
    # Check equation type
    pde_name = pde.__class__.__name__

    for i, alpha in enumerate(alpha_vals):
        for j, beta in enumerate(beta_vals):
            # Perturb parameters
            with torch.no_grad():
                for p, p_orig, d, e in zip(model.parameters(), orig_params, delta, eta):
                    p.copy_(p_orig + alpha * d + beta * e)
            
            # Compute loss
            # 1. Data loss
            u_pred_init = model(x_init, t_init)
            u_pred_bound = model(x_bound, t_bound)
            loss_data = torch.mean((u_pred_init - u_init)**2) + torch.mean((u_pred_bound - u_bound)**2)
            
            # 2. Residual loss (we need gradients, so enable grad temporarily)
            with torch.set_grad_enabled(True):
                # Ensure res inputs have requires_grad=True
                x_res_g = x_res.clone().requires_grad_(True)
                t_res_g = t_res.clone().requires_grad_(True)
                
                u_res, u_x, u_t, u_xx = compute_derivatives(model, x_res_g, t_res_g)
                if "Heat" in pde_name:
                    residual = u_t - pde.alpha * u_xx
                elif "Burgers" in pde_name:
                    residual = u_t + u_res * u_x - pde.nu * u_xx
                loss_residual = torch.mean(residual**2)
                
            loss = loss_data + loss_residual
            loss_grid[i, j] = loss.item()
            
    # Restore original parameters
    with torch.no_grad():
        for p, p_orig in zip(model.parameters(), orig_params):
            p.copy_(p_orig)
            
    alpha_grid, beta_grid = np.meshgrid(alpha_vals, beta_vals)
    return alpha_grid, beta_grid, loss_grid


# 3. Barren Plateaus Analysis
def analyze_barren_plateaus(pde, model_class, n_qubits_list, n_layers_list, n_trials=30):
    """
    Computes the variance of the gradient w.r.t the first quantum parameter layer
    across multiple random initializations to detect barren plateaus.
    """
    results = {}
    pde_name = pde.__class__.__name__
    
    # Fixed batch of domain points for gradient calculation
    x_res, t_res = pde.sample_domain(100)
    x_res = torch.tensor(x_res, dtype=torch.float32)
    t_res = torch.tensor(t_res, dtype=torch.float32)
    
    x_init, t_init, u_init = pde.sample_initial(50)
    x_init = torch.tensor(x_init, dtype=torch.float32)
    t_init = torch.tensor(t_init, dtype=torch.float32)
    u_init = torch.tensor(u_init, dtype=torch.float32)

    for n_qubits in n_qubits_list:
        results[n_qubits] = {}
        for n_layers in n_layers_list:
            gradients = []
            for trial in range(n_trials):
                # Re-initialize model
                model = model_class(
                    layers=[2, 8, n_qubits, 1], # dummy layers config
                    n_qubits=n_qubits,
                    n_vqc_layers=n_layers,
                    vqc_position="hidden"
                )
                
                # Zero out gradients
                model.zero_grad()
                
                # Compute loss
                u_pred_init = model(x_init, t_init)
                loss_data = torch.mean((u_pred_init - u_init)**2)
                
                # Enable grad for derivative computation
                with torch.set_grad_enabled(True):
                    x_res_g = x_res.clone().requires_grad_(True)
                    t_res_g = t_res.clone().requires_grad_(True)
                    u_res, u_x, u_t, u_xx = compute_derivatives(model, x_res_g, t_res_g)
                    
                    if "Heat" in pde_name:
                        residual = u_t - pde.alpha * u_xx
                    elif "Burgers" in pde_name:
                        residual = u_t + u_res * u_x - pde.nu * u_xx
                    loss_residual = torch.mean(residual**2)
                    
                loss = loss_data + loss_residual
                loss.backward()
                
                vqc_grad = model.vqc_layer.weights.grad
                if vqc_grad is not None:
                    # Flatten the gradient and take the first element to look at its distribution
                    gradients.append(vqc_grad.flatten()[0].item())
                    
            if len(gradients) > 0:
                results[n_qubits][n_layers] = {
                    "mean": np.mean(gradients),
                    "var": np.var(gradients)
                }
    return results


# 4. Explainable AI (XAI) Analysis
def analyze_feature_sensitivity(model, pde, grid_size=30):
    """
    Computes gradients of output u w.r.t input variables x and t across a grid
    to map which spatio-temporal features the model is most sensitive to.
    """
    x_vals = np.linspace(pde.x_min, pde.x_max, grid_size)
    t_vals = np.linspace(pde.t_min, pde.t_max, grid_size)
    
    x_grid, t_grid = np.meshgrid(x_vals, t_vals)
    x_flat = x_grid.flatten()[:, None]
    t_flat = t_grid.flatten()[:, None]
    
    x_t = torch.tensor(x_flat, dtype=torch.float32, requires_grad=True)
    t_t = torch.tensor(t_flat, dtype=torch.float32, requires_grad=True)
    
    u = model(x_t, t_t)
    
    # Compute gradients w.r.t inputs
    grads = torch.autograd.grad(
        u, [x_t, t_t],
        grad_outputs=torch.ones_like(u),
        create_graph=False,
        retain_graph=False
    )
    
    u_x_sensitivity = torch.abs(grads[0]).detach().numpy().reshape(grid_size, grid_size)
    u_t_sensitivity = torch.abs(grads[1]).detach().numpy().reshape(grid_size, grid_size)
    u_val = u.detach().numpy().reshape(grid_size, grid_size)
    
    return x_grid, t_grid, u_val, u_x_sensitivity, u_t_sensitivity
