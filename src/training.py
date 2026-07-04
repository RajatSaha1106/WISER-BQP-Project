import torch
import torch.nn as nn
import numpy as np
import time

def compute_derivatives(model, x, t):
    """
    Computes first and second derivatives of the model output u w.r.t x and t
    using PyTorch's automatic differentiation.
    """
    # Force requires_grad to True
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    
    u = model(x, t)
    
    # Compute u_x and u_t
    grads = torch.autograd.grad(
        u, [x, t], 
        grad_outputs=torch.ones_like(u), 
        create_graph=True, 
        retain_graph=True
    )
    u_x = grads[0]
    u_t = grads[1]
    
    # Compute u_xx
    u_xx = torch.autograd.grad(
        u_x, x, 
        grad_outputs=torch.ones_like(u_x), 
        create_graph=True, 
        retain_graph=True
    )
    u_xx = u_xx[0]
    
    return u, u_x, u_t, u_xx


class PINNTrainer:
    def __init__(self, model, pde_model, lr=0.01, lambda_data=1.0, lambda_res=1.0):
        self.model = model
        self.pde = pde_model
        self.lr = lr
        self.lambda_data = lambda_data
        self.lambda_res = lambda_res
        
        # Use Adam optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_history = []
        self.l2_history = []
        self.res_history = []

    def train_step(self, n_collocation=200, n_initial=100, n_boundary=100):
        self.optimizer.zero_grad()
        
        # 1. Sample data points and convert to tensors
        # Collocation points (internal to domain)
        x_res, t_res = self.pde.sample_domain(n_collocation)
        x_res = torch.tensor(x_res, dtype=torch.float32)
        t_res = torch.tensor(t_res, dtype=torch.float32)
        
        # Initial points
        x_init, t_init, u_init = self.pde.sample_initial(n_initial)
        x_init = torch.tensor(x_init, dtype=torch.float32)
        t_init = torch.tensor(t_init, dtype=torch.float32)
        u_init = torch.tensor(u_init, dtype=torch.float32)
        
        # Boundary points
        x_bound, t_bound, u_bound = self.pde.sample_boundary(n_boundary)
        x_bound = torch.tensor(x_bound, dtype=torch.float32)
        t_bound = torch.tensor(t_bound, dtype=torch.float32)
        u_bound = torch.tensor(u_bound, dtype=torch.float32)

        # 2. Initial and Boundary Condition Losses
        u_pred_init = self.model(x_init, t_init)
        u_pred_bound = self.model(x_bound, t_bound)
        
        loss_init = torch.mean((u_pred_init - u_init)**2)
        loss_bound = torch.mean((u_pred_bound - u_bound)**2)
        loss_data = loss_init + loss_bound

        # 3. Physics Residual Loss
        u_res, u_x, u_t, u_xx = compute_derivatives(self.model, x_res, t_res)
        
        # Check equation type to compute proper residual
        # Check class name instead of isinstance to avoid circular import issues or hard-coding
        class_name = self.pde.__class__.__name__
        if "Heat" in class_name:
            # u_t - alpha * u_xx = 0
            residual = u_t - self.pde.alpha * u_xx
        elif "Burgers" in class_name:
            # u_t + u * u_x - nu * u_xx = 0
            residual = u_t + u_res * u_x - self.pde.nu * u_xx
        else:
            raise ValueError(f"Unknown PDE model: {class_name}")
            
        loss_residual = torch.mean(residual**2)

        # 4. Total Loss and backpropagation
        total_loss = self.lambda_data * loss_data + self.lambda_res * loss_residual
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss.item(), loss_data.item(), loss_residual.item()

    def evaluate_l2(self, n_eval=1000):
        """Computes the relative L2 error against the exact solution."""
        # Create a grid for evaluation
        # For simplicity, sample uniform random points on the domain
        x_eval, t_eval = self.pde.sample_domain(n_eval)
        u_exact = self.pde.exact_solution(x_eval, t_eval)
        
        x_eval_t = torch.tensor(x_eval, dtype=torch.float32)
        t_eval_t = torch.tensor(t_eval, dtype=torch.float32)
        
        with torch.no_grad():
            u_pred = self.model(x_eval_t, t_eval_t).numpy()
            
        # Relative L2 error
        l2_diff = np.sqrt(np.sum((u_pred - u_exact)**2))
        l2_exact = np.sqrt(np.sum(u_exact**2))
        
        # Avoid division by zero
        if l2_exact < 1e-8:
            return np.sqrt(np.mean((u_pred - u_exact)**2))
        return l2_diff / l2_exact

    def fit(self, epochs, n_collocation=200, n_initial=100, n_boundary=100, log_interval=100):
        start_time = time.time()
        for epoch in range(1, epochs + 1):
            loss, loss_data, loss_res = self.train_step(n_collocation, n_initial, n_boundary)
            
            # Record statistics periodically
            if epoch == 1 or epoch % 10 == 0:
                l2_error = self.evaluate_l2()
                self.loss_history.append((epoch, loss))
                self.l2_history.append((epoch, l2_error))
                self.res_history.append((epoch, loss_res))
                
            if epoch % log_interval == 0 or epoch == 1:
                l2_error = self.evaluate_l2()
                elapsed = time.time() - start_time
                print(f"Epoch {epoch:5d} | Loss: {loss:.6f} | Data Loss: {loss_data:.6f} | "
                      f"Res Loss: {loss_res:.6f} | L2 Error: {l2_error:.6f} | Time: {elapsed:.2f}s")
                start_time = time.time()
        
        return self.loss_history, self.res_history, self.l2_history
