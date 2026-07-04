import numpy as np
from scipy.integrate import solve_ivp

class HeatEquation1D:
    def __init__(self, alpha=0.1, L=1.0, T=1.0):
        self.alpha = alpha
        self.L = L
        self.T = T
        self.x_min, self.x_max = -L, L
        self.t_min, self.t_max = 0.0, T

    def initial_condition(self, x):
        """Initial condition u(x, 0) = sin(np.pi*x/L) + 0.5*sin(3*np.pi*x/L)"""
        return np.sin(np.pi * x / self.L) + 0.5 * np.sin(3 * np.pi * x / self.L)

    def exact_solution(self, x, t):
        """Analytical solution using Fourier series expansion"""
        term1 = np.exp(-self.alpha * (np.pi / self.L)**2 * t) * np.sin(np.pi * x / self.L)
        term2 = 0.5 * np.exp(-self.alpha * (3 * np.pi / self.L)**2 * t) * np.sin(3 * np.pi * x / self.L)
        return term1 + term2

    def sample_domain(self, n_collocation):
        """Sample collocation points inside the domain"""
        x = np.random.uniform(self.x_min, self.x_max, (n_collocation, 1))
        t = np.random.uniform(self.t_min, self.t_max, (n_collocation, 1))
        return x, t

    def sample_boundary(self, n_boundary):
        """Sample boundary condition points u(-L, t) = u(L, t) = 0"""
        t = np.random.uniform(self.t_min, self.t_max, (n_boundary, 1))
        x_left = np.full((n_boundary // 2, 1), self.x_min)
        x_right = np.full((n_boundary - n_boundary // 2, 1), self.x_max)
        x = np.vstack([x_left, x_right])
        t = np.vstack([t[:n_boundary // 2], t[n_boundary // 2:]])
        u = np.zeros_like(x)
        return x, t, u

    def sample_initial(self, n_initial):
        """Sample initial condition points u(x, 0)"""
        x = np.random.uniform(self.x_min, self.x_max, (n_initial, 1))
        t = np.zeros_like(x)
        u = self.initial_condition(x)
        return x, t, u


class BurgersEquation1D:
    def __init__(self, nu=0.01 / np.pi, L=1.0, T=1.0):
        self.nu = nu
        self.L = L
        self.T = T
        self.x_min, self.x_max = -L, L
        self.t_min, self.t_max = 0.0, T

    def initial_condition(self, x):
        """Initial condition u(x, 0) = -sin(np.pi*x/L)"""
        return -np.sin(np.pi * x / self.L)

    def exact_solution(self, x, t):
        """
        Computes high-fidelity numerical solution to Burgers' equation using Method of Lines
        with central difference discretization in space and RK45 integration in time.
        """
        x_flat = np.atleast_1d(x).flatten()
        t_flat = np.atleast_1d(t).flatten()
        
        Nx = 500
        dx = (self.x_max - self.x_min) / (Nx - 1)
        grid_x = np.linspace(self.x_min, self.x_max, Nx)
        
        u0 = self.initial_condition(grid_x)
        
        def odesys(time, u):
            dudt = np.zeros_like(u)
            dudt[0] = 0.0
            dudt[-1] = 0.0
            
            u_x = (u[2:] - u[:-2]) / (2 * dx)
            u_xx = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dx**2)
            dudt[1:-1] = -u[1:-1] * u_x + self.nu * u_xx
            return dudt
        
        t_unique = np.unique(t_flat)
        sol = solve_ivp(odesys, [self.t_min, self.t_max], u0, t_eval=t_unique, method='RK45', rtol=1e-8, atol=1e-10)
        
        u_exact = np.zeros_like(x_flat)
        for i, (xi, ti) in enumerate(zip(x_flat, t_flat)):
            t_idx = np.abs(sol.t - ti).argmin()
            u_exact[i] = np.interp(xi, grid_x, sol.y[:, t_idx])
            
        return u_exact.reshape(x.shape)

    def sample_domain(self, n_collocation):
        x = np.random.uniform(self.x_min, self.x_max, (n_collocation, 1))
        t = np.random.uniform(self.t_min, self.t_max, (n_collocation, 1))
        return x, t

    def sample_boundary(self, n_boundary):
        t = np.random.uniform(self.t_min, self.t_max, (n_boundary, 1))
        x_left = np.full((n_boundary // 2, 1), self.x_min)
        x_right = np.full((n_boundary - n_boundary // 2, 1), self.x_max)
        x = np.vstack([x_left, x_right])
        t = np.vstack([t[:n_boundary // 2], t[n_boundary // 2:]])
        u = np.zeros_like(x)
        return x, t, u

    def sample_initial(self, n_initial):
        x = np.random.uniform(self.x_min, self.x_max, (n_initial, 1))
        t = np.zeros_like(x)
        u = self.initial_condition(x)
        return x, t, u
