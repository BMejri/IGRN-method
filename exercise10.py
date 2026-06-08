"""
    Iteratively Regularized Gauss-Newton (IGRN) method
    Author: Bochra Mejri 
    Lecture: Regularization Theory: From Functional Analysis to Machine Learning 
    Level: Master students
    University of Vienna - Nov 2025
"""

import numpy as np
import matplotlib.pyplot as plt

# random number with fixed seed
np.random.seed(2)

# -----------------------------
# FEM 1D c-example 
# -----------------------------
def Forward(x, f, nele):
    """
        Example 1.1.1: c-example
        Solve -y"(s) + x(s) y(s) = f(s) for s in (0,1) with Dirichlet BCs y(0) = y(1) = 0
        Discretization using linear splines on a uniform grid of (nele + 1) nodes 
        Inputs: 
            x     : function - coefficient function x(s)
            f     : function - right-hand side f(s)
            nele  : int - number of elements  
        Outputs: 
            nodes : ndarray - mesh nodes in (0,1)    
            y     : ndarray - FEM solution at nodes y(s)  
    """
    # Mesh Parameters
    h = 1.0 / nele                                                 # element size
    nodes = np.linspace(0.0, 1.0, nele+1)                          # mesh points

    # Local matrices 
    Ke = (1.0/h) * np.array([[1.0, -1.0], [-1.0, 1.0]])             # local stiffness matrix 
    Me = (h/6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])               # local mass matrix 

    # Global matrices 
    K = np.zeros((nele+1, nele+1))                                  # stiffness matrix  
    M = np.zeros((nele+1, nele+1))                                  # mass matrix 
    F = np.zeros(nele+1)                                            # load vector
    
    # Assembly loop 
    for e in range(nele):
        smid = 0.5 * (nodes[e] + nodes[e+1])                        # midpoint
        K[e:e+2, e:e+2] += Ke
        M[e:e+2, e:e+2] += x(smid) * Me 
        F[e:e+2] += f(smid) * (h/2.0) * np.array([1.0, 1.0])

    # Solve system with Dirichlet BCs
    G = K + M 
    y_int = np.linalg.solve(G[1:-1, 1:-1], F[1:-1])
    y = np.hstack(([0.0], y_int, [0.0]))

    return nodes, y 

# -----------------------------
# IRGN algorithm 
# -----------------------------
def IRGN(x0, f, y_obs, nele, delta, max_iter):
    """
        Iteratively Regularized Gauss-Newton (IRGN) algorithm 
        to estimate the coefficient x(s) from observed data yobs 
        Inputs : 
            x0       : ndarray - initial guess for the coefficient x(s) at nodal 
            f        : function - right-hand side function f(s)
            y_obs    : ndarray - noisy observation at interior nodes   
            nele     : int - number of finite elements 
            delta    : float - noise level 
            max_iter : int - maximum number of iterations 
        Outputs :
            nodes    : ndarray - mesh nodes in (0,1)
            xk_vec   : ndarray - IRGN solution at nodes
            history  : dict with residual norms and update norms
    """ 
    # Mesh 
    nodes = np.linspace(0, 1.0, nele+1)
    sint = nodes[1:-1]       

    # Initial guess 
    xk_vec = x0.copy()

    # dictionary
    hist = {"resid_norm": [], "upd_norm": []}

    # discrepancy parameter
    tau = 1.1

    # Iteration loop 
    for k in range(max_iter):
        # Forward
        xk_func = lambda s: np.interp(s, nodes, xk_vec)
        _, yk = Forward(xk_func, f, nele)

        # Residu 
        resid_vec = yk[1:-1] - y_obs
        resid_norm = np.linalg.norm(resid_vec)
        hist["resid_norm"].append(resid_norm)

        # Adjoint
        resid_func = lambda s: np.interp(s, sint, resid_vec)
        _, pk = Forward(xk_func, resid_func, nele)

        # Gradient 
        grad = - yk[1:-1] * pk[1:-1]

        # Hessian (F'*F + alpha*I)
        H = np.zeros((nele-1, nele-1))
        eps = 1e-4
        for i in range(nele-1):
            x_pert = xk_vec.copy()
            x_pert[i+1] += eps
            x_pert_func = lambda s: np.interp(s, nodes, x_pert)
            _, y_pert = Forward(x_pert_func, f, nele)
            H[:, i] = (y_pert[1:-1] - yk[1:-1]) / eps
    
        H = H.T @ H 

        # Tikhonov regularization
        alpha = .5 / (k+1.)
        H += alpha * np.eye(nele-1)
        grad += alpha*(xk_vec[1:-1]-x0[1:-1])

        # Solve dx 
        dx = -np.linalg.solve(H, grad)

        # update 
        xk_new = xk_vec.copy()
        xk_new[1:-1] += dx  
        xk_upd = np.maximum(xk_new, 0.0)

        xk_norm = np.linalg.norm(xk_upd - xk_vec)
        hist["upd_norm"].append(xk_norm)
        print(f"iter {k:2d}  alpha={alpha:.2e} resid_norm={resid_norm:.3e} ||update||={xk_norm:.3e}")

        xk_vec = xk_upd 

        if resid_norm <= tau * delta:
            print(f"Stopping by Morozov: iteration {k}, resid_norm={resid_norm:.3e}")
            break 
        
    return nodes, xk_vec, hist  

# -----------------------------
# Example 
# -----------------------------
nele = 50
x0 = np.ones(nele+1)
x_true = lambda s: 1.0 + s 
f = lambda s: (np.pi**2 + 1.0 + s) * np.sin(np.pi * s)
delta = 0.01

nodes , y_true = Forward(x_true, f, nele) 
y_obs = y_true[1:-1] + delta * np.std(y_true[1:-1]) * np.random.randn(nele - 1)
nodes, x_rec, hist = IRGN(x0, f, y_obs, nele, delta, max_iter = 1000)

# Plot results
smid = 0.5*(nodes[:-1] + nodes[1:])
plt.plot(smid, x_true(smid), 'k--', label='True x(s)')
plt.plot(nodes, x_rec, 'r-', label='Reconstructed x(s)')
plt.xlabel("s")
plt.ylabel("x(s)")
plt.legend()
plt.grid(True)
plt.title("IRGN reconstruction")
plt.show()   

plt.semilogy(hist["resid_norm"], '-o', label='residual norm')
plt.semilogy(hist["upd_norm"], '-x', label='update norm')
plt.xlabel('iteration')
plt.ylabel('norm')
plt.legend()
plt.grid(True)
plt.show()
