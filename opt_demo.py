import numpy as np
import scipy.optimize as optimize
from opt_funcs import *

# 1-dimensional Normal data
data = int(1)

# number of data samples
n = 500

# data dimension
d = 1

# Optimization method
opt = 'BFGS'

# outlier ratio
e = 5.

# number of outliers
no = int(n * e / 100.)

# cenert of outliers
xo_mean = 3.

# tute mean
tst = 0.

# PNCE hyper parameter 
b = 1.
# RNCE hyper parameter
r = 1.
# TNCE hyper parameter
t = 1.

# sample ratio ny/n
nu = 5.

# The parameter which controls the tail behavior of the noise distribution for bp_n^opt.
gamma = 2.0

# The parameter which controls the balance between p_n^opt and heavy-tailed components in the noise distribution for bp_n^opt.
lam = 1.0

# data generation
X_clean = np.random.normal(loc=0., scale=1., size=(n-no, d))
Xo = np.random.normal(loc=xo_mean, scale=.1, size=(no, d))
X = np.concatenate((X_clean, Xo))
np.random.shuffle(X)

alpha0 = np.random.normal(size=(d+1))

# sampling procedure for p_n^opt
Y_opt, _, _ = pnopt_sampling(X, v=1., nu=nu)
np.random.shuffle(Y_opt)

# sampling procedure for bp_n^opt
# The entire sample is constructed by sign inversion based on the symmetry of bpnce. 
n_total = int(nu * n)
n_half = n_total // 2
log_target = lambda x: log_bpnopt(x, gamma=gamma, lam=lam)
raw_samples = slice_sampler(log_target, x_init=0.1, n_samples=n_half, w=1.0)
right_half = np.abs(raw_samples)
left_half = -right_half
Y_gamma = np.concatenate([right_half, left_half]).reshape(-1, 1)
np.random.shuffle(Y_gamma)

Z_gamma = partion_func_b(gamma, lam=lam)

# sampling procedure for hp_n^opt
log_target_h = lambda x: log_hpnopt(x, gamma=gamma, lam=lam)
raw_samples_h = slice_sampler(log_target_h, x_init=0.1, n_samples=n_half, w=1.0)
right_half_h = np.abs(raw_samples_h)
left_half_h = -right_half_h
Y_hgamma = np.concatenate([right_half_h, left_half_h]).reshape(-1, 1)
np.random.shuffle(Y_hgamma)

Z_hgamma = partion_func_h(gamma, lam=lam)


# optimization procedure for p_n^opt and bp_n^opt with PNCE
init_res_opt = optimize.minimize(pnce_opt, alpha0, args=(data, X, Y_opt, nu, 0.1, 0.0, 1.0), jac=True, method=opt)
res_opt = optimize.minimize(pnce_opt, init_res_opt.x, args=(data, X, Y_opt, nu, b, 0.0, 1.0), jac=True, method=opt)

init_res_gamma = optimize.minimize(pnce_bopt, alpha0, args=(data, X, Y_gamma, nu, 0.1, gamma, lam, Z_gamma), jac=True, method=opt)
res_gamma = optimize.minimize(pnce_bopt, init_res_gamma.x, args=(data, X, Y_gamma, nu, b, gamma, lam, Z_gamma), jac=True, method=opt)

init_res_hgamma = optimize.minimize(pnce_hopt, alpha0, args=(data, X, Y_hgamma, nu, 0.1, gamma, lam, Z_hgamma), jac=True, method=opt)
res_hgamma = optimize.minimize(pnce_hopt, init_res_hgamma.x, args=(data, X, Y_hgamma, nu, b, gamma, lam, Z_hgamma), jac=True, method=opt)

# optimization procedure for p_n^opt and bp_n^opt with RNCE
init_res_opt_r = optimize.minimize(rnce_opt, alpha0, args=(data, X, Y_opt, nu, 0.1, 0.0, 1.0), jac=True, method=opt)
res_opt_r = optimize.minimize(rnce_opt, init_res_opt_r.x, args=(data, X, Y_opt, nu, r, 0.0, 1.0), jac=True, method=opt)

init_res_gamma_r = optimize.minimize(rnce_bopt, alpha0, args=(data, X, Y_gamma, nu, 0.1, gamma, lam, Z_gamma), jac=True, method=opt)
res_gamma_r = optimize.minimize(rnce_bopt, init_res_gamma_r.x, args=(data, X, Y_gamma, nu, r, gamma, lam, Z_gamma), jac=True, method=opt)

# optimization procedure for p_n^opt and bp_n^opt with TNCE
init_res_opt_t =optimize.minimize(tnce_opt, alpha0, args=(data, X, Y_opt, nu, 0.1, 0.0, 1.0), jac = True, method=opt)
res_opt_t = optimize.minimize(tnce_opt, init_res_opt_t.x, args=(data, X, Y_opt, nu, t, 0.0, 1.0), jac=True, method=opt)

init_res_gamma_t = optimize.minimize(tnce_bopt, alpha0, args=(data, X, Y_gamma, nu, 0.1, gamma, lam, Z_gamma), jac=True, method=opt)
res_gamma_t = optimize.minimize(tnce_bopt, init_res_gamma_t.x, args=(data, X, Y_gamma, nu, t, gamma, lam, Z_gamma), jac=True, method=opt)


error_opt = np.linalg.norm(res_opt.x[0:d] - tst)
error_gamma = np.linalg.norm(res_gamma.x[0:d] - tst)
error_hgamma = np.linalg.norm(res_hgamma.x[0:d] - tst)
error_opt_r = np.linalg.norm(res_opt_r.x[0:d] - tst)
error_gamma_r = np.linalg.norm(res_gamma_r.x[0:d] - tst)
error_opt_t = np.linalg.norm(res_opt_t.x[0:d] - tst)
error_gamma_t = np.linalg.norm(res_gamma_t.x[0:d] - tst)

print(f"Error for p_n^opt with PNCE: {error_opt:.4f}")
print(f"Error for bp_n^opt with PNCE: {error_gamma:.4f}")
print(f"Error for hp_n^opt with PNCE: {error_hgamma:.4f}")
print(f"Error for p_n^opt with RNCE: {error_opt_r:.4f}")
print(f"Error for bp_n^opt with RNCE: {error_gamma_r:.4f}")
print(f"Error for p_n^opt with TNCE: {error_opt_t:.4f}")
print(f"Error for bp_n^opt with TNCE: {error_gamma_t:.4f}")






