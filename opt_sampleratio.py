import numpy as np
import scipy.optimize as optimize
import matplotlib.pyplot as plt
from opt_funcs import *
import pandas as pd

#PNCE with data noise (p_n = p_d = N(0,1))
def pnce_standard(alpha, data, X, Y, nu, b, mu=0., v=1.):
    n, d = X.shape[0], X.shape[1]
    theta, c = alpha[0:-1].reshape([1, d]), alpha[-1]
    
    pnX = np.exp(-np.power(X.flatten() - mu, 2.) / (2. * v)) / np.sqrt(2 * np.pi * v)
    pnY = np.exp(-np.power(Y.flatten() - mu, 2.) / (2. * v)) / np.sqrt(2 * np.pi * v)
    pmX = np.exp(-np.sum(np.power((X - theta), 2.), axis=1)/2. - c)    
    pmY = np.exp(-np.sum(np.power((Y - theta), 2.), axis=1)/2. - c)
    
    f0X, f0Y = pmX / (pmX + nu*pnX), pmY / (pmY + nu*pnY)
    f1X, f1Y = 1. - f0X, 1. - f0Y
   
    J1 = np.sum(np.power(f0X, b)) + np.sum(np.power(f1Y, b))
    J2 = np.sum(np.power(f0X, 1.+b)) + np.sum(np.power(f1X, 1.+b))
    J3 = np.sum(np.power(f0Y, 1.+b)) + np.sum(np.power(f1Y, 1.+b))
    func = (-J1 / b + (J2 + J3)/(1. + b)) / n

    gmX, gmY = grad_logdensity(alpha, data, X), grad_logdensity(alpha, data, Y)
    grad1 = np.sum(np.reshape(np.power(f0X, b) * f1X, [-1,1]) * gmX, axis=0) - np.sum(np.reshape(np.power(f1Y, b) * f0Y, [-1,1]) * gmY, axis=0)
    grad2 = np.sum(np.reshape(np.power(f0X, 1.+b) * f1X, [-1,1]) * gmX, axis=0) - np.sum(np.reshape(np.power(f1X, 1.+b) * f0X, [-1,1]) * gmX, axis=0)
    grad3 = np.sum(np.reshape(np.power(f0Y, 1.+b) * f1Y, [-1,1]) * gmY, axis=0) - np.sum(np.reshape(np.power(f1Y, 1.+b) * f0Y, [-1,1]) * gmY, axis=0)
    
    return func, (-grad1 + grad2 + grad3) / n

# --- Experiment settings ---
n_trials = 100
data, n, d = 1, 500, 1
opt = 'BFGS'
nu_list = [1, 3, 5, 7, 10, 15, 20] 
xo_mean, tst, b_pnce, e = 3., 0., 1.0, 5. 
gamma_list = [1, 3, 5] 

print(f"Start Simulation: {n_trials} trials per contamination ratio\nOutlier Ratios: {nu_list}\nOutlier Location: {xo_mean}")

# Partition function for bp_n^opt
Z_dict = {g: partion_func_b(g, lam=1.0) for g in gamma_list}

# Table for storing results
result_same, results_opt = {'mean': [], 'std': []}, {'mean': [], 'std': []}
results_custom = {g: {'mean': [], 'std': []} for g in gamma_list}

# --- Main Simulation Loop ---
for nu in nu_list:
    print(f"Processing nu={nu} ...")
    tmp_errs_same, tmp_errs_opt = [], []
    tmp_errs_custom = {g: [] for g in gamma_list}
    no = int(n * e / 100.)
    
    for _ in range(n_trials):
        X = np.concatenate((np.random.normal(tst, 1., size=(n - no, 1)), np.random.normal(xo_mean, .1, size=(no, 1))))
        np.random.shuffle(X)
        alpha0 = np.random.normal(size=(d+1))

        # 1. Data Noise
        Y_same = np.random.normal(tst, 1., size=(int(nu*n), 1))
        init_res = optimize.minimize(pnce_standard, alpha0, args=(data, X, Y_same, nu, 0.1, tst, 1.0), jac=True, method=opt)
        res = optimize.minimize(pnce_standard, init_res.x, args=(data, X, Y_same, nu, b_pnce, tst, 1.0), jac=True, method=opt)
        tmp_errs_same.append(np.linalg.norm(res.x[0:-1] - tst) / np.sqrt(d))

        # 2. Optimal Noise
        Y_opt, mu_opt, v_opt = pnopt_sampling(X, 1.0, nu)
        init_res = optimize.minimize(pnce_opt, alpha0, args=(data, X, Y_opt, nu, 0.1, mu_opt, v_opt), jac=True, method=opt)
        res = optimize.minimize(pnce_opt, init_res.x, args=(data, X, Y_opt, nu, b_pnce, mu_opt, v_opt), jac=True, method=opt)
        tmp_errs_opt.append(np.linalg.norm(res.x[0:-1] - tst) / np.sqrt(d))

        # 3. Proposed Noise (bp_n^opt)
        for g in gamma_list:
            raw_samples = slice_sampler(lambda x: log_bpnopt(x, g, 1.0), x_init=0.01, n_samples=int(nu*n)//2, w=1.0)
            Y_gamma = np.concatenate([np.abs(raw_samples), -np.abs(raw_samples)]).reshape(-1, 1)
            np.random.shuffle(Y_gamma)
            
            init_res = optimize.minimize(pnce_bopt, alpha0, args=(data, X, Y_gamma, nu, 0.1, g, 1.0, Z_dict[g]), jac=True, method=opt)
            res = optimize.minimize(pnce_bopt, init_res.x, args=(data, X, Y_gamma, nu, b_pnce, g, 1.0, Z_dict[g]), jac=True, method=opt)
            tmp_errs_custom[g].append(np.linalg.norm(res.x[0:-1] - tst) / np.sqrt(d))

    result_same['mean'].append(np.mean(tmp_errs_same))
    result_same['std'].append(np.std(tmp_errs_same))
    results_opt['mean'].append(np.mean(tmp_errs_opt))
    results_opt['std'].append(np.std(tmp_errs_opt))
    for g in gamma_list:
        results_custom[g]['mean'].append(np.mean(tmp_errs_custom[g]))
        results_custom[g]['std'].append(np.std(tmp_errs_custom[g]))

plt.figure(figsize=(8, 6))
same_m, same_s = np.array(result_same['mean']), np.array(result_same['std'])
plt.plot(nu_list, same_m, marker='o', color='dimgrey', linestyle='--', label=r'Data Noise ($p_{\mathrm{n}}=p_{\mathrm{d}}$)')
plt.fill_between(nu_list, same_m - same_s, same_m + same_s, color='dimgrey', alpha=0.15)

opt_m, opt_s = np.array(results_opt['mean']), np.array(results_opt['std'])
plt.plot(nu_list, opt_m, marker='D', color='black', linestyle='--', label=r'Optimal Noise ($p_{\mathrm{n}}^{\mathrm{opt}}$) ($\lambda=0$)')
plt.fill_between(nu_list, opt_m - opt_s, opt_m + opt_s, color='black', alpha=0.1)

markers, colors = {1: 'o', 3: 's', 5: '^'}, {1: 'blue', 3: 'green', 5: 'red'}
for g in gamma_list:
    m_arr, s_arr = np.array(results_custom[g]['mean']), np.array(results_custom[g]['std'])
    plt.plot(nu_list, m_arr, marker=markers[g], color=colors[g], label=rf'Proposed ($\bar{{p}}_{{\mathrm{{n}}}}^{{\mathrm{{opt}}}}$, $\lambda=1$, $\beta={g}$)')
    plt.fill_between(nu_list, m_arr - s_arr, m_arr + s_arr, color=colors[g], alpha=0.15)

plt.tick_params(labelsize=16)
plt.xlabel(r'Noise sample ratio $\nu$', fontsize=20)
plt.ylabel('Error', fontsize=20)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper left', fontsize='medium')
plt.xticks(nu_list) 
plt.show()

# summarize results in a table
table_data = {}
columns = [f"{nu}" for nu in nu_list]

def format_res(mean_list, std_list):
    return [f"{m:.4f} ± {s:.4f}" for m, s in zip(mean_list, std_list)]

table_data['Data Noise'] = format_res(result_same['mean'], result_same['std'])
table_data['Optimal Noise'] = format_res(results_opt['mean'], results_opt['std'])
for g in gamma_list:
    table_data[f'Proposed (beta={g})'] = format_res(results_custom[g]['mean'], results_custom[g]['std'])

df = pd.DataFrame.from_dict(table_data, orient='index', columns=columns)
df.index.name = 'Method \\ noise sample ratio (nu)'
print(df) 