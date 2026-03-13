import numpy as np
from scipy.integrate import quad

#PNCE with p_n^opt and bp_n^opt for 1-dimensional Normal data

myeps = 1e-15
# Slice Sampling implementation for sampling from a log target function
def slice_sampler(log_target_func, x_init, n_samples, w=1.0, max_steps=1000):
    samples = np.zeros(n_samples)
    x = x_init
    for i in range(n_samples):
        current_log_prob = log_target_func(x)
        z = current_log_prob - np.random.exponential(1.0)
        
        u = np.random.uniform(0, 1)
        L = x - w * u
        R = L + w
        
        j = 0
        while j < max_steps and log_target_func(L) > z:
            L -= w
            j += 1
        j = 0
        while j < max_steps and log_target_func(R) > z:
            R += w
            j += 1
            
        while True:
            x_prop = np.random.uniform(L, R)
            log_prob_prop = log_target_func(x_prop)
            
            if log_prob_prop > z:
                x = x_prop
                break
            else:
                if x_prop < x:
                    L = x_prop
                else:
                    R = x_prop
        samples[i] = x
    return samples

# Logarithmic target function for bp_n^opt when data dist is N(0,1)
def log_bpnopt(X, gamma, lam):
    if lam == 0.0:
        val = np.abs(X) * np.exp(-X**2/2) / 2
        return np.log(val + myeps)
    else:
        term1 = (X**2 * np.exp(-X**2)) / 4
        term2 = (np.abs(X)**gamma * np.exp(-X**2/2)) / (np.pi * np.sqrt(2))
        return np.log(np.sqrt(term1 + lam*term2))

# Logarithmic target function for hp_n^opt when data dist is N(0,1)   
def log_hpnopt(X, gamma=1.0, lam=1.0):
    if lam == 0.0:
        val = np.abs(X)**gamma * np.exp(-X**2/2) / 2
        return np.log(val + myeps)
    else:
        term1 = np.abs(X)**gamma * np.exp(-X**2/2) / 2
        term2 = (np.abs(X) * np.exp(-X**2/2) / 2)
        return np.log(np.maximum(term1, lam*term2))
# Partition function for bp_n^opt
def partion_func_b(gamma, lam):
    if lam == 0.0:
        return 1.0
    else :
        integrand = lambda x: np.sqrt((x**2 * np.exp(-x**2)) / 4 + lam*(np.abs(x)**gamma * np.exp(-x**2/2)) / (np.pi * np.sqrt(2)))
        Z, _ = quad(integrand, -np.inf, np.inf)
    return Z
# Partition function for hp_n^opt
def partion_func_h(gamma, lam):
    if lam == 0.0:
        integrand = lambda x: (np.abs(x)**gamma * np.exp(-x**2/2)) / 2
        Z, _ = quad(integrand, -np.inf, np.inf)
        return Z
    else:
        integrand = lambda x: np.maximum((np.abs(x)**gamma * np.exp(-x**2/2)) / 2, lam*(np.abs(x) * np.exp(-x**2/2) / 2))
        Z, _ = quad(integrand, -np.inf, np.inf)
    return Z

# Sampling implementation for p_n^opt when data dist is N(0,1) using inverse function method
def pnopt_sampling(X, v, nu):
    n = X.shape[0]
    mu = 0.
    u = np.random.uniform(0, 1, int(nu*n))
    Y = np.zeros_like(u)
    
    mask_neg = u < 0.5
    u_neg = u[mask_neg]
    Y[mask_neg] = -np.sqrt(-2 * v * np.log(2 * u_neg)) + mu
    
    mask_pos = ~mask_neg
    u_pos = u[mask_pos]
    Y[mask_pos] = np.sqrt(-2 * v * np.log(2 * (1 - u_pos))) + mu
    return Y.reshape(-1, 1), mu, v

# Gradient of the log density function for p_m^0
def grad_logdensity(alpha, data, X):
    n = X.shape[0]        
    d = X.shape[1] 
    if data==1:
        theta = alpha[0:-1].reshape([1, d])
        gm = np.concatenate([X - theta, -np.ones(shape=(n,1))], axis=1)
    return gm

# model function to compute bp_n^opt and p_m^0 for given parameters
def bpnopt_model(alpha, data, X, Y, gamma, lam, Z_gamma):
    n = X.shape[0]    
    d = X.shape[1]
    
    theta = alpha[0:-1].reshape([1, d])
    c = alpha[-1]
    
    pnX = np.exp(log_bpnopt(X.flatten(), gamma, lam)) / Z_gamma
    pnY = np.exp(log_bpnopt(Y.flatten(), gamma, lam)) / Z_gamma
    
    pmX = np.exp(-np.sum(np.power((X - theta), 2.), axis=1)/2. - c)    
    pmY = np.exp(-np.sum(np.power((Y - theta), 2.), axis=1)/2. - c)
    
    return pnX, pnY, pmX, pmY

# model function to compute hp_n^opt and p_m^0 for given parameters
def hpnopt_model(alpha, data, X, Y, gamma, lam, Z_hgamma):
    n = X.shape[0]    
    d = X.shape[1]
    
    theta = alpha[0:-1].reshape([1, d])
    c = alpha[-1]
    
    pnX = np.exp(log_hpnopt(X.flatten(), gamma, lam)) / Z_hgamma
    pnY = np.exp(log_hpnopt(Y.flatten(), gamma, lam)) / Z_hgamma
    pmX = np.exp(-np.sum(np.power((X - theta), 2.), axis=1)/2. - c)
    pmY = np.exp(-np.sum(np.power((Y - theta), 2.), axis=1)/2. - c)
    
    return pnX, pnY, pmX, pmY

# model function to compute p_n^opt and p_m^0 for given parameters
def pnopt_model(alpha, data, X, Y, *args):
    n = X.shape[0]    
    d = X.shape[1]
    if data==1:    
        theta = alpha[0:-1].reshape([1, d])
        c = alpha[-1]
        mu = args[0]
        v = args[1]
        
        diff_X = X - mu 
        pnX = (np.abs(diff_X)) / (2. * v) * np.exp(-np.power(diff_X, 2.) / (2. * v)) 
        diff_Y = Y - mu 
        pnY = (np.abs(diff_Y)) / (2. * v) * np.exp(-np.power(diff_Y, 2.) / (2. * v)) 
        
        pnX = pnX.flatten()
        pnY = pnY.flatten()
        pmX = np.exp(-np.sum(np.power((X - theta), 2.), axis=1)/2. - c)    
        pmY = np.exp(-np.sum(np.power((Y - theta), 2.), axis=1)/2. - c)
    return pnX, pnY, pmX, pmY

# PNCE opjective function with bp_n^opt
def pnce_bopt(alpha, data, X, Y, nu, b, gamma, lam, Z_gamma):
    n = X.shape[0]
    ny = Y.shape[0]
    nall = n + ny
    
    pnX, pnY, pmX, pmY = bpnopt_model(alpha, data, X, Y, gamma, lam, Z_gamma)
            
    f0X = pmX / (pmX + nu*pnX)
    f0Y = pmY / (pmY + nu*pnY)    
    f1X = 1. - f0X
    f1Y = 1. - f0Y
   
    J1 = np.sum(np.power(f0X, b)) + np.sum(np.power(f1Y, b))
    J2 = np.sum(np.power(f0X, 1.+b)) + np.sum(np.power(f1X, 1.+b))
    J3 = np.sum(np.power(f0Y, 1.+b)) + np.sum(np.power(f1Y, 1.+b))

    func = (-J1 / b + (J2 + J3)/(1. + b)) / n

    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    grad1 = np.sum(np.reshape(np.power(f0X, b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, b) * f0Y, [-1,1]) * gmY, axis=0)
    grad2 = np.sum(np.reshape(np.power(f0X, 1.+b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1X, 1.+b) * f0X, [-1,1]) * gmX, axis=0)
    grad3 = np.sum(np.reshape(np.power(f0Y, 1.+b) * f1Y, [-1,1]) * gmY, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, 1.+b) * f0Y, [-1,1]) * gmY, axis=0)
    
    grad = (-grad1 + grad2 + grad3) / n
    return func, grad

# PNCE objective function with hp_n^opt
def pnce_hopt(alpha, data, X, Y, nu, b, gamma, lam, Z_gamma):
    n = X.shape[0]
    ny = Y.shape[0]
    nall = n + ny
    
    pnX, pnY, pmX, pmY = hpnopt_model(alpha, data, X, Y, gamma, lam, Z_gamma)
            
    f0X = pmX / (pmX + nu*pnX)
    f0Y = pmY / (pmY + nu*pnY)    
    f1X = 1. - f0X
    f1Y = 1. - f0Y
   
    J1 = np.sum(np.power(f0X, b)) + np.sum(np.power(f1Y, b))
    J2 = np.sum(np.power(f0X, 1.+b)) + np.sum(np.power(f1X, 1.+b))
    J3 = np.sum(np.power(f0Y, 1.+b)) + np.sum(np.power(f1Y, 1.+b))

    func = (-J1 / b + (J2 + J3)/(1. + b)) / n

    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    grad1 = np.sum(np.reshape(np.power(f0X, b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, b) * f0Y, [-1,1]) * gmY, axis=0)
    grad2 = np.sum(np.reshape(np.power(f0X, 1.+b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1X, 1.+b) * f0X, [-1,1]) * gmX, axis=0)
    grad3 = np.sum(np.reshape(np.power(f0Y, 1.+b) * f1Y, [-1,1]) * gmY, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, 1.+b) * f0Y, [-1,1]) * gmY, axis=0)
    
    grad = (-grad1 + grad2 + grad3) / n
    return func, grad

# PNCE opjective function with p_n^opt
def pnce_opt(alpha, data, X, Y, nu, b, *args):
    n = X.shape[0]
    ny = Y.shape[0]
    if data==1:
        mu = args[0]
        v = args[1]
    pnX, pnY, pmX, pmY = pnopt_model(alpha, data, X, Y, mu, v)
            
    f0X = pmX / (pmX + nu*pnX)
    f0Y = pmY / (pmY + nu*pnY)    
    f1X = 1. - f0X
    f1Y = 1. - f0Y
   
    J1 = np.sum(np.power(f0X, b)) + np.sum(np.power(f1Y, b))
    J2 = np.sum(np.power(f0X, 1.+b)) + np.sum(np.power(f1X, 1.+b))
    J3 = np.sum(np.power(f0Y, 1.+b)) + np.sum(np.power(f1Y, 1.+b))

    func = (-J1 / b + (J2 + J3)/(1. + b)) / n

    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    grad1 = np.sum(np.reshape(np.power(f0X, b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, b) * f0Y, [-1,1]) * gmY, axis=0)
    grad2 = np.sum(np.reshape(np.power(f0X, 1.+b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1X, 1.+b) * f0X, [-1,1]) * gmX, axis=0)
    grad3 = np.sum(np.reshape(np.power(f0Y, 1.+b) * f1Y, [-1,1]) * gmY, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, 1.+b) * f0Y, [-1,1]) * gmY, axis=0)
    
    grad = (-grad1 + grad2 + grad3) / n
    return func, grad

# RNCE objective function with bp_n^opt
def rnce_bopt(alpha, data, X, Y, nu, r, gamma, lam, Z_gamma):
    n = X.shape[0]
    ny= Y.shape[0]
    pnX, pnY, pmX, pmY = bpnopt_model(alpha, data, X, Y, gamma, lam, Z_gamma)
    f0X = pmX / (pmX + nu*pnX)
    f0Y = pmY / (pmY + nu*pnY)
    f1X = 1. - f0X
    f1Y = 1. - f0Y

    HX=f0X * f1X + r*(r + 1)
    HY=f0Y * f1Y + r*(r + 1)

    J1 = np.sum(np.log(HX + myeps)) + np.sum(np.log(HY + myeps))
    J2 = np.sum((f1X*(f1X-f0X)) / (HX+myeps)) + np.sum((f0Y*(f0Y-f1Y)) / (HY+myeps))
    func = (J1 + J2) / n

    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)
    FX =  (1 - 2*f0X*f1X + 2*r*(r + 1))/(HX)**2
    FY =  (1 - 2*f0Y*f1Y + 2*r*(r + 1))/(HY)**2

    grad1 = np.sum(np.reshape(FX * f0X * f1X**2, [-1, 1]) * gmX, axis=0)
    grad2 = np.sum(np.reshape(FY * f0Y**2 * f1Y, [-1, 1]) * gmY, axis=0)
    grad = ( -grad1 + grad2) / n

    return func, grad

# RNCE objective function with p_n^opt
def rnce_opt(alpha, data, X, Y, nu, r, *args):
    n = X.shape[0]
    ny= Y.shape[0]
    if data==1:
        mu = args[0]
        v = args[1]
    pnX, pnY, pmX, pmY = pnopt_model(alpha, data, X, Y, mu, v)

    f0X = pmX / (pmX + nu*pnX)
    f0Y = pmY / (pmY + nu*pnY)
    f1X = 1. - f0X
    f1Y = 1. - f0Y

    HX=f0X * f1X + r*(r + 1) 
    HY=f0Y * f1Y + r*(r + 1)

    J1 = np.sum(np.log(HX + myeps)) + np.sum(np.log(HY + myeps))
    J2 = np.sum((f1X*(f1X-f0X)) / (HX+myeps)) + np.sum((f0Y*(f0Y-f1Y)) / (HY+myeps))
    func = (J1 + J2) / n


    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    FX =  (1 - 2*f0X*f1X + 2*r*(r + 1))/(HX)**2
    FY =  (1 - 2*f0Y*f1Y + 2*r*(r + 1))/(HY)**2

    grad1 = np.sum(np.reshape(FX * f0X * f1X**2, [-1, 1]) * gmX, axis=0)
    grad2 = np.sum(np.reshape(FY * f0Y**2 * f1Y, [-1, 1]) * gmY, axis=0)
    grad = ( -grad1 + grad2) / n

    return func, grad

# TNCE objective function with bp_n^opt
def tnce_bopt(alpha, data, X, Y, nu, t, gamma, lam, Z_gamma):
    n = X.shape[0]
    ny= Y.shape[0]
    pnX, pnY, pmX, pmY = bpnopt_model(alpha, data, X, Y, gamma, lam, Z_gamma)
    f0X = pmX / (pmX + nu*pnX)  
    f0Y = pmY / (pmY + nu*pnY)
    f1X = 1. - f0X
    f1Y = 1. - f0Y

    h0X = (f0X + t ) / (1. + t)
    h0Y = (f0Y + t ) / (1. + t)
    h1X = (f1X + t ) / (1. + t)
    h1Y = (f1Y + t ) / (1. + t)


    func = (
        - np.sum((t + 1) * np.log(h0X + myeps) +
                 t * np.log(h1X + myeps))
        - np.sum(t * np.log(h0Y + myeps) +
                 (t + 1) * np.log(h1Y + myeps))
    ) / n
    
    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    FX=(f0X*f1X)/(f0X*f1X + t*(t + 1))
    FY=(f0Y*f1Y)/(f0Y*f1Y + t*(t + 1))

    grad1 = np.sum(np.reshape(FX * f1X, [-1, 1]) * gmX, axis=0)

    grad2 = np.sum(np.reshape(FY * f0Y, [-1, 1]) * gmY, axis=0)
    grad = (2*t + 1)*(- grad1 + grad2) / n

    return func, grad

# TNCE objective function with p_n^opt
def tnce_opt(alpha, data, X, Y, nu, t, *args):
    n = X.shape[0]
    ny= Y.shape[0]
    if data==1:
        mu = args[0]
        v = args[1]
    pnX, pnY, pmX, pmY = pnopt_model(alpha, data, X, Y, mu, v)

    f0X = pmX / (pmX + nu*pnX)
    f0Y = pmY / (pmY + nu*pnY)
    f1X = 1. - f0X
    f1Y = 1. - f0Y

    h0X = (f0X + t ) / (1. + t)
    h0Y = (f0Y + t ) / (1. + t)
    h1X = (f1X + t ) / (1. + t)
    h1Y = (f1Y + t ) / (1. + t)


    func = (
        - np.sum((t + 1) * np.log(h0X + myeps) +
                 t * np.log(h1X + myeps))
        - np.sum(t * np.log(h0Y + myeps) +
                 (t + 1) * np.log(h1Y + myeps))
    ) / n
    
    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    FX=(f0X*f1X)/(f0X*f1X + t*(t + 1))
    FY=(f0Y*f1Y)/(f0Y*f1Y + t*(t + 1))

    grad1 = np.sum(np.reshape(FX * f1X, [-1, 1]) * gmX, axis=0)

    grad2 = np.sum(np.reshape(FY * f0Y, [-1, 1]) * gmY, axis=0)
    grad = (2*t + 1)*(- grad1 + grad2) / n

    return func, grad