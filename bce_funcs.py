import numpy as np
from scipy.special import expit,  logit, logsumexp
from scipy.special import factorial
import scipy.stats as stats
from sklearn.model_selection import KFold
from scipy.special import gammaln
import scipy.optimize as optimize

myeps = 1e-12

# Reference distribution and model for Gaussian, Lognormal, and Poisson data
def gauss_ref(X, nu):
    [n, d] = X.shape    
    
    mu = np.mean(X, axis=0)
    v = np.var(X, axis=0)
    Y = np.random.multivariate_normal(mean=mu, cov=np.diag(v), size=[int(nu*n)])

    return Y, mu, v

def lognormal_ref(X, nu):
    [n, d] = X.shape    

    moment1 = np.mean(X, axis=0)
    moment2 = np.mean(X**2, axis=0)
    
    mu = np.log(moment1**2 / np.sqrt(moment2))
    s = np.sqrt(np.log(moment2/ moment1**2))
    Y = np.random.lognormal(mean=mu, sigma=s, size=[int(nu*n), d])

    return Y, mu, s

def poisson_ref(X, nu, c=2.):
    [n, d] = X.shape
    
    lam = c * np.mean(X)
    Y = np.random.poisson(lam=lam, size=[int(nu*n),d])
    
    return Y, lam

# Logarithmic gradient for Gaussian, Lognormal, and Poisson data
def grad_logdensity(alpha, data, X):
    [n, d] = X.shape        

    if data==1:
        theta = alpha[0:-1].reshape([1, d])
        c = alpha[-1]
        
        gm = np.concatenate([X - theta, -np.ones(shape=(n,1))], axis=1)
    elif data==2:
        theta = alpha[0:-1].reshape([1, d])
        c = alpha[-1]
        
        gm = np.concatenate([np.log(X + myeps) - theta, -d * np.ones(shape=(n,1))], axis=1)
    elif data==3:
        gm = np.concatenate([2. * X / alpha[0], -np.ones(shape=(n,1))], axis=1)

    return gm

def model(alpha, data, X, Y, *args):
    [n, d] = X.shape    

    if data==1:    
        theta = alpha[0:-1].reshape([1, d])
        c = alpha[-1]

        mu = args[0]
        v = args[1]
    
        Z = np.prod(np.sqrt(2.*np.pi*v))
        pnX = np.exp(-np.sum(np.power((X - mu), 2.)/(2. * v), axis=1))/Z
        pnY = np.exp(-np.sum(np.power((Y - mu), 2.)/(2. * v), axis=1))/Z    

        pmX = np.exp(-np.sum(np.power((X - theta), 2.), axis=1)/2. - c)    
        pmY = np.exp(-np.sum(np.power((Y - theta), 2.), axis=1)/2. - c)
    elif data==2:
        theta = alpha[0:-1].reshape([1, d])
        c = alpha[-1]

        mu = args[0]
        s = args[1]

        Z = np.prod(s * np.sqrt(2.*np.pi))
        pnX = np.prod(np.exp(-np.power((np.log(X + myeps) - mu), 2.)/(2. * (s**2))) / X, axis=1)/Z
        pnY = np.prod(np.exp(-np.power((np.log(Y + myeps) - mu), 2.)/(2. * (s**2))) / Y, axis=1)/Z

        pmX = np.prod(np.exp(-np.power((np.log(X + myeps) - theta), 2.) / 2. - c) / X, axis=1)
        pmY = np.prod(np.exp(-np.power((np.log(Y + myeps) - theta), 2.) / 2. - c) / Y, axis=1)        
    elif data==3:
        theta = alpha[0]**2
        c = alpha[1]

        lam = args[0]
        
        pnX = np.power(lam, X) * np.exp(-lam) / factorial(X)
        pnY = np.power(lam, Y) * np.exp(-lam) / factorial(Y)

        pmX = np.power(theta, X) * np.exp(-c) / factorial(X)
        pmY = np.power(theta, Y) * np.exp(-c) / factorial(Y)

    return pnX, pnY, pmX, pmY

# Objective and gradient for PNCE
def pnce(alpha, data, X, Y, nu, b, *args):
    [n, d] = X.shape
    ny = Y.shape[0]
    nall = n + ny

    if data==1:
        mu = args[0]
        v = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, v)
    elif data==2:
        mu = args[0]
        s = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, s)
    elif data==3:
        phat = args[0]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, phat)
            
    f0X = pmX / (pmX + nu*pnX)
    f0Y = pmY / (pmY + nu*pnY)    
    
    f1X = 1. - f0X
    f1Y = 1. - f0Y
   
    J1 = np.sum(np.power(f0X, b)) + np.sum(np.power(f1Y, b))
    J2 = np.sum(np.power(f0X, 1.+b)) + np.sum(np.power(f1X, 1.+b))
    J3 = np.sum(np.power(f0Y, 1.+b)) + np.sum(np.power(f1Y, 1.+b))

    func = (-J1 / b + (J2 + J3)/(1. + b)) / nall

    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    grad1 = np.sum(np.reshape(np.power(f0X, b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, b) * f0Y, [-1,1]) * gmY, axis=0)
    
    grad2 = np.sum(np.reshape(np.power(f0X, 1.+b) * f1X, [-1,1]) * gmX, axis=0) \
        -np.sum(np.reshape(np.power(f1X, 1.+b) * f0X, [-1,1]) * gmX, axis=0)

    grad3 = np.sum(np.reshape(np.power(f0Y, 1.+b) * f1Y, [-1,1]) * gmY, axis=0) \
        -np.sum(np.reshape(np.power(f1Y, 1.+b) * f0Y, [-1,1]) * gmY, axis=0)
    
    grad = (-grad1 + grad2 + grad3) / nall
    
    return func, grad

def pnce_cv(K, beta0, beta_list, alpha, data, X, Y, nu, opt='BFGS', *args):
    np.random.shuffle(X)
    kfold = KFold(n_splits=K)

    if data==1 or data==2:
        mu = args[0]
        v = args[1]
    else:
        phat = args[0]

    beta_scores = np.zeros((K, len(beta_list)))
    for k, (idx_tr, idx_te) in enumerate(kfold.split(X)):
        Xtr = X[idx_tr, :]
        Xte = X[idx_te, :]

        if data==1:
            Ytr, mu_tr, v_tr  = gauss_ref(Xtr, nu)
            Yte, mu_te, v_te  = gauss_ref(Xte, nu)                
        elif data==2:
            Ytr, mu_tr, v_tr  = lognormal_ref(Xtr, nu)
            Yte, mu_te, v_te  = lognormal_ref(Xte, nu)
        else:
            Ytr, phat_tr  = poisson_ref(Xtr, nu)
            Yte, phat_te  = poisson_ref(Xte, nu)
            
        for ii in range(len(beta_list)):
            beta_cv = beta_list[ii]

            if data==1 or data==2:            
                res_pnce_cv = optimize.minimize(pnce, alpha, args=(data, Xtr, Ytr, nu, beta_cv, mu_tr, v_tr), jac=True, method=opt)            
                alpha_cv = res_pnce_cv.x
                Dbcv, _ = pnce(alpha_cv, data, Xte, Yte, nu, beta0, mu_te, v_te)
                beta_scores[k,ii] = Dbcv
            else:
                res_pnce_cv = optimize.minimize(pnce, alpha, args=(data, Xtr, Ytr, nu, beta_cv, phat_tr), jac=True, method=opt)            
                alpha_cv = res_pnce_cv.x
                Dbcv, _ = pnce(alpha_cv, data, Xte, Yte, nu, beta0, phat_te)
                beta_scores[k,ii] = Dbcv
                
    beta_opt_idx = np.argmin(np.mean(beta_scores, axis=0))
    beta = beta_list[beta_opt_idx]
    if data==1 or data==2:                
        res_pnce = optimize.minimize(pnce, alpha, args=(data, X, Y, nu, beta, mu, v), jac=True, method=opt)
    else:
        res_pnce = optimize.minimize(pnce, alpha, args=(data, X, Y, nu, beta, phat), jac=True, method=opt)

    return res_pnce, beta, beta_scores

# Objective and gradient for TNCE
def tnce(alpha, data, X, Y, nu, tau, *args): 
    myeps = 1e-12
    [n, d] = X.shape 
    ny = Y.shape[0] 
    nall = n + ny

    if data==1:
        mu = args[0]
        v = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, v)
    elif data==2:
        mu = args[0]
        s = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, s)
    elif data==3:
        phat = args[0]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, phat)
            
    f0X = pmX / (pmX + nu*pnX )
    f0Y = pmY / (pmY + nu*pnY )

    f1X = 1. - f0X
    f1Y = 1. - f0Y

    h0X = (f0X + tau ) / (1. + tau)
    h0Y = (f0Y + tau ) / (1. + tau)
    h1X = (f1X + tau ) / (1. + tau)
    h1Y = (f1Y + tau ) / (1. + tau)


    func = (
        - np.sum((tau + 1) * np.log(h0X + myeps) +
                 tau * np.log(h1X + myeps))
        - np.sum(tau * np.log(h0Y + myeps) +
                 (tau + 1) * np.log(h1Y + myeps))
    ) / nall
    
    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    FX=(f0X*f1X)/(f0X*f1X + tau*(tau + 1))
    FY=(f0Y*f1Y)/(f0Y*f1Y + tau*(tau + 1))

    grad1 = np.sum(np.reshape(FX * f1X, [-1, 1]) * gmX, axis=0)

    grad2 = np.sum(np.reshape(FY * f0Y, [-1, 1]) * gmY, axis=0)
    grad = (2*tau + 1)*(- grad1 + grad2) / nall

    return func, grad

def tnce_cv(K, tau0, tau_list, alpha, data, X, Y, nu, opt='L-BFGS-B', *args):
    np.random.shuffle(X)
    kfold = KFold(n_splits=K)

    if data==1 or data==2:
        mu = args[0]
        v = args[1]
    else:
        phat = args[0]

    tau_scores = np.zeros((K, len(tau_list)))
    for k, (idx_tr, idx_te) in enumerate(kfold.split(X)):
        Xtr = X[idx_tr, :]
        Xte = X[idx_te, :]

        if data==1:
            Ytr, mu_tr, v_tr  = gauss_ref(Xtr, nu)
            Yte, mu_te, v_te  = gauss_ref(Xte, nu)                
        elif data==2:
            Ytr, mu_tr, v_tr  = lognormal_ref(Xtr, nu)
            Yte, mu_te, v_te  = lognormal_ref(Xte, nu)
        else:
            Ytr, phat_tr  = poisson_ref(Xtr, nu)
            Yte, phat_te  = poisson_ref(Xte, nu)
            
        for ii in range(len(tau_list)):
            tau_cv = tau_list[ii]

            if data==1 or data==2:
                res_tnce_cv = optimize.minimize(tnce, alpha, args=(data, Xtr, Ytr, nu, tau_cv, mu_tr, v_tr), jac=True, method=opt)
                alpha_cv = res_tnce_cv.x
                Dtcv, _ = tnce(alpha_cv, data, Xte, Yte, nu, tau0, mu_te, v_te)
                tau_scores[k,ii] = Dtcv
            else:
                res_tnce_cv = optimize.minimize(tnce, alpha, args=(data, Xtr, Ytr, nu, tau_cv, phat_tr), jac=True, method=opt)            
                alpha_cv = res_tnce_cv.x
                Drcv, _ = tnce(alpha_cv, data, Xte, Yte, nu, tau0, phat_te)
                tau_scores[k,ii] = Drcv

    tau_opt_idx = np.argmin(np.mean(tau_scores, axis=0))
    tau = tau_list[tau_opt_idx]
    if data==1 or data==2:                
        res_rnce = optimize.minimize(tnce, alpha, args=(data, X, Y, nu, tau, mu, v), jac=True, method=opt)
    else:
        res_rnce = optimize.minimize(tnce, alpha, args=(data, X, Y, nu, tau, phat), jac=True, method=opt)

    return res_rnce, tau, tau_scores

# Objective and gradient for RNCE
def rnce(alpha, data, X, Y, nu, rho, *args):
    myeps=1e-12
    [n,d]=X.shape
    ny=Y.shape[0]
    nall=n+ny
    if data==1:
        mu = args[0]
        v = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, v)
    elif data==2:
        mu = args[0]
        s = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, s)
    elif data==3:
        phat = args[0]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, phat)

    f0X = pmX/(pmX + nu*pnX)
    f0Y = pmY/(pmY + nu*pnY)

    f1X = 1. - f0X
    f1Y = 1. - f0Y

    HX=f0X * f1X + rho*(rho + 1) 
    HY=f0Y * f1Y + rho*(rho + 1)

    J1 = np.sum(np.log(HX + myeps)) + np.sum(np.log(HY + myeps))
    J2 = np.sum((f1X*(f1X-f0X)) / (HX+myeps)) + np.sum((f0Y*(f0Y-f1Y)) / (HY+myeps))
    func = (J1 + J2) / nall


    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)

    FX =  (1 - 2*f0X*f1X + 2*rho + 2*rho**2)/(HX)**2
    FY =  (1 - 2*f0Y*f1Y + 2*rho + 2*rho**2)/(HY)**2

    grad1 = np.sum(np.reshape(FX * f0X * f1X**2, [-1, 1]) * gmX, axis=0)
    grad2 = np.sum(np.reshape(FY * f0Y**2 * f1Y, [-1, 1]) * gmY, axis=0)
    grad = ( -grad1 + grad2) / nall

    return func, grad

def rnce_cv(K, rho0, rho_list, alpha, data, X, Y, nu, opt='L-BFGS-B', *args):
    np.random.shuffle(X)
    kfold = KFold(n_splits=K)

    if data==1 or data==2:
        mu = args[0]
        v = args[1]
    else:
        phat = args[0]

    rho_scores = np.zeros((K, len(rho_list)))
    for k, (idx_tr, idx_te) in enumerate(kfold.split(X)):
        Xtr = X[idx_tr, :]
        Xte = X[idx_te, :]

        if data==1:
            Ytr, mu_tr, v_tr  = gauss_ref(Xtr, nu)
            Yte, mu_te, v_te  = gauss_ref(Xte, nu)                
        elif data==2:
            Ytr, mu_tr, v_tr  = lognormal_ref(Xtr, nu)
            Yte, mu_te, v_te  = lognormal_ref(Xte, nu)
        else:
            Ytr, phat_tr  = poisson_ref(Xtr, nu)
            Yte, phat_te  = poisson_ref(Xte, nu)
            
        for ii in range(len(rho_list)):
            rho_cv = rho_list[ii]

            if data==1 or data==2:
                res_rnce_cv = optimize.minimize(rnce, alpha, args=(data, Xtr, Ytr, nu, rho_cv, mu_tr, v_tr), jac=True, method=opt)
                alpha_cv = res_rnce_cv.x
                Drcv, _ = rnce(alpha_cv, data, Xte, Yte, nu, rho0, mu_te, v_te)
                rho_scores[k,ii] = Drcv
            else:
                res_rnce_cv = optimize.minimize(rnce, alpha, args=(data, Xtr, Ytr, nu, rho_cv, phat_tr), jac=True, method=opt)            
                alpha_cv = res_rnce_cv.x
                Drcv, _ = rnce(alpha_cv, data, Xte, Yte, nu, rho0, phat_te)
                rho_scores[k,ii] = Drcv
                
    rho_opt_idx = np.argmin(np.mean(rho_scores, axis=0))
    rho = rho_list[rho_opt_idx]
    if data==1 or data==2:                
        res_rnce = optimize.minimize(rnce, alpha, args=(data, X, Y, nu, rho, mu, v), jac=True, method=opt)
    else:
        res_rnce = optimize.minimize(rnce, alpha, args=(data, X, Y, nu, rho, phat), jac=True, method=opt)

    return res_rnce, rho, rho_scores

# Objective and gradient for NCE
def nce(alpha, data, X, Y, nu, *args):
    [n, d] = X.shape
    ny = Y.shape[0]

    if data==1:
        mu = args[0]
        v = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, v)
    elif data==2:
        mu = args[0]
        s = args[1]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, mu, s)
    elif data==3:
        phat = args[0]

        pnX, pnY, pmX, pmY = model(alpha, data, X, Y, phat)

    hx = pmX / (pmX + nu*pnX + myeps)
    hy = pmY / (pmY + nu*pnY + myeps)

    J = np.sum(np.log(hx + myeps))+np.sum(np.log(1-hy + myeps))    
    func = -J / n

    gmX = grad_logdensity(alpha, data, X)
    gmY = grad_logdensity(alpha, data, Y)
    
    grad1 = np.sum(np.reshape((1. - hx), [-1,1]) * gmX, axis=0)        
    grad2 = np.sum(np.reshape(hy, [-1,1]) * gmY, axis=0)

    grad = -(grad1 - grad2) / n
    
    return func, grad


    