# BCE experimenta Code

This repository contains the experimental code used in *Bregman contrastive estimation as a general framework for learning unnormalized models: Efficiency, robustness, and optimal noise*.

---

## `bce_funcs.py`

We have implemented the methods used in Section 6.1 (vanilla NCE, PNCE, $\tau$-NCE, $\rho$-NCE).

- Unnormalized models and noise distributions for estimating the mean parameters of multivariate normal, log-normal, and Poisson distributions are implemented.

---

## `opt_funcs.py`

The optimal noise distribution ($p_\text{n}^{\text{opt}}$, $\bar{p}_\text{n}^{\text{opt}}$) from the experiment in Section 6.2 has been implemented[^1].

- We have implemented corresponding objective functions not only for PNCE but also for $\rho$-NCE and $\tau$-NCE.
- Slice sampling and inverse function method are implemented for the sampling method.
- Additionally, sampling from $\hat{p}_\text{n}^{\text{opt}}$ is implemented.

---

## `opt_demo.py`

Demonstration code of the optimal noise distributions. 7 methods (\{PNCE, TNCE, RNCE\}×\{$p_\text{n}^{\text{opt}}$, $\bar{p}_\text{n}^{\text{opt}}$\}+PNCE×$\hat{p}_\text{n}^{\text{opt}}$) are compared.

## `opt_contamirario.py`

Experimental Code for Repeated Experiments with Contamination Rate as a Variable Parameter.

- Only PNCE ($\beta=1$) is used.

## `opt_sampleratio.py`

Experimental Code for Repeated Experiments with sample ratio $\nu$ as a Variable Parameter.

- Only PNCE ($\beta=1$) is used.

[^1]: The optimal noise distribution is customized for estimating the mean parameter of **1-dimensional normal distribution**.
