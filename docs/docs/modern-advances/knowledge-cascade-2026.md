---
sidebar_position: 3
title: "Fang et al. (2026) - Knowledge Cascade"
---

# Knowledge Cascade: Reverse Knowledge Distillation on Nonparametric Multivariate Functional Estimation

**Authors:** Luyang Fang, Haoran Lu, Yongkai Chen, Wenxuan Zhong, Ping Ma  
**Published:** 2026  
**Venue:** Journal of Machine Learning Research (JMLR), 27(54):1-38  
**Link:** [JMLR](https://jmlr.org/papers/v27/23-0359.html)  
**Code:** [GitHub (R)](https://github.com/LuyangFang/KCas)

## Summary

Knowledge Cascade (KCas) reverses the usual direction of knowledge distillation: a small student model guides a larger teacher model. For smoothing splines in an RKHS, the student is the model fitted on a uniform subsample of size $b$, and the teacher is the model fitted on all $n$ observations. The smoothing parameters selected for the student are transferred to the teacher through the asymptotic scaling law of the optimal smoothing parameter, so they do not have to be tuned again on the full sample.

## Setting

The function of interest $\eta$ is estimated by minimizing a penalized loss

$$L(\eta) + \lambda J(\eta),$$

where $J$ is a roughness penalty and the minimizer lies in an RKHS. The paper covers density estimation, with $p(x) = e^{\eta(x)} / \int e^{\eta(x)} dx$, and regression with responses from an exponential family. Multivariate functions use a smoothing spline ANOVA decomposition with tensor-product cubic splines, so there are several smoothing parameters: $\lambda$ in front of $J$ and weights $\theta_\beta$ for the components of the reproducing kernel $R_J = \sum_\beta \theta_\beta R_\beta$. By the representer theorem the minimizer has the form

$$\eta(x) = \sum_{v=1}^{M} d_v \phi_v(x) + \sum_{i=1}^{n} c_i R_J(x_i, x).$$

## Method

The asymptotically optimal smoothing parameter scales with the sample size as

$$\lambda = C n^{-\frac{2m}{2mp+1}},$$

where the constant $C$ depends on the unknown function. KCas estimates the same constant from the subsample: it selects $\lambda^{\mathrm{sub}}_{\mathrm{GCV}}(b)$ on the subsample by generalized cross-validation (or a variant suited to the loss) and rescales it to the full sample,

$$\lambda^{\mathrm{full}}_{\mathrm{KCas}}(n; b) = \lambda^{\mathrm{sub}}_{\mathrm{GCV}}(b) \left(\frac{n}{b}\right)^{-\frac{2m}{2mp+1}}.$$

The weights $\theta$ set the relative penalty on the ANOVA terms and are reused unchanged. The algorithm:

1. Draw a uniform subsample of size $b$ and select $\lambda$ and $\theta$ on it by GCV.
2. Rescale $\lambda$ with the formula above and keep $\theta$.
3. Fit the smoothing spline on the full sample with these smoothing parameters.

The paper takes $m = 2$ and $p = 2$ in its experiments.

## Theory

Under regularity conditions, and assuming the subsample smoothing parameter tends to zero at a suitable rate as $b \to \infty$, the paper shows for both the density and the regression estimates that

$$(V + \lambda J)(\hat{\eta} - \eta_0) = O_p\left(n^{-1} \lambda^{-\frac{1}{2m}} + \lambda^{p}\right), \quad \lambda = \lambda^{\mathrm{full}}_{\mathrm{KCas}}(n; b),$$

where $V$ is an interpretable error metric and $\eta_0$ is the true function.

## Extensions

**Kernel density estimation.** The AMISE-optimal bandwidth of a Gaussian KDE is $h = C n^{-1/5}$. KCas selects a bandwidth on the subsample with a data-driven selector and rescales it:

$$h^{\mathrm{full}}_{\mathrm{KCas}}(n; b) = h^{\mathrm{sub}}(b) \left(\frac{n}{b}\right)^{-1/5}.$$

**Deep learning.** As an empirical extension not covered by the RKHS theory, the learning rate tuned on a small student network (MobileNetV2 or ResNet18) is transferred to a larger teacher (ResNet50) on CIFAR-10 by a batch-size rule, $\eta_{\mathrm{teacher}} = \eta_{\mathrm{student}} \cdot g(B_{\mathrm{teacher}} / B_{\mathrm{student}})$, with $g(r) = r$ or $g(r) = \sqrt{r}$.

## Citation

```bibtex
@article{fang2026knowledge,
  title={Knowledge Cascade: Reverse Knowledge Distillation on Nonparametric Multivariate Functional Estimation},
  author={Fang, Luyang and Lu, Haoran and Chen, Yongkai and Zhong, Wenxuan and Ma, Ping},
  journal={Journal of Machine Learning Research},
  volume={27},
  number={54},
  pages={1--38},
  year={2026}
}
```

## Further Reading

- Wahba, G. (1990). Spline Models for Observational Data
- Gu, C. (2013). Smoothing Spline ANOVA Models
