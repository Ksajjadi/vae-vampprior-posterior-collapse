# VAE with a VampPrior: measuring posterior collapse

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

A reproduction of Tomczak & Welling, ["VAE with a VampPrior"](https://arxiv.org/abs/1705.07120) (AISTATS 2018), on dynamic MNIST: a standard Gaussian-prior VAE trained head to head against the same architecture using a VampPrior (a mixture of variational posteriors conditioned on learnable pseudo-inputs), with posterior collapse measured directly rather than asserted.

## Result

| Metric | Standard prior | VampPrior | Paper's dynamic-MNIST numbers (standard / VampPrior) |
|---|---|---|---|
| Estimated NLL (IWAE, nats) | 80.13 | **74.45** | 84.50 / 82.38 |
| Active latent units (high-dim run) | 29 | **38** | — (paper reports ~4x more active units at the deeper layer) |

Both the direction and the rough scale match the paper: the VampPrior lowers estimated negative log-likelihood and activates meaningfully more of the latent space, which is the paper's central claim about fixing posterior collapse.

![Standard vs. VampPrior training curves](assets/standard_vs_vampprior_curves.png)

VampPrior converges to lower reconstruction loss and settles at a lower (not higher) KL term than the standard prior, the opposite of what over-regularization toward a fixed unit Gaussian would predict.

![Decoded pseudo-inputs](assets/decoded_pseudo_inputs.png)

The pseudo-inputs are not real training images; they're free parameters learned purely by backpropagation through the prior. That they converge into recognizable, distinct digit prototypes is a good sanity check that the prior is actually doing what the paper claims, rather than degenerating into copies of the same mode.

## Method

Both models share the same encoder/decoder architecture on dynamic (Bernoulli-resampled) MNIST; the only difference is the prior. Posterior collapse is quantified with the standard "active units" statistic (variance of posterior means across the dataset, thresholded), computed for both a low-dimensional latent (for visualization and traversal) and a higher-dimensional latent (for the numbers above). Log-likelihood is estimated with importance-weighted sampling (IWAE) rather than the ELBO, since the ELBO is a biased lower bound and not directly comparable across models with different priors.

## Repository contents

- [`vae_vampprior.ipynb`](vae_vampprior.ipynb) — both VAE variants, training, active-unit analysis, latent traversal, and NLL estimation.
- `assets/` — the figures embedded in this README.

## Running it

Self-contained: dynamic MNIST is generated in-notebook from `tf.keras.datasets.mnist` by resampling each pixel as a Bernoulli draw on every epoch. No external dataset download is required.

## Origin

Built for the Neural Networks and Deep Learning course at the University of Tehran. The full coursework, including six other assignments, lives at [Deep-Learning-CourseProjects](https://github.com/Ksajjadi/Deep-Learning-CourseProjects).
