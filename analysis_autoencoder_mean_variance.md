# Analysis: Does the Auto-Encoder Output Use Both Mean and Variance During DiT Training?

## TL;DR

The Qwen-Image auto-encoder (`AutoencoderKLQwenImage`) encoder **does produce both mean and variance** (via `DiagonalGaussianDistribution`). However, in the official Qwen-Image inference pipelines:

- **Image Editing pipelines** use **only the mean** (`posterior.mode()`), discarding variance.
- **Img2Img pipeline** uses **both mean and variance** (`posterior.sample()`).
- **Text-to-Image pipeline** does **not encode images** at all (starts from random noise).

No training code is published in the Qwen-Image repository, so the exact training behavior must be inferred from the architecture, standard LDM practices, and the inference code patterns.

---

## 1. Auto-Encoder Architecture

The Qwen-Image VAE is `AutoencoderKLQwenImage` (diffusers), fine-tuned from the Wan Video VAE. Key details:

- **Latent dimension** (`z_dim`): 16 channels
- **Encoder output**: 32 channels (`z_dim * 2 = 32`)
- The 32-channel output is wrapped in a `DiagonalGaussianDistribution` which splits it into:
  - First 16 channels → **mean** (μ)
  - Second 16 channels → **log-variance** (log σ²)

### Relevant code from `autoencoder_kl_qwenimage.py`:

```python
# Encoder outputs z_dim * 2 channels
self.encoder = QwenImageEncoder3d(
    base_dim, z_dim * 2, dim_mult, ...
)
self.quant_conv = QwenImageCausalConv3d(z_dim * 2, z_dim * 2, 1)
```

```python
# encode() wraps encoder output in DiagonalGaussianDistribution
def encode(self, x, return_dict=True):
    h = self._encode(x)
    posterior = DiagonalGaussianDistribution(h)
    return AutoencoderKLOutput(latent_dist=posterior)
```

### `DiagonalGaussianDistribution` (from `diffusers/models/autoencoders/vae.py`):

```python
class DiagonalGaussianDistribution:
    def __init__(self, parameters, deterministic=False):
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)

    def sample(self, generator=None):
        # Uses BOTH mean and variance: z = μ + σ * ε
        sample = randn_tensor(self.mean.shape, ...)
        x = self.mean + self.std * sample
        return x

    def mode(self):
        # Uses ONLY the mean: z = μ
        return self.mean
```

---

## 2. How the Auto-Encoder Output Is Used in Qwen-Image Inference Pipelines

### 2a. Image Editing Pipelines (`QwenImageEditPipeline`, `QwenImageEditPlusPipeline`)

These pipelines encode the input image using `sample_mode="argmax"`, which calls `posterior.mode()`:

```python
def _encode_vae_image(self, image, generator):
    image_latents = retrieve_latents(
        self.vae.encode(image), generator=generator, sample_mode="argmax"
    )
```

**Result: Only the mean is used. Variance is discarded.**

This is likely intentional for editing — deterministic encoding ensures the reconstructed image faithfully represents the input without stochastic variation.

### 2b. Img2Img Pipeline (`QwenImageImg2ImgPipeline`)

This pipeline encodes with the default `sample_mode="sample"`, which calls `posterior.sample()`:

```python
def _encode_vae_image(self, image, generator):
    image_latents = retrieve_latents(
        self.vae.encode(image), generator=generator
        # default sample_mode="sample"
    )
```

**Result: Both mean and variance are used (z = mean + std * noise).**

### 2c. Text-to-Image Pipeline (`QwenImagePipeline`)

No image encoding occurs. The pipeline starts from pure Gaussian noise and only uses the VAE for decoding the final output.

---

## 3. Latent Normalization

After encoding, all pipelines apply channel-wise normalization using precomputed `latents_mean` and `latents_std`:

```python
latents_mean = torch.tensor(self.vae.config.latents_mean)  # 16-dim vector
latents_std = torch.tensor(self.vae.config.latents_std)    # 16-dim vector
image_latents = (image_latents - latents_mean) / latents_std
```

This normalization is applied **after** the `mode()` or `sample()` call, operating on the resulting latent — not on the distribution parameters themselves.

---

## 4. Implications for DiT Training

While no training code is published, we can infer the likely training procedure:

### Standard Practice in Latent Diffusion Models

In the original LDM / Stable Diffusion training:
1. Images are encoded via VAE: `posterior = vae.encode(image).latent_dist`
2. Latents are obtained via `z = posterior.sample()` (uses both mean and variance)
3. Noise is added to `z` according to the diffusion schedule
4. The DiT/UNet learns to predict the noise (or velocity)

The sampling from the posterior during training serves two purposes:
- It acts as a form of data augmentation (slight stochastic variation in the latent)
- It ensures the latent space is well-structured (works in conjunction with the KL divergence loss during VAE training)

### What the Inference Code Suggests

The fact that the **edit pipelines use `mode()` (mean only)** while the **img2img pipeline uses `sample()` (mean + variance)** suggests a design choice:

- For **reconstruction fidelity** (editing): use the deterministic mean
- For **diversity** (generation from existing images): allow stochastic sampling

### Regarding DiT Training Specifically

For DiT training, the most likely scenario is that `posterior.sample()` is used (both mean and variance), consistent with:
1. Standard LDM training practice
2. The reparameterization trick requirement for VAE training
3. The fact that the VAE explicitly outputs 2x channels for mean+logvar

However, some implementations (particularly for fine-tuning or distillation) may use `posterior.mode()` (mean only) to reduce variance in the training signal. The Qwen-Image edit pipeline's preference for `mode()` suggests this could also be the case for certain training stages.

---

## 5. Comparison with Self-Flow (This Repository)

The Self-Flow repository uses the Stability AI VAE (`stabilityai/sd-vae-ft-ema`), which is a standard `AutoencoderKL`. It only performs **decoding** during inference — no encoding. The VAE scale_factor of 0.18215 is the standard Stable Diffusion scaling factor.

---

## 6. Summary Table

| Pipeline / Context | Encoding Method | Uses Mean? | Uses Variance? |
|-|-|-|-|
| **T2I (QwenImagePipeline)** | No encoding (random noise) | N/A | N/A |
| **Edit (QwenImageEditPipeline)** | `posterior.mode()` | Yes | **No** |
| **Edit Plus (QwenImageEditPlusPipeline)** | `posterior.mode()` | Yes | **No** |
| **Img2Img (QwenImageImg2ImgPipeline)** | `posterior.sample()` | Yes | **Yes** |
| **Standard LDM Training** | `posterior.sample()` | Yes | **Yes** |
| **VAE forward() default** | `posterior.mode()` | Yes | **No** |

---

## 7. Key Takeaway

The auto-encoder **architecturally supports** both mean and variance through its `DiagonalGaussianDistribution` output. Whether both are actually used depends on the context:

- **During standard DiT training**: Most likely both mean and variance are used (via `posterior.sample()`), following standard LDM practice.
- **During inference for editing**: Only the mean is used (via `posterior.mode()`), for deterministic reconstruction.
- **During inference for img2img**: Both mean and variance are used (via `posterior.sample()`).

The variance from the VAE posterior is typically very small relative to the mean (the VAE is well-trained), so the practical difference between `sample()` and `mode()` is minimal — but it exists and can affect training dynamics and output diversity.
