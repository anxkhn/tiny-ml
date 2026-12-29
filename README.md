<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./assets/banner-light.png">
  <img alt="tiny-ml interactive showcase banner" src="./assets/banner-light.png" width="100%">
</picture>

<br>

# tiny-ml

**64 working machine learning and AI models, each from 44 bytes to 6.6 KB (47 under 1 KB), weights included.**

<p>
  <a href="https://labs.anaskhan.me/tiny-ml/"><img src="https://img.shields.io/badge/live_playground-labs.anaskhan.me%2Ftiny--ml-ff5400?style=for-the-badge" alt="Live interactive playground"></a>
  <a href="https://cdn.anaskhan.me/tiny-ml/tiny-ml-demo.mp4?v=2"><img src="https://img.shields.io/badge/demo_video-26s_walkthrough-111111?style=for-the-badge" alt="Watch 26s demo video"></a>
  <img src="https://img.shields.io/badge/models-64_verified-238636?style=for-the-badge" alt="64 verified models">
  <img src="https://img.shields.io/badge/size_range-44_B_to_6.6_KB-1f6feb?style=for-the-badge" alt="44 bytes to 6.6 KB each">
  <img src="https://img.shields.io/badge/under_1_KB-47_of_64-ff5400?style=for-the-badge" alt="47 under 1 KB">
  <img src="https://img.shields.io/badge/license-MIT-555555?style=for-the-badge" alt="MIT license">
</p>

[Try all 64 models live in your browser](https://labs.anaskhan.me/tiny-ml/) · [Watch the 26s demo video](https://cdn.anaskhan.me/tiny-ml/tiny-ml-demo.mp4?v=2) · [Top 100 Datasets](./surveys/top100_ml_datasets.md) · [Top 100 Papers](./surveys/top100_ml_papers.md)

</div>

---

Every file in `models/` is plain printable ASCII Python. 47 of the 64 models fit under 1,000 bytes, and 63 of 64 run with zero external weight files (the 279-byte LoRA adapter adapts a bundled 26 KB frozen base model).

> [!TIP]
> **Try them without installing anything:** Open **[labs.anaskhan.me/tiny-ml](https://labs.anaskhan.me/tiny-ml/)** to browse real held-out test samples, inspect syntax-highlighted code, and execute the exact verbatim Python models live in your browser via Python + NumPy WebAssembly.

## Visual proof from real runs

<table>
  <tr>
    <td align="center" width="33%">
      <a href="./models/yolo-object-detector/"><img src="./models/yolo-object-detector/yolo_preview.png" alt="Tiny YOLO detections"></a><br>
      <b><a href="./models/yolo-object-detector/">YOLO Detector</a></b> · <code>3,377 B</code> · 91.2% mAP@0.5
    </td>
    <td align="center" width="33%">
      <a href="./models/flow-matching-generator/"><img src="./models/flow-matching-generator/flow_preview.png" alt="Tiny Flow Matching"></a><br>
      <b><a href="./models/flow-matching-generator/">Flow Matching</a></b> · <code>983 B</code> · 4 shapes from noise
    </td>
    <td align="center" width="33%">
      <a href="./models/neural-image-inpainting/"><img src="./models/neural-image-inpainting/inpaint_preview.png" alt="Tiny Neural Inpainting"></a><br>
      <b><a href="./models/neural-image-inpainting/">Neural Inpainting</a></b> · <code>964 B</code> · 34.66 dB Set5
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="./models/gaussian-splatting-2d/"><img src="./models/gaussian-splatting-2d/gsplat_preview.png" alt="2D Gaussian Splatting"></a><br>
      <b><a href="./models/gaussian-splatting-2d/">Gaussian Splatting</a></b> · <code>995 B</code> · 93 splats
    </td>
    <td align="center" width="33%">
      <a href="./models/ddpm-diffusion-generator/"><img src="./models/ddpm-diffusion-generator/ddpm_preview.png" alt="Tiny DDPM Diffusion"></a><br>
      <b><a href="./models/ddpm-diffusion-generator/">DDPM Diffusion</a></b> · <code>1,791 B</code> · 100% recognition
    </td>
    <td align="center" width="33%">
      <a href="./models/parametric-umap-projector/"><img src="./models/parametric-umap-projector/umap_2d.png" alt="Parametric UMAP 2D manifold"></a><br>
      <b><a href="./models/parametric-umap-projector/">Parametric UMAP</a></b> · <code>694 B</code> · 97.2% 5-NN
    </td>
  </tr>
</table>

## Size map across all 64 models

<p align="center">
  <img src="./assets/overview-chart.png" alt="Log-scale size distribution and domain footprint of all 64 verified tiny-ml models" width="100%">
</p>

## Why we built this

On December 27, 2026, Miles Cranmer published a [154-byte MNIST digit classifier](https://x.com/MilesCranmer/status/2137236204248764563) in Python and NumPy that hit 95.11% test accuracy by multiplying an image with its second derivatives, taking low-frequency inverse FFT coefficients, and expanding 57 ASCII bytes into 570 weights through 64-bit integer overflow.

We reproduced his classifier first (`models/mnist-154b-reference/`), then pushed the same discipline across the [Top 100 ML/AI papers](./surveys/top100_ml_papers.md) and [Top 100 ML datasets](./surveys/top100_ml_datasets.md): CNNs, Vision Transformers, CLIP, YOLO, U-Net, SAM, SRCNN, DnCNN, inpainting, style transfer, DDPM, Flow Matching, VAEs, SIREN, Gaussian splatting, Transformers, Mamba, BPE tokenizers, Word2Vec, RAG, LoRA, Micro-GPT, AlphaZero, KAN, PINNs, Neural ODEs, GCNs, audio DSP, astronomy, RL control, security, and classic ML-101 problems.

```mermaid
flowchart LR
  A[Full PyTorch / SciPy teacher<br/>100 KB - 10 MB] --> B{Compression shortcut}
  B --> C[2-bit / 3-bit QAT +<br/>Folded BatchNorm + Base85]
  B --> D[Analytical priors<br/>FFT, DCT, Harmonic, Graph S^2]
  B --> E[Symmetry sharing<br/>4x rot90 / flip reuse]
  B --> F[Symbolic distillation<br/>Folded linear / quadratic / splines]
  C & D & E & F --> G[Standalone ASCII .py<br/>44 B - 6.6 KB]
  G --> H[Locked held-out test +<br/>Confusion matrix + Visual]
```

<details>
<summary><b>Five concrete findings from building all 64 models</b></summary>

1. **Quantization-aware training at 2–3 bits beats post-training rounding.** Training directly with 3-bit fake quantization and folded batch normalization let a 6-layer Fashion-MNIST CNN hit **91.63%** in 6,603 bytes (beating the 2026 *Kilobyte Models* paper's 89.11%) and a 4-layer KMNIST CNN hit **90.89%** in 1,884 bytes.
2. **Symmetry sharing gives 4x directional capacity for zero bytes.** Running one tiny residual net across 90-degree rotations or reflections pushed our 862-byte SRCNN upscaler to **+2.02 dB over bicubic on Set5** and our 964-byte inpainter to **+1.85 dB over harmonic diffusion**.
3. **Analytical priors do the structural work.** Fixed FFTs, harmonic diffusion, normalized graph powers, and Cole-Hopf transforms move geometry out of learned weights: a 967-byte PubMed GCN hits **80.90%** (+5.6 pp over feature-only MLP) and a 290-byte Burgers' PDE PINN reaches **0.00016% relative L2 error**.
4. **Folding feature scaling deletes whole vectors.** Absorbing training mean and standard deviation directly into decision coefficients shrank tabular, astronomy, medical, and RL models to 44 to 398 bytes.
5. **Extreme compression exposes dataset shortcuts.** Official splits with shared speakers (FSDD: 94.67% official vs 69.07% unseen speakers) or URL formatting biases (PhiUSIIL) look much easier than real out-of-distribution tests. Every model folder documents those limits next to its confusion matrix.

</details>

<details>
<summary><b>Quick peek: four complete working models under 200 bytes</b></summary>

**CartPole-v1 RL controller (52 bytes — 500.0 / 500.0 over 1,000 unseen seeds)**
```python
def act(s):
 x,v,a,w=s
 return int(x+1*v+6*a+2*w>0)
```

**Iris ML-101 classifier (122 bytes — 100.0% held-out accuracy)**
```python
predict=lambda x:(lambda a,b,c,d:(s:=[0,11.6-9*a-15.3*b+23.3*c+23*d,-23.2-12.4*a-18.7*b+31.2*c+38.7*d]).index(max(s)))(*x)
```

**Pendulum-v1 continuous control (130 bytes — -144.40 return over 1,000 seeds)**
```python
def act(obs):
 x,y,v=map(float,obs)
 return max(-2,min(2,-15.96*y-4.14*v if x>0.77 else (v+1.79*y)*(32.81*(1-x)-v*v+0.63*y*v)*8))
```

**UCI Poisonous Mushroom detector (149 bytes — 100.0% held-out accuracy, zero false negatives)**
```python
predict=lambda x:int(x[4] not in "aln" or x[19]=="r" or x[14]=="y" or x[1]=="g" or x[0]=="c" or x[7]=="n" and x[12]=="y" or x[7]=="n" and x[20]=="c")
```

</details>

---

## All 64 verified models

Click any model to open its folder with **verbatim code**, **rendered visual**, **source data**, **exact test split**, **computed confusion matrix**, and **technical explanation**.

### Computer vision and medical imaging (11 models · 154 B to 6.6 KB)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [fashion-mnist-cnn](./models/fashion-mnist-cnn/) | 6-layer 3-bit QAT CNN across 10 clothing categories. | `6,603 B` | **91.63%** (10k official test) |
| [eurosat-satellite-cnn](./models/eurosat-satellite-cnn/) | Identifies 10 Sentinel-2 RGB satellite land-cover classes. | `4,313 B` | **92.74%** (4,050 held-out tiles) |
| [yolo-object-detector](./models/yolo-object-detector/) | Single-shot multi-object box + class detector (Paper #49). | `3,377 B` | **91.21% mAP@0.5** (1,000 scenes) |
| [sign-language-asl-cnn](./models/sign-language-asl-cnn/) | Recognizes 24 static ASL alphabet hand gestures. | `2,890 B` | **99.11%** (7,172 official test) |
| [clip-dual-encoder](./models/clip-dual-encoder/) | Contrastive image-text dual encoder (Paper #56). | `2,868 B` | **92.29% I2T / 97.57% T2I** |
| [bloodmnist-microscopy-cnn](./models/bloodmnist-microscopy-cnn/) | 8 human blood cell types from RGB microscopy (research only). | `2,354 B` | **91.61%** / 0.902 F1 (3,421 test) |
| [vision-transformer-vit](./models/vision-transformer-vit/) | Pure convolution-free Vision Transformer (Paper #18). | `2,171 B` | **95.54%** (10k official MNIST) |
| [kmnist-hiragana-cnn](./models/kmnist-hiragana-cnn/) | 2-bit CNN reading 10 ancient cursive Japanese characters. | `1,884 B` | **90.89%** (10k official test) |
| [unet-pixel-segmenter](./models/unet-pixel-segmenter/) | Encoder-decoder pixel segmenter with skips (Paper #12). | `1,308 B` | **92.91% Dice** (beats no-skip 85.9%) |
| [sam-prompt-segmenter](./models/sam-prompt-segmenter/) | Segments only the clicked object in multi-object scenes (Paper #59). | `484 B` | **99.97% Dice** (synthetic scenes) |
| [mnist-154b-reference](./models/mnist-154b-reference/) | Verified Cranmer 154 B MNIST + our from-scratch search. | `154 B` | **95.11%** original / **93.96%** ours |

### Image restoration and neural rendering (6 models · 489 B to 995 B)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [gaussian-splatting-2d](./models/gaussian-splatting-2d/) | Renders a natural photo from 93 anisotropic splats (Paper #61). | `995 B` | **21.82 dB** PSNR / 0.634 SSIM |
| [neural-image-inpainting](./models/neural-image-inpainting/) | Restores 50% missing pixels via harmonic + rotated MLP. | `964 B` | **34.66 dB** Set5 / **31.18 dB** Set14 |
| [neural-style-transfer](./models/neural-style-transfer/) | Feed-forward CNN turning photos into woodcut prints (Paper #65). | `960 B` | **98.89%** Gram style-loss drop |
| [dncnn-photo-denoiser](./models/dncnn-photo-denoiser/) | Residual Gaussian denoiser at sigma=25 (Paper #54). | `928 B` | **28.36 dB** (beats Wiener & Gaussian) |
| [srcnn-super-resolution](./models/srcnn-super-resolution/) | 2x neural upscaler with reflection-shared weights (Paper #53). | `862 B` | **Beats bicubic on 19/19** (+2.02 dB Set5) |
| [siren-neural-photo](./models/siren-neural-photo/) | Resolution-independent SIREN neural photo (Paper #60). | `489 B` | **536x compression** / 17.76 dB |

### Generative models (3 models · 983 B to 1.8 KB)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [ddpm-diffusion-generator](./models/ddpm-diffusion-generator/) | Iterative reverse-diffusion digit generator (Paper #72). | `1,791 B` | **100.0%** recognition + diversity |
| [variational-autoencoder](./models/variational-autoencoder/) | Full VAE (encoder + reparameterization + decoder, Paper #63). | `1,406 B` | **95.28%** latent acc (beats 6D PCA) |
| [flow-matching-generator](./models/flow-matching-generator/) | 64-step conditional ODE flow turning noise into 4 shapes (Paper #75). | `983 B` | **100%** mode coverage / -61–94% SWD |

### Frontier architectures, LLMs, and NLP (11 models · 279 B to 3.2 KB)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [microgpt-shakespeare-lm](./models/microgpt-shakespeare-lm/) | Causal multi-head Transformer LM with INT3 weights (Paper #30). | `3,242 B` | **3.149 BPC** (beats trigram) |
| [yelp-sentiment-classifier](./models/yelp-sentiment-classifier/) | Polarity classifier over 38,000 official Yelp reviews (stdlib). | `2,986 B` | **91.96%** acc / 91.95% F1 |
| [dense-semantic-rag](./models/dense-semantic-rag/) | Dense bi-encoder retriever and fact Q&A engine (Paper #34). | `2,494 B` | **92.00% R@1** (vs 2.38% BM25) |
| [word2vec-embeddings](./models/word2vec-embeddings/) | Factorized skip-gram embeddings + analogies (Paper #22). | `1,616 B` | **100.0%** NN / 1,500/1,500 analogies |
| [conll-ner-tagger](./models/conll-ner-tagger/) | Quantized neural context-window tagger on CoNLL-2003. | `1,494 B` | **92.56%** token acc (46,435 tokens) |
| [bpe-subword-tokenizer](./models/bpe-subword-tokenizer/) | Complete 224-merge English BPE tokenizer (Paper #30, stdlib). | `990 B` | **100.0% lossless** / 1.96 B/token |
| [transformer-kv-memory](./models/transformer-kv-memory/) | Learned single-head Q/K/V softmax recall (Paper #15). | `804 B` | **100.0%** across 8,000 unseen queries |
| [latin-language-detector](./models/latin-language-detector/) | 10 Latin-script WiLI-2018 languages, zero Unicode tricks (stdlib). | `682 B` | **97.64%** (5,000 test paragraphs) |
| [sms-spam-filter](./models/sms-spam-filter/) | Offline deduplicated UCI SMS spam detector (stdlib). | `346 B` | **98.45%** acc / **93.94%** spam F1 |
| [mamba-selective-ssm](./models/mamba-selective-ssm/) | Input-selective SSM with 8x length extrapolation (Paper #19). | `297 B` | **100.0%** at L=64/128/256 (vs 26.8% LTI) |
| [lora-rank6-adapter](./models/lora-rank6-adapter/) | Rank-6 LoRA delta lifting a frozen base on shifted MNIST (Paper #35). | `279 B` | **12.34% -> 97.52%** (+85.18 pp) |

### Audio, speech, and biomedical signals (5 models · 398 B to 750 B)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [ecg-anomaly-autoencoder](./models/ecg-anomaly-autoencoder/) | Unsupervised autoencoder trained only on normal ECG5000 beats. | `750 B` | **0.9865 AUROC** / **95.87% F1** |
| [neural-speech-denoiser](./models/neural-speech-denoiser/) | Spectral-mask denoiser on noisy 8 kHz FSDD speech. | `607 B` | **+5.83 dB SNR** (beats Wiener) |
| [musical-pitch-tracker](./models/musical-pitch-tracker/) | Harmonic-aware neural MIDI pitch estimator. | `604 B` | **99.10%** exact MIDI (99% missing-f0) |
| [spoken-digits-fsdd](./models/spoken-digits-fsdd/) | Raw 8 kHz audio spoken-digit classifier (FFT + 2-bit). | `582 B` | **94.67%** official / 69.07% unseen speaker |
| [wearable-activity-har](./models/wearable-activity-har/) | All 6 activities on unseen UCI HAR human subjects. | `398 B` | **94.30%** (2,947 test windows) |

### Code and cybersecurity (3 models · 86 B to 796 B)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [prompt-injection-guard](./models/prompt-injection-guard/) | Offline prompt-injection classifier on Safe-Guard (stdlib). | `796 B` | **96.22%** acc / **93.95% F1** |
| [code-language-id](./models/code-language-id/) | 8 programming languages across 2,554 held-out files (stdlib). | `610 B` | **99.53%** accuracy |
| [phishing-url-detector](./models/phishing-url-detector/) | Raw-URL benchmark rule over 42,608 unseen PhiUSIIL URLs. | `86 B` | **99.77%** acc / **99.68% F1** |

### Astronomy, physics, and scientific AI (6 models · 198 B to 798 B)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [kepler-exoplanet-koi](./models/kepler-exoplanet-koi/) | NASA Kepler confirmed exoplanets vs false positives (host-disjoint). | `798 B` | **97.32%** bal acc / **0.9955 AUROC** |
| [kan-spline-network](./models/kan-spline-network/) | Kolmogorov-Arnold spline net on relativistic physics (Paper #20). | `596 B` | **R² 0.999997** (beats 596 B MLP & poly) |
| [neural-ode-dynamics](./models/neural-ode-dynamics/) | Continuous-time Neural ODE extrapolating unseen trajectories. | `338 B` | **R² 0.99992** (vs 0.629 linear VAR) |
| [pinn-burgers-pde](./models/pinn-burgers-pde/) | Physics-Informed Neural Network solving 1D Burgers' PDE. | `290 B` | **0.00016%** relative L2 error |
| [pulsar-star-hunter](./models/pulsar-star-hunter/) | Separates HTRU2 radio-telescope pulsars from RFI noise. | `225 B` | **98.18%** acc / **89.63% F1** |
| [sdss-star-galaxy-quasar](./models/sdss-star-galaxy-quasar/) | Live SDSS DR17 stars, galaxies, and quasars (zero imports). | `198 B` | **98.05%** (2,000 real objects) |

### Graphs and classical ML papers (5 models · 596 B to 967 B)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [gcn-pubmed-citation](./models/gcn-pubmed-citation/) | 2-hop Graph Convolutional Network on PubMed (Paper #84). | `967 B` | **80.90%** (+5.6 pp over MLP) |
| [rff-kernel-svm](./models/rff-kernel-svm/) | RBF Kernel SVM via Random Fourier Features (Paper #92). | `881 B` | **98.86%** (5 preds behind exact RBF) |
| [micro-gbdt-shuttle](./models/micro-gbdt-shuttle/) | 5 compiled boosted trees on Statlog Shuttle (Paper #95, stdlib). | `758 B` | **99.90%** (14,486/14,500 test) |
| [parametric-umap-projector](./models/parametric-umap-projector/) | Single-pass 64D-to-2D neural manifold projector (Paper #97). | `694 B` | **97.22% 5-NN** / 0.933 trust |
| [bonsai-projected-tree](./models/bonsai-projected-tree/) | Sparse projected shallow tree on PenDigits (Paper #100). | `596 B` | **98.59%** (beats full tree 96.13%) |

### Reinforcement learning, games, and robotics (7 models · 44 B to 1.7 KB)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [alphazero-selfplay-mcts](./models/alphazero-selfplay-mcts/) | Pure self-play policy/value net + 24-sim MCTS (Paper #81). | `1,665 B` | **100% / 99.6%** non-loss; beats MCTS |
| [neural-kalman-filter](./models/neural-kalman-filter/) | Learned nonlinear state tracker through 20% dropouts. | `462 B` | **-66.74% RMSE** (beats linear KFs) |
| [rocket-landing-autopilot](./models/rocket-landing-autopilot/) | 2D rocket autopilot with wind & bounded thrust (zero imports). | `216 B` | **1,000/1,000** soft landings |
| [pendulum-rl-control](./models/pendulum-rl-control/) | Energy-swingup + balance rule for Pendulum-v1 (zero imports). | `130 B` | **-144.40** mean return (1k seeds) |
| [acrobot-rl-100b](./models/acrobot-rl-100b/) | Two-link underactuated arm swing-up policy (zero imports). | `100 B` | **-73.13** mean return (500 seeds) |
| [cartpole-rl-52b](./models/cartpole-rl-52b/) | Single weighted sum balancing CartPole-v1 (zero imports). | `52 B` | **500.0 / 500.0** (1,000 seeds) |
| [mountaincar-rl-44b](./models/mountaincar-rl-44b/) | Directional momentum policy for MountainCarContinuous (zero imports). | `44 B` | **+98.65** mean return (1k seeds) |

### ML-101 classics and symbolic inequalities (7 models · 122 B to 474 B)

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [dry-bean-7class-classifier](./models/dry-bean-7class-classifier/) | 7 dry bean varieties across 13,611 vision-measured beans. | `474 B` | **91.73%** accuracy |
| [wine-cultivar-classifier](./models/wine-cultivar-classifier/) | 3 Italian wine cultivars from chemistry measurements (zero imports). | `206 B` | **97.22%** accuracy |
| [breast-cancer-inequality](./models/breast-cancer-inequality/) | 30-feature folded inequality on UCI WDBC (research only). | `193 B` | **98.25%** acc (1 FN / 1 FP) |
| [mushroom-poison-detector](./models/mushroom-poison-detector/) | 8,124 UCI mushrooms, zero false negatives (not for food safety). | `149 B` | **100.00%** accuracy |
| [banknote-counterfeit-eq](./models/banknote-counterfeit-eq/) | Nonlinear quadratic equation on deduplicated banknotes (zero imports). | `148 B` | **100.00%** acc / 1.000 F1 |
| [palmer-penguins-classifier](./models/palmer-penguins-classifier/) | Adelie, Chinstrap, and Gentoo Antarctic penguins (zero imports). | `147 B` | **100.00%** accuracy |
| [iris-ml101-oneliner](./models/iris-ml101-oneliner/) | Classic ML-101 Iris 3-species flower classifier (zero imports). | `122 B` | **100.00%** accuracy |

---

## Verify locally

```bash
python verify_all.py        # Audits all 64 standalone files: exact byte counts, printable ASCII, SHA-256
python verify_all.py --run  # Re-runs individual model verifiers
```

> [!CAUTION]
> **Research and benchmark demos only.** Medical models (`bloodmnist-microscopy-cnn`, `breast-cancer-inequality`), the food safety model (`mushroom-poison-detector`), and cybersecurity models (`phishing-url-detector`, `prompt-injection-guard`) must never be used for clinical decisions, foraging, or production security.

> [!NOTE]
> **Attribution.** Inspired by [Miles Cranmer's 154-byte MNIST classifier](https://x.com/MilesCranmer/status/2137236204248764563). Every individual folder under `models/<slug>/README.md` credits the original dataset creators, licenses, and landmark research papers used to train and verify that model.

## License

MIT
