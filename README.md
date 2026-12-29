<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./assets/banner-light.png">
  <img alt="tiny-ml interactive showcase banner" src="./assets/banner-light.png">
</picture>

# tiny-ml

64 ultra-compressed machine learning and AI models totaling **67,896 bytes combined** (weights, feature extraction, and inference code included). Every file is plain printable ASCII Python, 47 of the 64 fit under 1,000 bytes, and 63 of 64 run with zero external weight files (the 279-byte LoRA adapter adapts a bundled 26 KB frozen base model).

Explore the interactive browser showcase at **[labs.anaskhan.me/tiny-ml](https://labs.anaskhan.me/tiny-ml/)**.

## What we are doing and what inspired it

On December 27, 2026, Miles Cranmer published a [154-byte MNIST digit classifier](https://x.com/MilesCranmer/status/2137236204248764563) in plain Python and NumPy that hit 95.11% on the 10,000-image MNIST test set by multiplying an image with its own second derivatives, taking low-frequency inverse FFT coefficients, and expanding 57 ASCII bytes into 570 weights through 64-bit integer overflow.

We reproduced his result first (`models/mnist-154b-reference/`), then asked a bigger question: what happens if you apply extreme mathematical and architectural compression across the rest of machine learning? Not just handwritten digits, and not just classifiers, but core components from the [Top 100 ML/AI papers](./surveys/top100_ml_papers.md) and [Top 100 ML datasets](./surveys/top100_ml_datasets.md): vision CNNs, Vision Transformers, CLIP, YOLO, U-Net, SAM, SRCNN, DnCNN, inpainting, style transfer, DDPM diffusion, Flow Matching, VAEs, SIREN neural fields, 2D Gaussian splatting, Transformers, Mamba SSMs, BPE tokenizers, Word2Vec, RAG, LoRA, Micro-GPT, AlphaZero, KAN, PINNs, Neural ODEs, graph neural networks, audio DSP, astronomy, RL control, cybersecurity, and classic ML-101 benchmarks.

Each model lives in its own folder under `models/<slug>/` with its verbatim standalone source, training script, verifier, dataset provenance, train/test split, real computed confusion matrix (or error breakdown), and a plain technical explanation of why it works.

## What we found out

1. **Low-bit quantization-aware training beats naive weight packing every time.** Training directly with 2-bit and 3-bit fake quantization, folded batch normalization, and Base85 storage let a 6-layer Fashion-MNIST CNN reach 91.63% in 6,603 bytes (beating the 2026 *Kilobyte Models* paper's 89.11% benchmark) and a 4-layer KMNIST CNN reach 90.89% in 1,884 bytes.
2. **Symmetry sharing multiplies capacity for free.** Running one small learned residual network across 90-degree rotations or reflections gave our 862-byte SRCNN upscaler (+2.02 dB over bicubic on Set5) and 964-byte neural inpainter (+1.85 dB over harmonic diffusion on Set5) four times the directional filter capacity at zero weight cost.
3. **Analytical priors do the heavy lifting.** Fixed FFTs, DCTs, harmonic diffusion, normalized graph adjacency powers, and Cole-Hopf transforms move structural work out of learned weights. That let a 967-byte PubMed GCN hit 80.90% (+5.6 pp over a feature-only MLP) and a 290-byte Burgers' PDE PINN reach 0.00016% relative L2 error.
4. **Folding normalization eliminates whole parameter vectors.** Absorbing training mean and standard deviation into linear or quadratic coefficients shrank tabular, medical, astronomy, and RL models down to 44 to 398 bytes.
5. **Compression exposes real dataset limits honestly.** Official splits with shared speakers (FSDD: 94.67% official vs 69.07% unseen speakers) or formatting quirks (PhiUSIIL URLs) look far easier than true out-of-distribution tests. Every model folder records those caveats alongside its confusion matrix.

## All 64 models

Click any project name to open its folder with full verbatim code, dataset split, confusion matrix, and technical breakdown.

### Computer vision and medical imaging

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [fashion-mnist-cnn](./models/fashion-mnist-cnn/) | Classifies 10 clothing categories with a 6-layer 3-bit QAT CNN. | 6,603 B | 91.63% (10k official test) |
| [eurosat-satellite-cnn](./models/eurosat-satellite-cnn/) | Identifies 10 Sentinel-2 RGB satellite land-cover classes. | 4,313 B | 92.74% (4,050 held-out tiles) |
| [yolo-object-detector](./models/yolo-object-detector/) | Single-shot multi-object bounding box and class detector (Paper #49). | 3,377 B | 91.21% mAP@0.5 (1,000 scenes) |
| [sign-language-asl-cnn](./models/sign-language-asl-cnn/) | Recognizes 24 static American Sign Language alphabet gestures. | 2,890 B | 99.11% (7,172 official test) |
| [clip-dual-encoder](./models/clip-dual-encoder/) | Contrastive image and text dual encoder for zero-shot retrieval (Paper #56). | 2,868 B | 92.29% I2T / 97.57% T2I (10k test) |
| [bloodmnist-microscopy-cnn](./models/bloodmnist-microscopy-cnn/) | Classifies 8 human blood cell types from RGB microscopy (research only). | 2,354 B | 91.61% acc / 0.902 F1 (3,421 test) |
| [vision-transformer-vit](./models/vision-transformer-vit/) | Pure convolution-free Vision Transformer with 7x7 patches (Paper #18). | 2,171 B | 95.54% (10k official MNIST) |
| [kmnist-hiragana-cnn](./models/kmnist-hiragana-cnn/) | Reads 10 ancient cursive Japanese hiragana characters with 2-bit convs. | 1,884 B | 90.89% (10k official test) |
| [unet-pixel-segmenter](./models/unet-pixel-segmenter/) | Encoder-decoder pixel segmenter with skip connections (Paper #12). | 1,308 B | 92.91% Dice (beats no-skip 85.9%) |
| [sam-prompt-segmenter](./models/sam-prompt-segmenter/) | Segments only the clicked object in multi-object scenes (Paper #59). | 484 B | 99.97% Dice (1,000 synthetic scenes) |
| [mnist-154b-reference](./models/mnist-154b-reference/) | Verified Cranmer 154 B MNIST reference plus our from-scratch search. | 154 B | 95.11% original / 93.96% ours |

### Image restoration and neural rendering

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [gaussian-splatting-2d](./models/gaussian-splatting-2d/) | Renders a natural photo from 93 anisotropic Gaussian splats (Paper #61). | 995 B | 21.82 dB PSNR / 0.634 SSIM |
| [neural-image-inpainting](./models/neural-image-inpainting/) | Restores 50% missing pixels via harmonic diffusion + rotated MLP. | 964 B | 34.66 dB Set5 / 31.18 dB Set14 |
| [neural-style-transfer](./models/neural-style-transfer/) | Feed-forward CNN converting arbitrary photos into woodcut prints (Paper #65). | 960 B | 98.89% Gram style-loss drop |
| [dncnn-photo-denoiser](./models/dncnn-photo-denoiser/) | Residual Gaussian denoiser at sigma=25 (Paper #54). | 928 B | 28.36 dB overall (beats Wiener & Gaussian) |
| [srcnn-super-resolution](./models/srcnn-super-resolution/) | 2x neural image upscaler with reflection-shared weights (Paper #53). | 862 B | Beats bicubic on 19/19 photos (+2.02 dB Set5) |
| [siren-neural-photo](./models/siren-neural-photo/) | Continuous resolution-independent SIREN neural photo (Paper #60). | 489 B | 536x compression / 17.76 dB PSNR |

### Generative models

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [ddpm-diffusion-generator](./models/ddpm-diffusion-generator/) | Iterative reverse-diffusion digit generator from Gaussian noise (Paper #72). | 1,791 B | 100.0% recognition with diversity |
| [variational-autoencoder](./models/variational-autoencoder/) | Full VAE (encoder, reparameterization, and decoder) in one file (Paper #63). | 1,406 B | 95.28% latent acc / beats 6D PCA |
| [flow-matching-generator](./models/flow-matching-generator/) | 64-step conditional ODE flow turning noise into 4 shapes (Paper #75). | 983 B | 100% mode coverage / 61-94% lower SWD |

### Frontier architectures, LLMs, and NLP

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [microgpt-shakespeare-lm](./models/microgpt-shakespeare-lm/) | Causal multi-head Transformer LM with INT3 weights (Paper #30). | 3,242 B | 3.149 BPC on 111k chars (beats trigram) |
| [yelp-sentiment-classifier](./models/yelp-sentiment-classifier/) | Polarity classifier over 38,000 official Yelp reviews (stdlib only). | 2,986 B | 91.96% acc / 91.95% F1 |
| [dense-semantic-rag](./models/dense-semantic-rag/) | Dense bi-encoder retriever and fact Q&A engine (Paper #34). | 2,494 B | 92.00% R@1 (vs 2.38% BM25 on paraphrases) |
| [word2vec-embeddings](./models/word2vec-embeddings/) | Factorized skip-gram embeddings and analogy solver (Paper #22). | 1,616 B | 100.0% NN acc / 1,500/1,500 analogies |
| [conll-ner-tagger](./models/conll-ner-tagger/) | Quantized neural context-window tagger on CoNLL-2003 tokens. | 1,494 B | 92.56% token accuracy (46,435 tokens) |
| [bpe-subword-tokenizer](./models/bpe-subword-tokenizer/) | Complete 224-merge English BPE encoder and decoder (Paper #30, stdlib only). | 990 B | 100.0% lossless / 1.96 B/token |
| [transformer-kv-memory](./models/transformer-kv-memory/) | Learned single-head Q/K/V softmax associative memory (Paper #15). | 804 B | 100.0% across 8,000 unseen queries |
| [latin-language-detector](./models/latin-language-detector/) | Classifies 10 Latin-script WiLI-2018 languages with zero Unicode tricks (stdlib). | 682 B | 97.64% (5,000 test paragraphs) |
| [sms-spam-filter](./models/sms-spam-filter/) | Offline deduplicated UCI SMS spam detector (stdlib only). | 346 B | 98.45% acc / 93.94% spam F1 |
| [mamba-selective-ssm](./models/mamba-selective-ssm/) | Input-selective state-space memory with 8x length extrapolation (Paper #19). | 297 B | 100.0% at L=64/128/256 (vs 26.8% LTI) |
| [lora-rank6-adapter](./models/lora-rank6-adapter/) | Rank-6 LoRA delta lifting a frozen base model on shifted MNIST (Paper #35). | 279 B | 12.34% -> 97.52% (+85.18 pp) |

### Audio, speech, and biomedical signals

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [ecg-anomaly-autoencoder](./models/ecg-anomaly-autoencoder/) | Unsupervised autoencoder trained only on normal ECG5000 heartbeats (Paper #62). | 750 B | 0.9865 AUROC / 95.87% F1 (4,500 test) |
| [neural-speech-denoiser](./models/neural-speech-denoiser/) | Spectral-mask speech denoiser on noisy 8 kHz FSDD recordings. | 607 B | +5.83 dB SNR (beats Wiener & spec-sub) |
| [musical-pitch-tracker](./models/musical-pitch-tracker/) | Harmonic-aware neural MIDI pitch estimator on noisy multi-timbre audio. | 604 B | 99.10% exact MIDI (99% missing-f0) |
| [spoken-digits-fsdd](./models/spoken-digits-fsdd/) | Raw 8 kHz audio spoken-digit classifier using FFT + 2-bit weights. | 582 B | 94.67% official / 69.07% unseen speaker |
| [wearable-activity-har](./models/wearable-activity-har/) | Recognizes all 6 human activities on unseen UCI HAR test subjects. | 398 B | 94.30% (2,947 subject-disjoint windows) |

### Code and cybersecurity

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [prompt-injection-guard](./models/prompt-injection-guard/) | Offline prompt-injection classifier on Safe-Guard test split (stdlib only). | 796 B | 96.22% acc / 93.95% F1 |
| [code-language-id](./models/code-language-id/) | Identifies 8 programming languages across 2,554 held-out files (stdlib only). | 610 B | 99.53% accuracy |
| [phishing-url-detector](./models/phishing-url-detector/) | Raw-URL classifier over 42,608 unseen-domain PhiUSIIL URLs (benchmark demo). | 86 B | 99.77% acc / 99.68% F1 |

### Astronomy, physics, and scientific AI

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [kepler-exoplanet-koi](./models/kepler-exoplanet-koi/) | Classifies NASA Kepler confirmed exoplanets vs false positives (host-disjoint). | 798 B | 97.32% bal acc / 0.9955 AUROC |
| [kan-spline-network](./models/kan-spline-network/) | Kolmogorov-Arnold spline network on relativistic velocity addition (Paper #20). | 596 B | R² 0.999997 (beats 596 B MLP & poly) |
| [neural-ode-dynamics](./models/neural-ode-dynamics/) | Continuous-time Neural ODE extrapolating unseen nonlinear trajectories. | 338 B | R² 0.99992 (vs 0.629 linear VAR) |
| [pinn-burgers-pde](./models/pinn-burgers-pde/) | Physics-Informed Neural Network solving 1D viscous Burgers' PDE. | 290 B | 0.00016% relative L2 error |
| [pulsar-star-hunter](./models/pulsar-star-hunter/) | Separates HTRU2 radio-telescope pulsars from interference noise. | 225 B | 98.18% acc / 89.63% F1 |
| [sdss-star-galaxy-quasar](./models/sdss-star-galaxy-quasar/) | Classifies live SDSS DR17 celestial objects into stars, galaxies, and quasars. | 198 B | 98.05% (2,000 real objects, stdlib only) |

### Graphs and classical ML papers

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [gcn-pubmed-citation](./models/gcn-pubmed-citation/) | Two-hop Graph Convolutional Network on Planetoid PubMed (Paper #84). | 967 B | 80.90% (+5.6 pp over feature-only MLP) |
| [rff-kernel-svm](./models/rff-kernel-svm/) | RBF Kernel SVM via seeded Random Fourier Features on PenDigits (Paper #92). | 881 B | 98.86% (5 preds behind exact RBF-SVM) |
| [micro-gbdt-shuttle](./models/micro-gbdt-shuttle/) | Five compiled gradient-boosted trees on Statlog Shuttle (Paper #95, stdlib). | 758 B | 99.90% (14,486/14,500 official test) |
| [parametric-umap-projector](./models/parametric-umap-projector/) | Single-pass 64D-to-2D neural manifold projector on Optical Digits (Paper #97). | 694 B | 97.22% 5-NN / 0.933 trustworthiness |
| [bonsai-projected-tree](./models/bonsai-projected-tree/) | Sparse projected shallow tree with nonlinear leaves on PenDigits (Paper #100). | 596 B | 98.59% (beats full tree 96.13%) |

### Reinforcement learning, games, and robotics

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [alphazero-selfplay-mcts](./models/alphazero-selfplay-mcts/) | Pure self-play policy/value net + 24-sim MCTS player (Paper #81). | 1,665 B | 100%/99.6% non-loss vs random; beats uniform MCTS |
| [neural-kalman-filter](./models/neural-kalman-filter/) | Learned nonlinear state tracker through 20% sensor dropouts. | 462 B | 66.74% RMSE drop (beats tuned linear KFs) |
| [rocket-landing-autopilot](./models/rocket-landing-autopilot/) | Guides a 2D rocket with wind and bounded thrust onto its pad (zero imports). | 216 B | 1,000/1,000 soft landings (0.012 m max err) |
| [pendulum-rl-control](./models/pendulum-rl-control/) | Energy-swingup and balance torque rule on Gymnasium Pendulum-v1 (zero imports). | 130 B | -144.40 mean return (1,000 unseen seeds) |
| [acrobot-rl-100b](./models/acrobot-rl-100b/) | Two-link underactuated robotic arm swing-up policy (zero imports). | 100 B | -73.13 mean return (500 unseen seeds) |
| [cartpole-rl-52b](./models/cartpole-rl-52b/) | Single weighted sum balancing Gymnasium CartPole-v1 (zero imports). | 52 B | 500.0 / 500.0 across 1,000 unseen seeds |
| [mountaincar-rl-44b](./models/mountaincar-rl-44b/) | Directional momentum policy for MountainCarContinuous-v0 (zero imports). | 44 B | +98.65 mean return (1,000 unseen seeds) |

### ML-101 classics and symbolic inequalities

| Model | What it does | Size | Verified test result |
|---|---|---:|---|
| [dry-bean-7class-classifier](./models/dry-bean-7class-classifier/) | Classifies 7 dry bean varieties across 13,611 vision-measured beans. | 474 B | 91.73% accuracy |
| [wine-cultivar-classifier](./models/wine-cultivar-classifier/) | Separates 3 Italian wine cultivars from chemistry measurements (zero imports). | 206 B | 97.22% accuracy |
| [breast-cancer-inequality](./models/breast-cancer-inequality/) | 30-feature folded linear inequality on UCI WDBC (research only, zero imports). | 193 B | 98.25% acc (1 FN / 1 FP) |
| [mushroom-poison-detector](./models/mushroom-poison-detector/) | Classifies 8,124 UCI mushrooms with zero false negatives (not for food safety). | 149 B | 100.00% accuracy (zero imports) |
| [banknote-counterfeit-eq](./models/banknote-counterfeit-eq/) | Nonlinear quadratic equation on deduplicated UCI banknotes (zero imports). | 148 B | 100.00% acc / 1.000 F1 |
| [palmer-penguins-classifier](./models/palmer-penguins-classifier/) | Classifies Adelie, Chinstrap, and Gentoo Antarctic penguins (zero imports). | 147 B | 100.00% accuracy |
| [iris-ml101-oneliner](./models/iris-ml101-oneliner/) | Classic ML-101 Iris 3-species flower classifier (zero imports). | 122 B | 100.00% accuracy |

## Reference surveys

- [Top 100 ML/AI datasets for compression](./surveys/top100_ml_datasets.md)
- [Top 100 influential ML/AI research papers](./surveys/top100_ml_papers.md)

## Verify locally

```bash
python verify_all.py        # Audits all 64 standalone files: exact byte counts, printable ASCII, SHA-256
python verify_all.py --run  # Re-runs individual model verifiers
```

## Caveats and safety

Medical models (`bloodmnist-microscopy-cnn`, `breast-cancer-inequality`), the food safety model (`mushroom-poison-detector`), and cybersecurity models (`phishing-url-detector`, `prompt-injection-guard`) are benchmark compression experiments only. Never use them for clinical decisions, foraging, or production security.

## License

MIT
