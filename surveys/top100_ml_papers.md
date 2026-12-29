# The 100 most influential machine learning and AI papers

A curated survey of foundational research, highly cited papers, and modern breakthroughs through 2026 across 5 categories, paired with ultra-compressed (<10 KB) component implementations in this repository.

## 1. Core deep learning, architectures and optimization (1-20)

| # | Paper | First author and year | arXiv / DOI | Core idea |
|---:|---|---|---|---|
| 1 | Learning Representations by Back-Propagating Errors | Rumelhart, 1986 | 10.1038/323533a0 | Popularized gradient backpropagation through multilayer neural networks. |
| 2 | Gradient-Based Learning Applied to Document Recognition | LeCun, 1998 | 10.1109/5.726791 | Established CNNs (LeNet-5) with convolution, weight sharing, and subsampling. |
| 3 | Long Short-Term Memory | Hochreiter, 1997 | 10.1162/neco.1997.9.8.1735 | Gated memory cells for long-range sequence dependencies. |
| 4 | Rectified Linear Units Improve Restricted Boltzmann Machines | Nair, 2010 | ICML 2010 | Established ReLU as the standard neural activation function. |
| 5 | ImageNet Classification with Deep Convolutional Neural Networks | Krizhevsky, 2012 | NeurIPS 2012 | AlexNet: large-scale GPU-trained CNN with ReLU and dropout on ImageNet. |
| 6 | Dropout: A Simple Way to Prevent Neural Networks from Overfitting | Srivastava, 2014 | JMLR 2014 | Randomly drops activations during training to curb co-adaptation. |
| 7 | Very Deep Convolutional Networks for Large-Scale Image Recognition | Simonyan, 2014 | arXiv:1409.1556 | VGG: stacking small 3x3 convolutions yields strong deep visual features. |
| 8 | Going Deeper with Convolutions | Szegedy, 2014 | arXiv:1409.4842 | Inception: multi-scale parallel convolutional branches. |
| 9 | Adam: A Method for Stochastic Optimization | Kingma, 2014 | arXiv:1412.6980 | Adaptive per-parameter learning rates from first and second gradient moments. |
| 10 | Batch Normalization | Ioffe, 2015 | arXiv:1502.03167 | Minibatch activation normalization for faster, more stable training. |
| 11 | Deep Residual Learning for Image Recognition | He, 2015 | arXiv:1512.03385 | ResNet: identity skip connections enable very deep networks. |
| 12 | U-Net: Convolutional Networks for Biomedical Image Segmentation | Ronneberger, 2015 | arXiv:1505.04597 | Encoder-decoder with multi-scale skip connections for dense segmentation. |
| 13 | Layer Normalization | Ba, 2016 | arXiv:1607.06450 | Per-example feature normalization independent of batch size. |
| 14 | Densely Connected Convolutional Networks | Huang, 2016 | arXiv:1608.06993 | DenseNet: concatenates each layer with all preceding feature maps. |
| 15 | Attention Is All You Need | Vaswani, 2017 | arXiv:1706.03762 | Transformer: multi-head self-attention for sequence modeling. |
| 16 | MobileNets: Efficient CNNs for Mobile Vision Applications | Howard, 2017 | arXiv:1704.04861 | Depthwise separable convolutions for compact visual inference. |
| 17 | EfficientNet: Rethinking Model Scaling for CNNs | Tan, 2019 | arXiv:1905.11946 | Compound scaling across depth, width, and resolution. |
| 18 | An Image Is Worth 16x16 Words (ViT) | Dosovitskiy, 2020 | arXiv:2010.11929 | Vision Transformer treating image patches as sequence tokens. |
| 19 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | Gu, 2023 | arXiv:2312.00752 | Input-selective state-space dynamics with linear sequence scaling. |
| 20 | KAN: Kolmogorov-Arnold Networks | Liu, 2024 | arXiv:2404.19756 | Learnable univariate spline functions on network edges. |

## 2. NLP, LLMs, embeddings and reasoning (21-43)

| # | Paper | First author and year | arXiv / DOI | Core idea |
|---:|---|---|---|---|
| 21 | A Neural Probabilistic Language Model | Bengio, 2003 | JMLR 2003 | Distributed word representations learned jointly with next-word prediction. |
| 22 | Efficient Estimation of Word Representations in Vector Space (Word2Vec) | Mikolov, 2013 | arXiv:1301.3781 | CBOW and Skip-gram semantic word embeddings. |
| 23 | Distributed Representations of Words and Phrases | Mikolov, 2013 | arXiv:1310.4546 | Negative sampling and phrase compositionality. |
| 24 | GloVe: Global Vectors for Word Representation | Pennington, 2014 | EMNLP 2014 | Embeddings from global word co-occurrence regression. |
| 25 | Sequence to Sequence Learning with Neural Networks | Sutskever, 2014 | arXiv:1409.3215 | Encoder-decoder RNN mapping variable-length sequences. |
| 26 | Neural Machine Translation by Jointly Learning to Align and Translate | Bahdanau, 2014 | arXiv:1409.0473 | Additive attention over encoder hidden states. |
| 27 | Deep Contextualized Word Representations (ELMo) | Peters, 2018 | arXiv:1802.05365 | Contextual embeddings from bidirectional language models. |
| 28 | Improving Language Understanding by Generative Pre-Training (GPT) | Radford, 2018 | OpenAI 2018 | Generative Transformer pretraining plus supervised fine-tuning. |
| 29 | BERT: Pre-training of Deep Bidirectional Transformers | Devlin, 2018 | arXiv:1810.04805 | Masked language modeling for transferable bidirectional representations. |
| 30 | Language Models are Unsupervised Multitask Learners (GPT-2) | Radford, 2019 | OpenAI 2019 | Byte-level BPE and zero-shot task transfer from next-token prediction. |
| 31 | RoBERTa: A Robustly Optimized BERT Pretraining Approach | Liu, 2019 | arXiv:1907.11692 | Dynamic masking and scaled BERT pretraining. |
| 32 | Exploring the Limits of Transfer Learning (T5) | Raffel, 2019 | arXiv:1910.10683 | Unified text-to-text Transformer across NLP tasks. |
| 33 | Language Models are Few-Shot Learners (GPT-3) | Brown, 2020 | arXiv:2005.14165 | In-context learning at scale. |
| 34 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG) | Lewis, 2020 | arXiv:2005.11401 | Combines learned dense retrieval with generation over external memory. |
| 35 | LoRA: Low-Rank Adaptation of Large Language Models | Hu, 2021 | arXiv:2106.09685 | Adapts frozen models via compact trainable low-rank matrices. |
| 36 | Chain-of-Thought Prompting Elicits Reasoning in LLMs | Wei, 2022 | arXiv:2201.11903 | Intermediate reasoning steps improve multi-step problem solving. |
| 37 | Training Compute-Optimal Large Language Models (Chinchilla) | Hoffmann, 2022 | arXiv:2203.15556 | Compute-optimal scaling between parameters and training tokens. |
| 38 | FlashAttention: Fast and Memory-Efficient Exact Attention | Dao, 2022 | arXiv:2205.14135 | IO-aware tiled online softmax for exact attention. |
| 39 | LLaMA: Open and Efficient Foundation Language Models | Touvron, 2023 | arXiv:2302.13971 | Strong open-weight LLMs trained on high token counts. |
| 40 | GPT-4 Technical Report | OpenAI, 2023 | arXiv:2303.08774 | Multimodal frontier LLM capabilities and evaluations. |
| 41 | DeepSeek-R1: Incentivizing Reasoning via Reinforcement Learning | DeepSeek-AI, 2025 | arXiv:2501.12948 | Emergent reasoning via RL with verifiable rewards. |
| 42 | Conditional Memory via Scalable Lookup (Engram) | Cheng, 2026 | arXiv:2601.07372 | Conditional lookup memory as a new sparsity axis for LLMs. |
| 43 | DeepSeek-V4: Million-Token Context Intelligence | DeepSeek-AI, 2026 | arXiv:2606.19348 | Compressed attention and MoE for million-token contexts. |

## 3. Computer vision, detection, segmentation and restoration (44-61)

| # | Paper | First author and year | arXiv / DOI | Core idea |
|---:|---|---|---|---|
| 44 | Distinctive Image Features from Scale-Invariant Keypoints (SIFT) | Lowe, 2004 | IJCV 2004 | Scale- and rotation-invariant local visual keypoints. |
| 45 | Histograms of Oriented Gradients (HOG) | Dalal, 2005 | CVPR 2005 | Gradient orientation histograms for object shape representation. |
| 46 | Rich Feature Hierarchies (R-CNN) | Girshick, 2013 | arXiv:1311.2524 | CNN features on region proposals for object detection. |
| 47 | Fast R-CNN | Girshick, 2015 | arXiv:1504.08083 | Shared convolutional features with RoI pooling and joint heads. |
| 48 | Faster R-CNN | Ren, 2015 | arXiv:1506.01497 | Learned Region Proposal Networks sharing backbone features. |
| 49 | You Only Look Once (YOLO) | Redmon, 2015 | arXiv:1506.02640 | Single-shot unified bounding box and class prediction. |
| 50 | SSD: Single Shot MultiBox Detector | Liu, 2015 | arXiv:1512.02325 | Multi-scale anchor-based single-shot detection. |
| 51 | Fully Convolutional Networks for Semantic Segmentation (FCN) | Long, 2014 | arXiv:1411.4038 | Dense per-pixel classification via fully convolutional networks. |
| 52 | Mask R-CNN | He, 2017 | arXiv:1703.06870 | Parallel instance mask branch added to Faster R-CNN. |
| 53 | Image Super-Resolution Using Deep CNNs (SRCNN) | Dong, 2014/15 | arXiv:1501.00092 | End-to-end learned low-to-high resolution image mapping. |
| 54 | Beyond a Gaussian Denoiser (DnCNN) | Zhang, 2016 | arXiv:1608.03981 | Residual learning predicting noise to subtract from noisy images. |
| 55 | End-to-End Object Detection with Transformers (DETR) | Carion, 2020 | arXiv:2005.12872 | Direct set prediction with object queries and bipartite matching. |
| 56 | Learning Transferable Visual Models From Natural Language (CLIP) | Radford, 2021 | arXiv:2103.00020 | Contrastive image-text dual encoder enabling zero-shot transfer. |
| 57 | Swin Transformer | Liu, 2021 | arXiv:2103.14030 | Hierarchical vision Transformer with shifted local windows. |
| 58 | Emerging Properties in Self-Supervised Vision Transformers (DINO) | Caron, 2021 | arXiv:2104.14294 | Self-distillation without labels produces semantic visual features. |
| 59 | Segment Anything (SAM) | Kirillov, 2023 | arXiv:2304.02643 | Promptable foundation model for image segmentation. |
| 60 | NeRF: Representing Scenes as Neural Radiance Fields | Mildenhall, 2020 | arXiv:2003.08934 | Continuous coordinate-based neural fields for view synthesis. |
| 61 | 3D Gaussian Splatting | Kerbl, 2023 | arXiv:2308.04079 | Differentiable anisotropic Gaussian primitives for real-time rendering. |

## 4. Generative models (62-75)

| # | Paper | First author and year | arXiv / DOI | Core idea |
|---:|---|---|---|---|
| 62 | Reducing the Dimensionality of Data with Neural Networks | Hinton, 2006 | Science 2006 | Deep autoencoders for compact learned representations. |
| 63 | Auto-Encoding Variational Bayes (VAE) | Kingma, 2013 | arXiv:1312.6114 | Probabilistic encoder-decoder with reparameterization trick. |
| 64 | Generative Adversarial Nets (GAN) | Goodfellow, 2014 | arXiv:1406.2661 | Adversarial generator-discriminator game for synthesis. |
| 65 | A Neural Algorithm of Artistic Style | Gatys, 2015 | arXiv:1508.06576 | Separates content and Gram-matrix style statistics. |
| 66 | DCGAN | Radford, 2015 | arXiv:1511.06434 | Stable convolutional architecture for adversarial generation. |
| 67 | Pixel Recurrent Neural Networks | van den Oord, 2016 | arXiv:1601.06759 | Autoregressive pixel-by-pixel image likelihood modeling. |
| 68 | Wasserstein GAN | Arjovsky, 2017 | arXiv:1701.07875 | Earth-Mover distance objective for stable GAN gradients. |
| 69 | Image-to-Image Translation with cGANs (Pix2pix) | Isola, 2016 | arXiv:1611.07004 | Paired conditional adversarial image translation. |
| 70 | Unpaired Image-to-Image Translation (CycleGAN) | Zhu, 2017 | arXiv:1703.10593 | Cycle-consistency loss for unpaired domain translation. |
| 71 | StyleGAN | Karras, 2018 | arXiv:1812.04948 | Multi-scale style modulation for controllable synthesis. |
| 72 | Denoising Diffusion Probabilistic Models (DDPM) | Ho, 2020 | arXiv:2006.11239 | Iterative reverse denoising from Gaussian noise. |
| 73 | Score-Based Generative Modeling through SDEs | Song, 2020 | arXiv:2011.13456 | Unified continuous-time SDE formulation of diffusion/score matching. |
| 74 | Latent Diffusion Models (Stable Diffusion) | Rombach, 2021 | arXiv:2112.10752 | Diffusion inside a compact perceptual latent space. |
| 75 | Flow Matching for Generative Modeling | Lipman, 2022 | arXiv:2210.02747 | Simulation-free training of continuous normalizing flow vector fields. |

## 5. Reinforcement learning, graphs, audio, science and classical ML (76-100)

| # | Paper | First author and year | arXiv / DOI | Core idea |
|---:|---|---|---|---|
| 76 | Q-learning | Watkins, 1992 | Machine Learning 1992 | Model-free temporal-difference action-value learning. |
| 77 | Playing Atari with Deep Reinforcement Learning | Mnih, 2013 | arXiv:1312.5602 | Deep Q-learning from raw pixels with experience replay. |
| 78 | Human-Level Control through Deep RL (DQN) | Mnih, 2015 | Nature 2015 | Stabilized DQN with target networks across Atari games. |
| 79 | Mastering the Game of Go (AlphaGo) | Silver, 2016 | Nature 2016 | Policy/value neural networks combined with MCTS. |
| 80 | Mastering the Game of Go without Human Knowledge (AlphaGo Zero) | Silver, 2017 | Nature 2017 | Pure self-play reinforcement learning without human games. |
| 81 | Mastering Chess and Shogi by Self-Play (AlphaZero) | Silver, 2017 | arXiv:1712.01815 | General self-play neural MCTS across board games. |
| 82 | Proximal Policy Optimization Algorithms (PPO) | Schulman, 2017 | arXiv:1707.06347 | Clipped surrogate policy-gradient optimization. |
| 83 | Soft Actor-Critic (SAC) | Haarnoja, 2018 | arXiv:1801.01290 | Maximum-entropy off-policy continuous control. |
| 84 | Semi-Supervised Classification with GCNs | Kipf, 2016 | arXiv:1609.02907 | Spectral normalized neighborhood aggregation on graphs. |
| 85 | Inductive Representation Learning on Large Graphs (GraphSAGE) | Hamilton, 2017 | arXiv:1706.02216 | Inductive sampled neighborhood aggregation for unseen nodes. |
| 86 | Graph Attention Networks (GAT) | Velickovic, 2017 | arXiv:1710.10903 | Learned attention weights over graph neighbors. |
| 87 | WaveNet: A Generative Model for Raw Audio | van den Oord, 2016 | arXiv:1609.03499 | Dilated causal convolutions for raw waveform generation. |
| 88 | wav2vec 2.0 | Baevski, 2020 | arXiv:2006.11477 | Self-supervised contrastive masked speech representations. |
| 89 | Robust Speech Recognition (Whisper) | Radford, 2022 | arXiv:2212.04356 | Weakly supervised multilingual speech recognition. |
| 90 | AlphaFold2 | Jumper, 2021 | Nature 2021 | Attention and geometric reasoning for atomic protein structure. |
| 91 | AlphaFold 3 | Abramson, 2024 | Nature 2024 | Diffusion-based biomolecular complex structure prediction. |
| 92 | Support-Vector Networks (SVM) | Cortes, 1995 | Machine Learning 1995 | Maximum-margin classification with kernel trick. |
| 93 | Random Forests | Breiman, 2001 | Machine Learning 2001 | Bagged randomized decision tree ensembles. |
| 94 | Greedy Function Approximation (GBM) | Friedman, 2001 | Annals of Statistics 2001 | Additive gradient boosting over weak learners. |
| 95 | XGBoost | Chen, 2016 | arXiv:1603.02754 | Regularized, sparsity-aware scalable gradient-boosted trees. |
| 96 | Visualizing Data using t-SNE | van der Maaten, 2008 | JMLR 2008 | Student-t neighborhood embedding for visual dimensionality reduction. |
| 97 | UMAP | McInnes, 2018 | arXiv:1802.03426 | Manifold approximation and topological graph projection. |
| 98 | Least Squares Quantization in PCM (k-means) | Lloyd, 1982 | IEEE TIT 1982 | Iterative centroid quantization algorithm. |
| 99 | Nearest Neighbor Pattern Classification (k-NN) | Cover, 1967 | IEEE TIT 1967 | Nonparametric classification by nearest labeled neighbors. |
| 100 | Bonsai: Resource-efficient ML in 2 KB RAM for IoT | Kumar, 2017 | ICML 2017 | Sparse projected shallow tree for kilobyte-scale ML inference. |
