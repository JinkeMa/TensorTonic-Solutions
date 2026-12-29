# TensorTonic Solutions

Welcome to my TensorTonic solutions repository!

Here you'll find my solutions to various machine learning and deep learning problems from [TensorTonic](https://tensortonic.com).

## What is TensorTonic?

TensorTonic is a platform where you can implement core algorithms of Machine Learning from scratch.

This repository contains my personal solutions to these problems, automatically synchronized from the platform.

<!-- tensortonic:start -->
# tink's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com/?utm_source=github&utm_medium=community&utm_campaign=solutions).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/suoliweng.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description |
|---|---|
| [Implement AdaDelta Update Step](https://www.tensortonic.com/problems/adadelta-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized AdaDelta update in NumPy using running gradient and parameter-update averages without a manual learning rate. |
| [Implement Adam Optimizer Step](https://www.tensortonic.com/problems/adam-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one vectorized Adam optimizer step in NumPy with first and second moments, bias correction, and elementwise parameter updates. |
| [Anchor Box Generation](https://www.tensortonic.com/problems/anchor-box-generation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate object-detection anchor boxes across a feature grid for every scale and aspect-ratio combination. |
| [Argmin](https://www.tensortonic.com/problems/argmin?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a parallel CUDA argmin reduction that returns the lowest index when multiple elements share the minimum. |
| [Train a Tiny Micrograd MLP](https://www.tensortonic.com/problems/autograd-l08-train-tiny-micrograd-mlp?utm_source=github&utm_medium=community&utm_campaign=solutions) | Train a supplied scalar-output MLP with manual reverse-mode differentiation and deterministic gradient descent. |
| [1D Convolution](https://www.tensortonic.com/problems/conv-1d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement 1D cross-correlation in CUDA with one thread per output element and register accumulation over the kernel. |
| [2D Convolution](https://www.tensortonic.com/problems/conv-2d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement 2D cross-correlation in CUDA with a two-dimensional grid, row-major indexing, and per-output accumulation. |
| [3D Convolution](https://www.tensortonic.com/problems/conv-3d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement naive 3D cross-correlation in CUDA with a three-dimensional launch grid and row-major flattened indexing. |
| [Cross-Entropy Loss](https://www.tensortonic.com/problems/cross-entropy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement numerically stable mean cross-entropy loss in CUDA using row-wise log-sum-exp and batch reduction. |
| [Named-Dimension Batched Attention Scores](https://www.tensortonic.com/problems/cs336-l02-einsum-attention-scores?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute batched multi-head query-key scores by contracting only the head-width dimension. |
| [Gradient Accumulation Equivalence](https://www.tensortonic.com/problems/cs336-l02-gradient-accumulation-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Combine mean-loss gradients from unequal microbatches into one full-batch mean gradient, then apply a single SGD update. |
| [Transformer Training FLOP Estimator](https://www.tensortonic.com/problems/cs336-l02-training-flop-estimator?utm_source=github&utm_medium=community&utm_campaign=solutions) | Estimate one training step from forward matrix multiplications and a supplied forward attention cost. |
| [Mixed-Precision Training Memory Accountant](https://www.tensortonic.com/problems/cs336-l02-training-memory-accountant?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute exact storage for parameters, gradients, saved activations, and optimizer state from tensor shapes and byte widths. |
| [Causal Grouped-Query Attention](https://www.tensortonic.com/problems/cs336-l03-causal-grouped-query-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute causal scaled dot-product attention in which each contiguous group of query heads shares one key/value head. |
| [Parameter-Matched SwiGLU Block](https://www.tensortonic.com/problems/cs336-l03-parameter-matched-swiglu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Choose a parameter-matched SwiGLU hidden width under an available-width limit, then evaluate the bias-free block. |
| [RMSNorm Forward Pass](https://www.tensortonic.com/problems/cs336-l03-rmsnorm-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Normalize each final-dimension vector by its root mean square and apply the learned scale without mean subtraction. |
| [Rotary Query and Key Embeddings](https://www.tensortonic.com/problems/cs336-l03-rotary-query-key-embeddings?utm_source=github&utm_medium=community&utm_campaign=solutions) | Rotate each adjacent coordinate pair of query and key vectors by a position-dependent angle. |
| [Gated DeltaNet State Update](https://www.tensortonic.com/problems/cs336-l04-gated-deltanet-scan?utm_source=github&utm_medium=community&utm_campaign=solutions) | Decay the recurrent state, erase its component along a unit key, write the new value, and read the just-updated state. |
| [Parallel and Recurrent Linear Attention](https://www.tensortonic.com/problems/cs336-l04-linear-attention-duality?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute causal softmax-free linear attention through both a parallel formulation and a recurrent state scan. |
| [Mamba 2 Gated State Scan](https://www.tensortonic.com/problems/cs336-l04-mamba2-gated-state-scan?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply a gated recurrent state update and read each output from the just-updated state. |
| [Top-k MoE Router with Load Statistics](https://www.tensortonic.com/problems/cs336-l04-topk-moe-router?utm_source=github&utm_medium=community&utm_campaign=solutions) | Route each token to its highest-scoring experts, combine selected outputs, add the shared expert, and report load statistics. |
| [Blockwise Online Softmax](https://www.tensortonic.com/problems/cs336-l05-blockwise-online-softmax?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement stable blockwise online softmax in CUDA for contiguous or strided rows across float32, float16, and bfloat16 inputs. |
| [Global-Memory Coalescing Counter](https://www.tensortonic.com/problems/cs336-l05-global-memory-coalescing?utm_source=github&utm_medium=community&utm_campaign=solutions) | Count the aligned cache lines touched by a warp's fixed-width global-memory accesses and measure useful transferred bytes. |
| [GPU Occupancy Calculator](https://www.tensortonic.com/problems/cs336-l05-gpu-occupancy-calculator?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate resident blocks, resident warps, and occupancy from one block's resource use and one SM's limits. |
| [Shared-Memory Bank Conflict Analyzer](https://www.tensortonic.com/problems/cs336-l05-shared-memory-bank-conflicts?utm_source=github&utm_medium=community&utm_campaign=solutions) | Analyze GPU shared-memory addresses by warp, reporting bank indices and the conflict degree for each access step. |
| [Plan KV-Cache Capacity](https://www.tensortonic.com/problems/cs336-l10-kv-cache-capacity-planner?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate model storage, per-request KV storage, maximum fitting batch size, and bandwidth-limited decode throughput. |
| [Decode Attention with a KV Cache](https://www.tensortonic.com/problems/cs336-l10-kv-cache-decode-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Append one key and value position to a KV cache and compute grouped-query attention for the next token. |
| [Build an Assistant-Only SFT Loss Mask](https://www.tensortonic.com/problems/cs336-l15-assistant-only-sft-mask?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a shifted supervised-fine-tuning loss mask that trains only on assistant tokens and ignores padding and controls. |
| [GELU](https://www.tensortonic.com/problems/cuda-gelu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement exact GELU activation in CUDA with one thread per element and the device error-function intrinsic. |
| [Leaky ReLU](https://www.tensortonic.com/problems/cuda-leaky-relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Leaky ReLU activation in CUDA with one thread per element, bounds checks, and a configurable negative slope. |
| [Matrix Transpose](https://www.tensortonic.com/problems/cuda-matrix-transpose?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement matrix transpose in CUDA with a two-dimensional launch grid, row-major buffers, and bounds-checked writes. |
| [Implement Dropout (Training Mode)](https://www.tensortonic.com/problems/dropout-training?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement training-mode dropout in NumPy with random masking and inverted scaling of retained activations. |
| [Gaussian Blur Kernel](https://www.tensortonic.com/problems/gaussian-blur-kernel?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate a normalized 2D Gaussian blur kernel from an odd kernel size and positive standard deviation. |
| [Matrix-Vector Multiplication](https://www.tensortonic.com/problems/gemv?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement row-major CUDA matrix-vector multiplication with one thread computing each output row. |
| [Implement Gradient Descent for a 1D Quadratic](https://www.tensortonic.com/problems/gradient-descent-quadratic?utm_source=github&utm_medium=community&utm_campaign=solutions) | Optimize a one-dimensional quadratic with iterative gradient descent and return the parameter trajectory. |
| [Hadamard Product](https://www.tensortonic.com/problems/hadamard-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement elementwise matrix multiplication in CUDA using a two-dimensional grid and row-major bounds-checked indexing. |
| [Apply 4×4 Homogeneous Transform](https://www.tensortonic.com/problems/homogeneous-transform?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply a 4x4 homogeneous transformation matrix to 3D points using rotation, translation, and homogeneous coordinates. |
| [Layer Normalization](https://www.tensortonic.com/problems/layer-norm?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement fused row-wise LayerNorm in CUDA with shared-memory mean and variance reduction, affine scale, and bias. |
| [Logistic Regression Training Loop](https://www.tensortonic.com/problems/logistic-regression-training?utm_source=github&utm_medium=community&utm_campaign=solutions) | Train binary logistic regression in NumPy using sigmoid probabilities, gradient descent, and learned weight and bias parameters. |
| [Matrix Multiplication](https://www.tensortonic.com/problems/matrix-multiplication?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement row-major matrix multiplication in CUDA with one thread per output element and inner-product accumulation. |
| [Matrix Transpose](https://www.tensortonic.com/problems/matrix-transpose?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement matrix transpose in NumPy without built-in transpose helpers, preserving rectangular shapes and the original input. |
| [Outer Product](https://www.tensortonic.com/problems/outer-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a vector outer product in CUDA with a two-dimensional grid, row-major output, and bounds-checked indexing. |
| [Pad Sequences](https://www.tensortonic.com/problems/pad-sequences?utm_source=github&utm_medium=community&utm_campaign=solutions) | Pad or truncate variable-length token ID sequences in NumPy with configurable maximum length and padding values. |
| [Parallel Prefix Sum](https://www.tensortonic.com/problems/parallel-prefix-sum?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute an inclusive prefix sum in CUDA and handle running totals across thread block boundaries. |
| [Implement Positional Encoding (sin/cos)](https://www.tensortonic.com/problems/positional-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate sinusoidal Transformer positional encodings across sequence positions and embedding dimensions, with the formula and tests in the browser. |
| [ReLU](https://www.tensortonic.com/problems/relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement ReLU activation in CUDA with one thread per element, bounds checks, and branch-efficient rectification. |
| [RMSProp Optimizer (Single Update Step)](https://www.tensortonic.com/problems/rmsprop-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one RMSProp update in NumPy using an exponential squared-gradient average and adaptive scaling. |
| [Scaled Dot-Product Attention](https://www.tensortonic.com/problems/scaled-dot-product-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement single-head scaled dot-product attention in CUDA with stable row-wise softmax and value aggregation. |
| [Sigmoid](https://www.tensortonic.com/problems/sigmoid?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement sigmoid activation in CUDA with one thread per element, device exponential math, and bounds-checked memory access. |
| [Implement Sigmoid in NumPy](https://www.tensortonic.com/problems/sigmoid-numpy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized sigmoid activation in NumPy for scalars, lists, vectors, and matrices, including large positive and negative inputs. |
| [Softmax](https://www.tensortonic.com/problems/softmax?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement numerically stable CUDA softmax over a vector using global maximum and normalization reductions. |
| [Swish](https://www.tensortonic.com/problems/swish?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement fused Swish or SiLU activation in CUDA with one thread per element and device exponential math. |
| [Tanh](https://www.tensortonic.com/problems/tanh?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement hyperbolic tangent activation in CUDA with one thread per element, device intrinsic math, and bounds checks. |
| [Vector Addition](https://www.tensortonic.com/problems/vector-addition?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement bounds-checked pointwise vector addition in CUDA with one thread per output element. |
| [Vector Subtraction](https://www.tensortonic.com/problems/vector-subtract?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement bounds-checked pointwise vector subtraction in CUDA with one thread per output element. |
| [Turn Two Scores into a Preference Probability](https://www.tensortonic.com/projects/dpo-alignment/dpo-bradley-terry?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Write the IPO Loss](https://www.tensortonic.com/projects/dpo-alignment/dpo-ipo-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Write the DPO Loss and Its Implicit Rewards](https://www.tensortonic.com/projects/dpo-alignment/dpo-loss-and-rewards?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Log Reward Accuracy and Margin](https://www.tensortonic.com/projects/dpo-alignment/dpo-reward-metrics?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Score a Reply with Its Log-Probability](https://www.tensortonic.com/projects/dpo-alignment/dpo-sequence-logprob?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Measure Drift with Per-Token KL Divergence](https://www.tensortonic.com/projects/dpo-alignment/dpo-token-kl?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Merge Two Partial Attention Results](https://www.tensortonic.com/projects/flash-attention/flash-merge-partials?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Online Softmax over Chunks](https://www.tensortonic.com/projects/flash-attention/flash-online-softmax?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Safe Softmax with Masked Rows](https://www.tensortonic.com/projects/flash-attention/flash-safe-softmax?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Tiled Attention Forward Pass](https://www.tensortonic.com/projects/flash-attention/flash-tiled-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Grouped-Query Attention](https://www.tensortonic.com/projects/hybrid-attention/hybrid-grouped-query-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Sliding Window Causal Mask](https://www.tensortonic.com/projects/hybrid-attention/hybrid-sliding-window-mask?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Attend with a KV Cache](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-kv-cache-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Measure TTFT, TPOT and Throughput](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-latency-metrics?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Plan One Continuous Batching Step](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-plan-batch-step?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [The Clipped Surrogate Objective](https://www.tensortonic.com/projects/ppo-agent/ppo-clipped-surrogate?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Discounted Returns Across Episode Boundaries](https://www.tensortonic.com/projects/ppo-agent/ppo-discounted-returns?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [The Complete PPO Minibatch Loss](https://www.tensortonic.com/projects/ppo-agent/ppo-full-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Generalized Advantage Estimation](https://www.tensortonic.com/projects/ppo-agent/ppo-gae-advantages?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Approximate KL and Clip Fraction](https://www.tensortonic.com/projects/ppo-agent/ppo-kl-clip-fraction?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Compute the Learning Target](https://www.tensortonic.com/projects/rl-environment/rl-env-learning-target?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Move an Agent on a Grid](https://www.tensortonic.com/projects/rl-environment/rl-env-move-agent?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Score a Path with a Safe Progress Bonus](https://www.tensortonic.com/projects/rl-environment/rl-env-progress-bonus?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Decide the Reward and Whether the Episode Ended](https://www.tensortonic.com/projects/rl-environment/rl-env-step-outcome?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Summarize Runs Across Seeds](https://www.tensortonic.com/projects/rl-environment/rl-env-summarize-runs?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Causal Self-Attention with a Mask](https://www.tensortonic.com/projects/tiny-gpt/gpt-causal-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Scaled Dot-Product Attention](https://www.tensortonic.com/research/transformer/transformers-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement scaled dot-product attention in PyTorch using query-key scores, softmax weights, and value aggregation. |
| [Multi-Head Attention](https://www.tensortonic.com/research/transformer/transformers-multi-head-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build multi-head attention in PyTorch with learned projections, per-head scaled attention, concatenation, and output projection. |
| [Patch Embedding](https://www.tensortonic.com/research/vit/vit-patch-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Vision Transformer patch embeddings by splitting images into fixed patches and linearly projecting each patch. |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/suoliweng?utm_source=github&utm_medium=community&utm_campaign=solutions)
<!-- tensortonic:end -->
