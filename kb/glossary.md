# Glossary

What the abbreviations and terms of art in the notes mean, in plain language. `kb.py browse`
shows each meaning when you hover over or tap the term on the KB page. Format and matching rules:
docs/knowledge-base.md, "Glossary". Keep entries sorted (case-insensitively), abbreviations
first, then terms of art.

## Terms

<!-- Abbreviations. -->

- DSP: Digital Signal Processor: a processor for signal arithmetic, found in phone chips alongside the CPU and GPU
- ILSVRC: ImageNet Large Scale Visual Recognition Challenge: the yearly competition and its 1000-class
  subset of ImageNet
- M-A2A: Morphology-Ant2Ant: a cross-morphology task where the agent is a 4-legged Ant and the
  expert a 6-legged Ant
- A2C: Advantage actor critic: a policy-gradient method where a learned value estimate reduces the
  variance of the update
- A2OC: Asynchronous Advantage Option-Critic with deliberation cost: an option-critic agent that
  learns reusable sub-behaviours (options) and penalises switching
- AAMAS: International Conference on Autonomous Agents and Multiagent Systems: a conference venue
- ABX: ABX error rate: measures how often a representation fails to tell apart phonetically similar
  sounds, e.g. bit vs bet
- AC [notes: assran2025vjepa]: Action-Conditioned: V-JEPA 2-AC is a predictor trained to forecast
  video features given robot actions
- ACER: Actor-Critic with Experience Replay: an off-policy actor-critic method that reuses past
  experience to learn from fewer samples
- ACL: Attentive Contrastive Learning: a representation pretraining objective
- ACNN: Agent-Centric Neural Network: a CNN encoder whose agents attend to each other's features,
  from the agent-centric paper
- ACT: Action Chunking Transformer: an imitation-learning policy that predicts short chunks of
  future actions
- AD: Algorithm Distillation: trains a transformer on learning histories of an RL algorithm so it
  improves in context
- AdaIN: Adaptive Instance Normalization: gives each feature channel a new mean and standard
  deviation taken from a style input
- ADE20K | ADE: a semantic segmentation dataset of images with pixel-level labels
- AG: AudioGoal: a navigation task where the agent must reach a sound-emitting goal location
- AI: Artificial Intelligence
- AIR: Attend-Infer-Repeat: a model that finds objects in an image one per recurrent step
- ALE: Arcade Learning Environment: a benchmark suite of Atari 2600 games for reinforcement learning
- ALERT: a benchmark for testing the safety of large language models
- AM: Audio-MNIST: a spoken-digit dataset in the ARCH audio benchmark
- AMAGO: an in-context reinforcement-learning method for agents that adapt to new tasks (a name, not
  an acronym)
- AMD: Appearance-Motion Decomposition: an unsupervised video object segmentation method
- AMI: Adjusted Mutual Information: a score of how well clusters match true groupings, corrected for
  chance
- AMORPHEUS: a transformer policy that processes each limb of a robot body as a node and handles
  varied morphologies
- ANE: AllNeighbor Estimation: a measure of how spread out learned prototypes are
- AO: AMORPHEUS Observations: the observation set used by the AMORPHEUS model, here an ablation of
  MetaMorph
- AOE: Attention On Environment: a module letting agents attend to the surrounding scene
- AP: Average Precision: a detection and segmentation score summarising precision over recall levels
- APG: AudioPointGoal: a navigation task where the agent hears a sound and is also given its goal
  location
- API: Application Programming Interface
- APT: Active Pre-Training: unsupervised pre-training that trains exploration agents with an
  intrinsic reward
- AR: Autoregressive: generating output one piece at a time, each conditioned on those before it
- AR [notes: cheng2022masked, kirillov2023segment]: Average Recall: a detection score for how many
  true objects are found, averaged over overlap thresholds
- ARC: AI2 Reasoning Challenge: a grade-school science question benchmark for language models
- ARI: Adjusted Rand Index: a score of how well predicted segments match true ones, corrected for
  chance
- ARM: the processor architecture of Arm Ltd, used by almost all phone and embedded CPUs; in the
  notes' timings, "ARM" means running on such a mobile CPU
- AS: Audioset: 10-second YouTube videos annotated in 527 classes (about 2M unbalanced training
  clips, about 20K balanced split)
- ASR: Automatic Speech Recognition: converting spoken audio to text
- AST: Audio Spectrogram Transformer: a transformer that classifies audio from spectrogram patches
- AST [notes: shinn2023reflexion]: Abstract Syntax Tree: a tree representation of program code
- ATC: Augmented Temporal Contrast: a contrastive task over near-future observations used to
  pre-train visual encoders
- AV: Audio-visual: using sound together with video
- AVA: bounding-box annotations of 80 atomic visual actions in 430 fifteen-minute movie clips
- AVAE: Associative VAE: a variational autoencoder per modality with a term pulling their latent
  codes together
- AVW: Audio-Visual World: the dataset of audio-visual navigation clips (AVW-4k, 30 hours) used to
  train the world model
- AVWM: Audio-Visual World Model: a model that predicts future video and audio given actions
- AWR: Advantage-Weighted Regression: an off-policy method that imitates past actions, weighting
  each by its advantage (how much better than expected it turned out)
- BAIR: BAIR robot pushing dataset: a video dataset of a robot arm pushing objects
- BBF: Bigger, Better, Faster: an Atari agent for human-level efficiency that uses periodic network
  resets and hyperparameter scheduling
- BC: Behavioural Cloning: learning a policy by supervised imitation of demonstrated actions
- BCE: Binary cross entropy loss: a loss for multi-label or yes/no prediction
- BCO: Behavioural Cloning from Observation: imitation from state-only demonstrations, inferring
  actions with an inverse model
- BCQ: Batch-Constrained Q-learning: an offline RL method that keeps actions close to those in the
  data
- BCT: Behavioural Cloning Transformer: a causal transformer trained by imitation
- BEAR: Bootstrapping Error Reduction: an offline RL method that stabilizes off-policy Q-learning by
  constraining the policy to the data support
- BEATs: Bidirectional Encoder representation from Audio Transformers: a self-supervised audio
  pre-training model with an acoustic tokenizer
- BERT: Bidirectional Encoder Representations from Transformers: a pre-trained transformer text encoder
- BLEU: Bilingual Evaluation Understudy: a machine-translation score from word-sequence overlap with
  reference translations
- BN: Batch Normalization: rescales activations within a mini-batch to stabilise training
- BN [notes: chang2022object]: a solver variant: Broyden iterations forward, gradient by a Neumann
  series (with IB, BB and IN)
- BPE: Byte-Pair Encoding: a method that builds a token vocabulary by repeatedly merging frequent
  symbol pairs
- BPS: Bits Per Second: the bit rate of a codec
- BPTT: Backpropagation Through Time: training recurrent networks by unrolling them over time steps
- BRAC: Behavior regularized offline reinforcement learning: penalises deviation from the data
  policy
- BT: Basic Transfer: a transfer baseline that swaps the input and output layers of a source network
- BW: Box-World: a puzzle environment where the agent collects keys to open boxes
- BYOL: Bootstrap Your Own Latent: a self-supervised method for learning image representations
  without labels
- CA: Cross-Attention: attention where queries come from one sequence and keys and values from
  another
- CAE: Context Autoencoder: a masked-image pre-training method
- CASL: an agent that adds learned attention over video and audio features to an option-critic
  learner
- CATER: a diagnostic dataset for compositional actions and temporal reasoning
- CAV: Contrastive Audio-Visual Learning: a model matching paired audio and visual samples; CAV-MAE
  adds masked reconstruction
- CB: CommitmentBank: a language-understanding task of judging whether a clause is entailed
- CC: Creative Commons: a family of open content licences
- CCA: Canonical Correlation Analysis: a method that finds linked directions between two sets of
  features
- CCM: Compressed Context Memory: compresses each context segment into a few memory tokens'
  key/values for online language model use
- CCTV: Closed-Circuit Television
- CE: cross-entropy loss
- CEC: Constant Error Carrousel: LSTM's linear self-loop of weight 1, along which error neither
  grows nor shrinks
- CELU: Continuously differentiable exponential linear units: a smooth activation function
- CEM: Cross-Entropy Method: a sampling-based optimiser that repeatedly refits to the best
  candidates
- CER: Character error rate: the share of characters wrong in a speech transcript
- CFG: Classifier-Free Guidance: a diffusion sampling trick that strengthens adherence to the
  condition
- CHNS: Capped Human-Normalised Score: the human-normalised score clipped to the range 0 to 1
- CI: Confidence Interval: a range likely to contain the true value
- CIFAR: CIFAR-10 and CIFAR-100: common small image classification benchmarks
- CIS: Contextual Information Separation: a prior self-supervised unsupervised video object
  segmentation method
- CLAP: Contrastive Language-Audio Pretraining: a task that learns audio representations from paired
  audio and text
- CLEVR: a diagnostic dataset for compositional language and elementary visual reasoning
- CLEVRTEX: ClevrTex: a texture-rich variant of CLEVR for unsupervised multi-object segmentation
- CLIP: Contrastive Language-Image Pre-training: a model that matches images with text captions
- CLS: class token: a special token added to the sequence whose output is used to classify the whole
  image or clip
- CMC: Cumulative Match Characteristic: a ranking curve for person re-identification
- CMDP: Contextual Markov Decision Process: an MDP whose setting varies by a context, with training
  and test contexts
- CNN: Convolutional Neural Network: a network that scans small filters over images to detect
  patterns
- COCO: Common Objects in Context: the image dataset (Microsoft COCO) used for detection and
  segmentation
- COIN: a large dataset of instructional videos
- COMBO: Conservative offline model-based policy optimization: an offline RL method that learns from
  model rollouts
- ConvLSTM: Convolutional LSTM: an LSTM whose state is a stack of feature maps and whose matrix
  products are convolutions
- COPA: Choice of Plausible Alternatives: a commonsense causal reasoning task
- CP: Cart-Pole: a balance task where a pole sits on a moving cart
- CPC: Contrastive Predictive Coding: a self-supervised method that predicts future features against
  negatives
- CPI: Conservative policy iteration: an earlier policy-update scheme whose surrogate objective PPO
  builds on
- CPU: Central Processing Unit
- CQL: Conservative Q-Learning: an offline RL method that penalises over-optimistic value estimates
- CRF: Conditional random fields: models that label items while encouraging neighbouring labels to
  agree
- CRR: Critic Regularized Regression: an offline RL method that imitates only actions the critic
  rates well
- CRW: Contrastive Random Walk: a self-supervised method that tracks points by walking between video
  frames
- CTC: Connectionist Temporal Classification: a loss for speech recognition without frame-by-frame
  alignment
- CUB: Caltech-UCSD Birds: an image dataset of bird species
- CUDA: Compute Unified Device Architecture: NVIDIA's platform for programming GPUs
- CURL: Contrastive Unsupervised Representations for Reinforcement Learning: adds a contrastive
  auxiliary loss on image observations
- CVAE: Conditional Variational Autoencoder: a generative model that decodes from a code plus a
  conditioning input
- CVPR: Conference on Computer Vision and Pattern Recognition: a conference venue
- D3GA: Drivable 3D Gaussian Avatars: full-body avatars made of 3D Gaussians embedded in tetrahedral
  cages
- D4PG: Distributed Distributional Deterministic Policy Gradients: extends DDPG with a
  distributional value function and distributed training
- D4RL: Datasets for Deep Data-Driven Reinforcement Learning, a benchmark of offline RL datasets
- DA: Domain Adaptation: adapting a model trained on one data domain to work on another
- DAAC: Decoupled Advantage Actor-Critic: a PPO variant that trains the policy and value function
  separately
- DAC: Descript Audio Codec: a neural audio compression model
- DAC [notes: franzmeyer2022matters]: Discriminator-Actor-Critic: an adversarial imitation learning
  algorithm that addresses sample inefficiency and reward bias
- DAIL: Domain Adaptive Imitation Learning: imitating an expert whose body or environment differs
  from the learner's
- DAIR: Difference Attend, Infer, Repeat: a variant of AIR, used as a baseline given the true object
  count
- DAN: Deep adaptation networks: a domain adaptation method that learns transferable features
- DANN: Domain-Adversarial Neural Network: learns features that classify well but cannot reveal
  which domain the data came from
- DASB: Discrete Audio and Speech Benchmark, tests discrete audio tokens on downstream tasks
- DCP: Double Cart-Pole: a control task balancing two linked poles on a cart
- DD-PPO: Decentralized Distributed Proximal Policy Optimization: PPO scaled across many GPU workers
- DDC: Deep Domain Confusion: maximizing for domain invariance, a domain adaptation baseline (Tzeng
  et al.)
- DDPG: Deep Deterministic Policy Gradient: an actor-critic method for continuous actions
- DDPM: Denoising Diffusion Probabilistic Model: a generative model that learns to remove noise step
  by step
- DDQN: Double Q-learning based DQN (DDQN, van Hasselt et al.): DQN with reduced over-estimation of
  action values
- DEPS: Describe, Explain, Plan and Select: an LLM planning method for Minecraft agents
- DFS: depth-first search order: tokens follow a depth-first traversal of the kinematic tree
- DGN: Dynamic Graph Network: one policy network shared across limbs that passes messages between
  them
- DIAMOND: DIffusion As a Model Of eNvironment Dreams: an agent trained inside a diffusion-model
  world model
- MFLOP: million floating-point operations: a count of a network's arithmetic, not a measured speed
- NAS: Neural Architecture Search: choosing a network's structure by an automatic search
- ST-DIM: Spatio-Temporal Deep InfoMax: a method using temporal contrastive losses on local
  intermediate-layer features
- DINO: a self-distillation method (Caron et al., 2021) where a student ViT matches a teacher's
  outputs on class tokens
- DINOSAUR: trains Slot Attention to reconstruct patch features of a frozen self-supervised vision
  transformer
- DIS: Disagreement: an exploration method that rewards states where an ensemble of models disagrees
- DLID: Deep Learning for domain adaptation by Interpolating between Domains: a domain adaptation
  baseline
- DM [notes: bouammar2015autonomous]: Double Mass: a control task with two linked masses
- DMC: DeepMind Control Suite: a set of simulated physics-based continuous control tasks
- DMPO: Distributional MPO: an actor-critic method (MPO, Maximum a posteriori Policy Optimisation)
  with a distributional critic
- DNS [notes: cheng2025jointly]: DQN-normalized score: a per-game score expressed relative to the
  DQN agent's score
- DNSMOS: Deep Noise Suppression MOS score: a learned estimate of perceived speech quality, P.808
  and P.835 variants
- DPLR: Diagonal Plus Low-Rank: a structured form of state matrix in state-space sequence models
- DPT: the dense prediction transformer decoder (Ranftl et al., 2021) placed on frozen backbone
  layers for dense tasks
- DQN: Deep Q-Network: a neural network that learns action values for discrete-action tasks such as
  Atari
- DRAM: dynamic random-access memory: the large off-chip main memory, which costs far more energy to
  read than on-chip memory
- DRR: Direct-to-Reverberant Ratio: the energy of direct sound relative to its echoes
- DSPN: Deep Set Prediction Networks: a model that predicts an unordered set of objects
- DT: Decision Transformer: a transformer that predicts actions conditioned on a desired return
- DTG: Distance to goal: how far the agent ends from its target
- DTW: Dynamic Time Warping: aligns two sequences that unfold at different speeds
- DUT: DUT-OMRON: a salient object detection benchmark dataset
- DUTS: a salient-object detection benchmark
- ECS: Embedding Cosine Similarity: a metric comparing two embeddings by the angle between them
- ECT: Easy Consistency Tuning: a way to fine-tune a diffusion model into a few-step consistency
  model
- ED: Expert Distillation: a baseline that imitates an expert's actions without seeing learning
  histories
- EDE: Exploration via Distributional Ensemble: UCB-style exploration over an ensemble of
  distributional Q-networks
- EDETR: EDTER: Edge detection with transformer: a transformer-based edge detection model used as a
  baseline
- EDM: the diffusion formulation of Karras et al. (2022), Elucidating the design space of
  diffusion-based generative models
- EDT: Elastic Decision Transformer: a Decision Transformer variant that adapts how much history it
  uses
- ELBO: Evidence Lower Bound: the training objective of variational autoencoders
- ELLA: Efficient Lifelong Learning Algorithm: a method that learns a series of tasks while sharing
  knowledge between them (PG-ELLA is its policy-gradient version)
- ELU: Exponential linear units: a smooth neural-network activation function
- EMA: Exponential Moving Average: a slowly updated running average of model weights
- ER: Emotion recognition: a speech task of identifying a speaker's emotion
- ES: Evolution Strategy (as in the CMA evolution strategy, CMA-ES): a derivative-free optimiser
  used to find worst-case perturbations
- ESC: Environmental Sound Classification: ESC-50, 2000 five-second clips in 50 classes, used for
  zero-shot audio evaluation
- EVS: Enhanced Voice Services: a standard speech and audio codec used as a baseline
- FAD: Frechet Audio Distance: a score of how close generated audio statistics are to real audio
- FC: Fully Connected: a layer where every input connects to every output
- FC-LSTM: Fully Connected LSTM: the ordinary LSTM on flat vectors, as opposed to ConvLSTM
- FDM: Forward Dynamics Model: predicts the next observation from past observations and an action
- FFN: Feed-Forward Network: the per-token MLP block inside a transformer layer
- FFT: Fast Fourier Transform: converts a signal into its frequency components
- FG: Foreground: the objects as opposed to the background, as in foreground adjusted rand index
  (FG-ARI)
- FICC: a method that pre-trains a world model from observation-only demonstrations
- FF: feed-forward: a layer or network without recurrence, passing its input straight through
- FID: Frechet Inception Distance: a score of how close generated images are to real ones
- FIFO: First In, First Out
- FLOP: Floating point operations: a count of arithmetic operations, used as a measure of compute
  cost
- FMA: Free Music Archive: an open music dataset
- FPN: Feature Pyramid Network: fuses image features from several strides or scales for detection
  and segmentation
- FPS: Frames Per Second
- FS: Fang Shi: one of two character classes in the hand-made game environment
- FSAD: Frechet Stereo Audio Distance: a distance between stereo audio feature statistics
- FSD50K: an open dataset of human-labeled sound events
- FSDP: Fully Sharded Data Parallel: splits model weights across GPUs to train large models
- FSQ: Finite Scalar Quantization: turns each value into one of a few levels to make discrete tokens
- FT: Fine-Tuning: further training a pretrained model on a specific task
- FT [notes: gupta2022metamorph]: Flat Terrain: a locomotion task on level ground
- FTS: Fast Object Segmentation in Unconstrained Video: a prior video object segmentation method
- FVD: Frechet Video Distance: a score of how close generated videos are to real ones
- GAE: Generalized Advantage Estimation: a way to estimate how much better an action was than
  average, trading bias against variance
- GAIL: Generative Adversarial Imitation Learning: learns to copy demonstrations by training a
  policy against a discriminator that tells expert from agent
- GAMA: A method that aligns states and actions across two domains by adversarial transition
  matching plus behavioural cloning
- GAN: Generative Adversarial Network: a generator and a discriminator trained against each other so
  generated data looks real
- GB: Gigabyte: a unit of memory or storage
- GBFS: Greedy Best-First Search: a planning search that always expands the state that looks closest
  to the goal
- GCBC: Goal-conditioned behavioral cloning: supervised imitation of actions given the goal to reach
- GELU: Gaussian Error Linear Unit: a smooth neural-network activation function
- GENESIS: generative scene inference and sampling with object-centric latent representations
- GFK: Geodesic Flow Kernel: a domain-adaptation baseline for unsupervised domain adaptation (Gong
  et al.)
- GFLOP: Giga floating-point operations: a count of a billion arithmetic operations, used to measure
  compute cost
- GLUE: General Language Understanding Evaluation: a benchmark of several text-understanding tasks
- GNN: Graph Neural Network: a network that passes messages between nodes of a graph, such as a
  robot's joints
- GPE: Gross pitch error: a speech-quality metric, percentage of frames with badly wrong pitch
- GPS: Global Positioning System: satellite-based location sensing
- GPT: Generative Pre-trained Transformer: a transformer language model family that predicts the
  next token autoregressively with causal self-attention
- GPU: Graphics Processing Unit: the parallel processor used to train and run neural networks
- GQA [notes: yan2025elastictok]: A visual question-answering benchmark used to evaluate the
  fine-tuned vision-language model
- GRF: Google Research Football: a football simulator used as a multi-agent benchmark
- GRL: Gradient Reversal Layer: a layer that passes data forward unchanged but flips the gradient
  sign, training domain-invariant features
- GRU: Gated Recurrent Unit: a recurrent network layer with gates that keep a hidden memory state
  across steps
- GSLM: Generative Spoken Language Modeling: text-free language modeling over discrete speech units
  from raw audio
- GT: Ground Truth: the correct reference answer or label that a result is compared against
- GTSRB: a real traffic-sign classification dataset used as target domain, with synthetic signs as
  source
- GTZAN: A music-genre classification dataset used to probe audio tokens
- GUI: Graphical User Interface: on-screen windows, menus and buttons
- GVQ: Grouped Vector Quantization: splits a vector into groups, each quantized with its own
  codebook
- GW: Gromov-Wasserstein: a distance that compares two spaces by their internal distances, even when
  the spaces differ
- GWIL: Gromov-Wasserstein Imitation Learning: imitation across different bodies by matching
  Gromov-Wasserstein distance to an expert's trajectory
- GWM: Guess What Moves: an unsupervised segmentation method trained to predict regions whose motion
  fits simple models
- HC: Helicopter: the linearised tandem-rotor control domain used in the multi-task policy-gradient
  experiments
- HCP: Hardware Conditioned Policies: one policy conditioned on a description of the robot's
  hardware so it transfers across robots
- HD: High-density setting (50-64 objects) in the SCALOR object-tracking tests
- HDT: Hierarchical Decision Transformer: a transformer policy with a high-level subgoal model and a
  low-level action model
- HER: Hindsight Experience Replay: relabels failed attempts with the goal actually reached so
  sparse-reward tasks give learning signal
- HEVC: High Efficiency Video Coding: the H.265 video compression standard
- HIPS: An imitation agent that segments expert trajectories into variable-length subgoal segments
  and plans over them with search
- HMDB: a large video database for human motion recognition (HMDB-51 is an action-recognition
  benchmark)
- HNS: Human-Normalised Score: (agent - random) / (human - random), so 1.0 means human level
- HP: Hit Points: a game character's health value
- HPE: Hand-designed Position Embedding: an ablation giving each limb a hand-made unique id instead
  of learned positions
- HQ: High Quality: part of the dataset name MUSDB18-HQ, a music-separation dataset
- HTC: Hybrid task cascade: an instance-segmentation method, as in Swin-HTC++
- HTS-AT: Hierarchical Token-Semantic Audio Transformer: a transformer for sound classification and
  detection
- HUD: Heads-Up Display: the on-screen overlay of score, health and similar status
- IB [notes: sun2020mobilebert]: -
- IB-BERT | IB-BERT-large [notes: sun2020mobilebert]: Inverted-Bottleneck BERT: the specially built
  teacher of MobileBERT
- IB-Score: ImageBind score: audio-visual alignment score computed with ImageBind
- ICAE: In-context autoencoder: compresses a long context into a few soft tokens for a language
  model
- ICL: In-Context Learning: the model adapts from examples given in its prompt, without weight
  updates
- ICLR: International Conference on Learning Representations: a machine-learning conference
- ICM: Intrinsic Curiosity Module: gives an agent a bonus reward for states its forward model
  predicts badly
- ID: In-Distribution: data drawn from the same distribution as training data
- IDM: Inverse Dynamics Model: predicts which action happened between two observations, used to
  label unlabelled video
- IEEE: Institute of Electrical and Electronics Engineers: a professional body and publisher
- IF: Invariant Features: a cross-domain imitation baseline that learns shared features from paired
  time-aligned demonstrations
- ILD: Interaural Level Difference: the loudness difference between left and right ears, a measure
  of binaural audio accuracy
- ILPO: A method that learns discrete latent policies from observation without action labels
- IMP: Single-task filtered behavioural cloning baseline (BC-IMP) on the real-robot stacking
  benchmark
- IMPALA: Importance Weighted Actor-Learner Architecture: a distributed actor-critic agent in which
  many actors collect experience for a central learner
- IN [notes: huang2017arbitrary, huang2018multimodal]: Instance Normalization: normalises each
  feature channel of each image to zero mean and unit variance
- IN [notes: geirhos2019imagenettrained]: ImageNet: the original, unstylised training images
- IN1K: ImageNet-1K: the ImageNet dataset used for pretraining and linear evaluation
- IN22K: ImageNet-22K: the larger ImageNet release used for scaled-up pretraining
- IO: Input/Output: reading and writing data to devices or programs
- IQL: Implicit Q-Learning: an offline RL method that learns values without querying out-of-dataset
  actions
- IQM: Interquartile Mean: the average of the middle 50 percent of scores, robust to outliers
- IQN: Implicit quantile networks: a distributional RL agent that learns the return distribution
- IR: Impulse Response: how a room transforms a sound, used to render realistic audio
- IRL: Inverse Reinforcement Learning: infer the reward function from expert behaviour
- IS: Inception Score: an image-generation quality measure from a classifier's confidence and
  diversity
- JAT: Jack of All Trades: a multi-purpose transformer agent trained across many tasks
- JAX: composable transformations of Python+NumPy programs, a library for accelerator-compiled ML
  code
- JEPA: Joint-Embedding Predictive Architecture: predicts the representation of hidden parts of the
  input instead of raw pixels
- JFT: JFT: an internal Google dataset of labelled images (100 million images, 15,000 labels when
  Hinton et al. used it)
- JOWA: Jointly-Optimized World-Action Model: an offline model-based RL agent pretrained on many
  Atari games
- JPEG: Joint Photographic Experts Group: a common lossy image compression format
- KB: Kilobyte: a unit of memory or storage
- KCCA: Kernel Canonical Correlation Analysis: finds matching directions between two feature sets
  using kernels
- KD: Knowledge Distillation: training a student model to match a teacher model's outputs
- KITTI: a driving dataset of street scenes, used for vision benchmarks
- KL: Kullback-Leibler divergence: a measure of how different one probability distribution is from
  another
- KLD: KL Divergence: a score assessing semantic consistency of generated audio against references
- KNE: K-Neighbor Estimation: a measure of how spread out learned prototypes are
- KV: Key-Value: the stored attention keys and values cached for earlier tokens
- LAM: Latent Action Model: infers a hidden action from two consecutive frames, with no action
  labels
- LAPA: Latent Action Pretraining from Videos: pretrains robot policies on videos using inferred
  latent actions
- LAPO: Latent Action Policies: learns latent actions and policies from video without action labels
- LBS: Linear Blend Skinning: moves a 3D body surface by blending the motion of nearby bones
- LD: Low-density setting (8-11 objects) in the SCALOR object-tracking tests
- LFQ: Lookup-Free Quantization: a way to compress latents into binary codes without a learned
  codebook lookup
- LIBERO: a lifelong learning benchmark of language-labelled robot manipulation task suites
- LIFS: A self-supervised embedding reward that combines contrastive and autoencoding losses,
  time-aligned to a reference
- LL: Libri-Light: a large unlabelled English speech set of 60k hours used to pre-train HuBERT
- LLM: Large Language Model: a very large neural network trained on text to generate and understand
  language
- LM: Language Model: a model that predicts the next word or token of text
- Play-LMP: Play-supervised Latent Motor Plans: learns reusable latent plans from unlabelled human
  play data
- LN: Layer normalisation: rescales activations within each layer for stable training
- LOST: Localizing Objects with Self-Supervised Transformers and no labels: an unsupervised
  object-discovery method
- LP: Linear Probing: training only a linear head on frozen pretrained features
- LR: Learning rate: the step size of weight updates during training
- LSD: Log-Spectral Distance: an audio-quality metric comparing the frequency content of two sounds
- LSDT: Long-Short Decision Transformer: a transformer baseline that handles long context and drops
  to about 50 percent success beyond its context
- LSTM: Long Short-Term Memory: a recurrent neural network with gated memory cells for sequences
- LVD: LVD-142M: a 142-million-image training set curated by retrieval from uncurated web images
- LVIS: Large vocabulary instance segmentation: a dataset with masks for over a thousand object
  categories
- MAC: Multiply-accumulate operations: a count of compute cost of a network
- MAE: Masked Autoencoder: learns images or audio by reconstructing heavily masked-out patches
- MAGVIT: Masked Generative Video Transformer: a video tokenizer and generator family
- MAML: Model-agnostic meta-learning: learns an initialisation that adapts to new tasks in a few
  gradient steps
- MARL: Multi-Agent Reinforcement Learning: several agents learning together in one environment
- MB: Megabyte: a unit of memory or storage
- MCTS: Monte Carlo Tree Search: plans by simulating many random futures and growing a search tree
- MD: Medium-density setting (18-24 objects) in the SCALOR object-tracking tests
- MDP: Markov Decision Process: the standard model of an agent choosing actions in states to
  maximise reward
- MDQN: M-DQN: a DQN variant that adds entropy-regularised rewards to improve training stability
  (Munchausen RL)
- MDT: Masked diffusion transformer: an image synthesis diffusion model used as a baseline
- MERLIN: an external-memory architecture built on a Differentiable Neural Computer (Wayne et al.,
  Unsupervised predictive memory in a goal-directed agent)
- MG: Motion Grouping: the baseline that feeds optical flow to a segmentation network
- MGDT: Multi-Game Decision Transformer: a transformer trained on offline data from many Atari games
- MHWA: Multi-timescale Hierarchical World-Action Model: a manager-worker model that plans and acts
  at different time scales
- MIND: A benchmark with Unreal Engine 5 frame-aligned labels, used to test first- versus
  third-person transfer
- MLM: Masked Language Modeling: train a model to fill in hidden tokens of the input
- MLP: Multi-Layer Perceptron: a plain feed-forward neural network of stacked dense layers
- MMD: Maximum Mean Discrepancy: a distance between two sets of samples, used to compare generated
  and real audio features
- MMER: Mean Maximum Episodic Return: the best average return reached during training, not the final
  return
- MMLU: Massive Multitask Language Understanding: a benchmark of tasks across many subjects,
  evaluated few-shot
- MN: Number of runs times number of tasks (M x N): the total run count in the score distribution
- MNLI: Multi-Genre Natural Language Inference: a benchmark where a model says whether one sentence
  implies, contradicts or is neutral to another
- MOC: Method adding motion supervision (masks from background subtraction) and a contrastive
  object-continuity loss to object detectors
- MOSE: a dataset for video object segmentation in complex scenes
- MOTA: Multi-Object Tracking Accuracy: a score combining missed, spurious and swapped tracked
  objects
- MP3D: Matterport3D: a dataset of real indoor scans used as a simulated environment
- MPC: Model Predictive Control: plan actions by simulating futures with a model, act, then replan
- MPD: Multi-Period Discriminator: an audio-codec discriminator looking at samples at several
  periodic intervals
- MPO: Maximum a Posteriori Policy Optimization: an RL algorithm that performs approximate policy
  iteration (V-MPO is its on-policy variant)
- MPPI: Model Predictive Path Integral: a sampling-based planner that weights random action
  sequences by their cost
- MPS: Metal Performance Shaders: Apple's library of GPU routines; also the name of PyTorch's Apple
  GPU backend built on it
- MRPC: Microsoft Research Paraphrase Corpus: say whether two sentences mean the same
- MRV: Memory Retention Valve: a cross-attention gate that decides what a recurrent memory keeps
- MS: Multi-Scale: as in the MS-STFT discriminator, which checks audio at several resolutions
- MSD: Multi-Scale Discriminator: an audio-codec discriminator working on the waveform at several
  scales
- MSE: Mean Squared Error: the average of squared differences between predictions and targets
- MSN: Masked Siamese Networks: self-supervised image learning that matches masked and unmasked
  views of an image
- MT: Meta-World MT-50: the multi-task benchmark of 50 robot manipulation tasks
- MTBC: Baseline: JOWA without the world-model part, i.e. multi-task behavioural cloning
- MU: State latent: the part of the model carrying a multimodal state for uncertain futures, removed
  in the ablation
- MUSDB: a dataset of about 10 hours of full-length music tracks used for separation and codec tests
- MUSHRA: a subjective listening test where people listen to, compare and rate compressed audio
  against the uncompressed reference
- NC [notes: guo2025discrete]: Not Converged: tokens with large vocabularies sometimes fail to
  converge in the probing task
- NC [notes: mediratta2024generalization]: Non-Commercial: part of the CC-by-NC licence
- NEM: Neural expectation maximization: an early object-centric model that groups pixels with
  learned EM
- NFE: Number of Function Evaluations: how many times the network is run to produce one sample
- NGU: Never Give Up: an exploration agent that Agent57 builds on
- NLC: Non-Local Consensus: an unsupervised video-segmentation method used as a baseline
- NLL: Negative Log-Likelihood: a loss that is low when the model gives the true data high
  probability
- NLP: Natural Language Processing: computer handling of human language
- NM: Number of runs times tasks (N x M): the total run count behind the interquartile mean
- NM [notes: gupta2022metamorph]: No Morphology: an ablation removing the morphology inputs
- NMT: An ablation with no morphology inputs and only a binary robot-id context
- NN: Neural Network: a learned model made of layers of simple units
- NPC: a baseline avatar method whose nearest-neighbour searches are timed in a comparison
- NPE: No Position Embedding: an ablation without learned limb position embeddings
- NPU: Neural Processing Unit: a chip, often in a phone, built to run neural networks
- NTM: Neural Turing Machine: a network with an explicit external memory that is hard to train
- NVIDIA: A graphics-chip company, maker of the GPUs used for training
- NWM: Navigation World Models: a vision-only navigation world model that this paper extends with
  audio
- OC: Object Continuity: the same object detected in consecutive frames should have similar
  encodings
- OCR: Optical Character Recognition: reading text from images
- OCT: Baseline agent identical to ORBiT but without ORBiT additions such as auxiliary losses
- ODA: A dataset in OCAtari of Atari frames with object lists and the HUD separated
- ODS: Optimal Dataset Scale: an edge-detection score using one fixed threshold for the whole
  dataset
- OIS: Optimal Image Scale: an edge-detection score using the best threshold for each image
- OOD: Out-of-Distribution: data that differs from the training distribution
- OPT: Open pre-trained transformer language models
- ORCA: Object-Relative Coordinates fixed to Anchor: object positions and velocities encoded in a
  frame relative to an anchor object
- OT: Optimal Transport: the Sinkhorn algorithm comes from it; a way of measuring the cost of
  reshaping one distribution into another
- PA: GAMA variant that fits the policy on new expert demos by behavioural cloning
- PAD: Proxy A-distance: a domain-gap measure from the test error of a domain classifier
- PASCAL: PASCAL Visual Object Classes (VOC): an image dataset for object detection and segmentation
- PBT: Population based training: trains many agents together and copies hyperparameters from the
  better ones
- PCA: Principal Component Analysis: reduces data to its few most informative directions
- PCG: Procedurally generated environments, as opposed to controllable ones
- PDF: Portable Document Format
- PE: Positional Encoding: sine and cosine signals that tell a transformer each token's position
- PE [notes: assran2025vjepa]: Perception Encoder: a vision encoder compared against V-JEPA 2
- PESQ: Perceptual Evaluation of Speech Quality: an automatic score predicting how good speech
  sounds
- PG: Policy Gradient: update a policy by following the gradient of expected return
- PHS: Policy-guided Heuristic Search: a search method (PHS*) HIPS uses for planning
- PI: Position Interpolation: stretches position encodings so a model can run on longer inputs than
  it was trained on
- PLR: Prioritised Level Replay: replays training levels where the agent still has most to learn
- PNMI: Phone-Normalised Mutual Information: how well discovered speech units line up with true
  phones
- POMDP: Partially Observable Markov Decision Process: a decision problem where the agent sees only
  partial observations of the true state
- PPG: Phasic Policy Gradient: a reinforcement-learning method that alternates policy and
  value-function training phases
- PPL: Perplexity: a language-model score of how well the model predicts held-out text; lower is
  better
- PPO: Proximal Policy Optimization: a widely used reinforcement-learning algorithm that limits how
  far each policy update can move
- PQ: Panoptic Quality: a segmentation score combining how well object regions are found and
  outlined
- PSNR: Peak signal-to-noise ratio: an image or video quality score from pixel error against a
  reference; higher is better
- PUCT: Probabilistic Upper Confidence Tree: the tree-search rule in AlphaZero-style planning that
  mixes a policy prior with value estimates
- PVR: Pre-trained Visual Representation: a frozen image encoder pretrained on ImageNet-style data
  and used for robot control
- PVS: Promptable Visual Segmentation: clicks, boxes or masks on any video frame define a target
  that is then segmented through the video
- PWC-Net: CNNs for optical flow using pyramid, warping, and cost volume
- PWIL: Primal Wasserstein Imitation Learning: an imitation method that rewards matching the
  expert's state-action distribution via optimal transport
- QA: Question Answering: the task of answering questions about text, audio or video
- QL: Q-learning: a value-based reinforcement-learning method (Scaled-QL scales offline Q-learning)
- QNLI: Question Natural Language Inference: say whether a sentence answers a question
- QQP: Quora Question Pairs: say whether two questions mean the same
- QR: Quantile regression: distributional RL (QR-DQN) that learns return quantiles
- R2I: Recall to Imagine: DreamerV3 with its recurrent GRU replaced by a stack of state-space models
  for long-term memory
- R2R: Reacher2Reacher: a cross-domain imitation task pair where agent and expert are Reacher
  variants (V- prefix viewpoint change, D- dynamics change)
- R2W: Reacher2Writer: cross-domain task pair as in Viewpoint-Reacher2Writer (V-R2W) with a changed
  viewpoint
- R3M: Reusable Representations for Robotic Manipulation: a visual representation pre-trained on
  human video for robot manipulation
- RAFT: Recurrent All-Pairs Field Transforms: a neural network that estimates optical flow, the
  per-pixel motion between frames
- RAM: Random Access Memory: a computer's working memory (for Atari, the console's memory contents,
  used as an RL state)
- RATE: Recurrent Action Transformer with Memory: a transformer agent adding memory tokens and
  cached states for long-term memory
- RCDM: a framework training a generative diffusion decoder to reconstruct an image from its
  representation, to visualise what the representation keeps
- REINFORCE: a policy-gradient algorithm used to train an RL policy
- REM: Random Ensemble Mixture: an offline-RL method that trains on a random convex mixture of
  Q-value heads
- REPLUG: retrieval-augmented black-box language models, adding retrieved passages to a frozen LM
- REPTILE: Reptile: a meta-learning algorithm that learns an initialisation that adapts quickly to
  new tasks
- RFN: Random Feature Network: a fixed random network used to generate features or noise for
  exploration
- RFT: Rejection Fine-Tuning: refining offline trajectory data by filtering reasoning-action pairs
  with rejection sampling
- RGB: Red, Green, Blue: ordinary colour images
- RIR: Room Impulse Response: how a room transforms a sound from source to listener
- RITM: Reviving iterative training with mask guidance: an interactive click-based segmentation
  model
- RL: Reinforcement Learning: learning to act by trial and error from rewards
- RLV: Reinforcement Learning from Videos: a baseline that learns rewards from videos
- RMS: Root Mean Square: the square root of the average of squared values
- RMSE: error metric reported for depth estimation, lower is better
- RMT: Recurrent Memory Transformer: a transformer that extends context with memory tokens passed
  between text segments
- RND: Random Network Distillation: an exploration bonus from how badly a network predicts a fixed
  random network's output
- RNN: Recurrent Neural Network: a network that carries a hidden state forward through a sequence
- ROM: Read-Only Memory: the stored game program of an Atari cartridge or console
- ROUGE: Recall-Oriented Understudy for Gisting Evaluation: text-overlap scores between generated
  text and a reference (ROUGE-L uses the longest common subsequence)
- RSSM: Recurrent State-Space Model: the latent world model in Dreamer, combining a recurrent state
  with stochastic latents
- RTE: Recognizing Textual Entailment: say whether one sentence follows from another
- RTF: Real-Time Factor: processing time divided by audio duration; below 1 means faster than real
  time
- RTRL: Real-Time Recurrent Learning: computes a recurrent network's gradients forward in time,
  without unrolling backwards
- RTX: NVIDIA RTX: a line of consumer graphics cards (GPU) used for training
- RVQ: Residual Vector Quantizer: compresses audio by quantizing with a stack of codebooks, each
  coding the previous leftover
- SA [notes: ganin2016domain]: Subspace Alignment: a classic domain-adaptation baseline that aligns
  source and target feature subspaces
- SA [notes: jia2023improving]: Slot Attention: the object-centric module that iteratively assigns
  image features to a fixed number of slots
- SA [notes: kirillov2023segment, ravi2024sam]: Segment Anything, as in the SA-1B and SA-V datasets
  used to train SAM and SAM 2
- SA [notes: lin2020improving]: Situation Awareness: the model's awareness of other agents' states,
  ablated in the SCALOR/SILOT study
- SAC: Soft Actor-Critic: an off-policy reinforcement-learning algorithm that also maximises policy
  entropy
- SAGE: a prior unsupervised video object segmentation method, cited as Saliency-aware video object
  segmentation (Wang et al.)
- SAM: Segment Anything Model: a promptable image segmentation model that outlines any object from a
  click or box
- SARSA: SARSA(0): an on-policy value-learning agent used as a baseline for option-critic
- SC2LE: StarCraft II Learning Environment: a reinforcement-learning environment with mini-games for
  StarCraft II
- SCALOR: an unsupervised video model that tracks many objects
- SDR: Signal-to-Distortion Ratio: an audio quality score comparing a reconstruction to the original
- SE [notes: tan2019mnasnet, howard2019mobilenetv3, ma2018shufflenet, tan2021efficientnetv2,
  hu2018squeeze, zhang2018shufflenet, vasu2023mobileone, wang2020eca]:
  Squeeze-and-Excitation: a small module that pools each channel and uses the result to reweight
  the channels
- SE [notes: lee2019gpus]: -
- SECS: Speaker Embedding Cosine Similarity: how similar two voices are, from speaker-recognition
  embeddings
- SFL: Sampling For Learnability: a baseline for choosing which training levels to sample
- SGD: Stochastic Gradient Descent: the basic optimiser that updates weights using gradients on
  small data batches
- SGI: SGI (SPR, Goal-conditioned RL and Inverse modeling): a pretraining recipe combining three
  self-supervised objectives for Atari
- SGS: Success Guided Sampling: a baseline for choosing which training levels to sample
- SH: Spherical Harmonics: smooth basis functions on a sphere, used to model view-dependent colour
- SHE: See, Hear, Explore: an exploration method driven by sound
- SI-SNR: Scale-invariant signal-to-noise ratio: an audio quality score unaffected by overall
  loudness
- SIMA: Scalable, Instructable, Multiworld Agent: an agent that follows free-form instructions
  across many 3D game worlds
- SIMPLER: a set of simulated environments for evaluating generalist robot manipulation policies
- SIN [notes: geirhos2019imagenettrained]: Stylized-ImageNet: ImageNet with each image redrawn in
  the style of a random painting
- SL: Supervised learning: learning from labelled examples
- SLATE: an object-centric model improving on Slot Attention by using a Transformer-based decoder
  instead of a pixel-mixture decoder
- SLU: Spoken Language Understanding: extracting intent and meaning from speech
- SLURP: Spoken Language Understanding Resource Package: a dataset of spoken voice-assistant
  commands
- SM: Simple Mass: the simplest of the control domains, a point mass
- SMA: Speech, Music, Audio: the three audio domains the benchmark covers
- SMCA: Spatially Modulated Co-Attention: a DETR attention variant that speeds up convergence
- SMP: Shared Modular Policies: a morphology-agnostic control method that shares one per-limb module
  across a robot's body
- SMPL: a skinned multi-person linear model, a parametric 3D human body model
- SMT: Scene Memory Transformer: an agent memory that attends over stored past observations
- SMURF: Self-teaching multi-frame unsupervised RAFT with full-image warping, an unsupervised
  optical-flow estimator
- SNA: Success weighted by Number of Actions: a navigation score that penalises long action
  sequences
- SNAC: Multi-Scale Neural Audio Codec: an audio codec using residual quantizers at multiple
  temporal resolutions
- SNR: Signal-to-noise ratio: strength of the wanted signal relative to added noise
- SOLV: Self-supervised Object-centric Learning for Videos: a self-supervised model that discovers
  multiple objects in real-world video
- SOTA: State Of The Art: the best published result
- SPACE: Spatial Attention and Decomposition: an unsupervised model that splits an image into
  objects and background
- SPAIR: Spatially Invariant Attend, Infer, Repeat: an unsupervised object-detection architecture
  with a grid-structured object-like latent
- SPC: Speech Commands: a dataset for limited-vocabulary speech recognition
- LSTM-SPCNN: a Crafter baseline (Stanic et al.) with a specialised architecture, far more
  parameters and extensive hyperparameter tuning
- SPL: Success weighted by Path Length: a navigation score that weighs successes by how closely they
  follow the shortest path
- SPOC: SPACE + MOC: the SPACE object detector combined with the MOC continuity method
- SPR: Self-predictive representations: a self-supervised method that trains an encoder to predict
  its own future latent states, for data-efficient Atari RL
- SQ-Codec: a speech codec that applies scalar rounding to each dimension of its latent space
- SQAIR: Sequential Attend, Infer, Repeat: generative modelling of moving objects in video
- SR: Success Rate: the fraction of episodes in which the agent reaches the goal
- SSD: Single Shot Detector: an object detector that predicts boxes and classes in one pass of the
  network, without a separate region-proposal stage
- SSIM: a score of structural similarity between a prediction and a reference, used on images and
  spectrograms
- SSL: Self-Supervised Learning: learning representations from unlabelled data with self-made
  targets
- SSM: State-Space Model: a sequence model with a linear recurrent state that can be computed in
  parallel
- SST-2: Sentiment treebank: a movie-review sentiment classification dataset
- ST: Spatiotemporal: a transformer that attends over space within frames and over time across
  frames
- STEVE: an object-centric video model that decomposes scenes into slots
- STFT: Short-Time Fourier Transform: converts audio into a spectrogram of frequencies over time
- STOI: Short-Time Objective Intelligibility: an automatic score of how understandable speech is
- STORM: a transformer-based world-model agent for Atari
- STOVE: a state-space model for videos combining an image model with a graph-neural-network
  dynamics model of object interactions
- STP: Sliding Tile Puzzle: a planning puzzle where numbered tiles are slid into order
- SUN: SUN database: large-scale scene recognition image dataset (SUN RGB-D is its image-depth
  variant)
- SUPERB: Speech processing Universal PERformance Benchmark, a benchmark of tasks for evaluating
  speech representations
- SVD: singular value decomposition: factorising a matrix, here used to approximate weights with a
  low-rank product
- SVG: Stochastic value gradients: a model-based policy gradient method
- SVHN: Street-View House Number: a dataset of digit images from house-number photos
- SVM: Support Vector Machine: a classic classifier that finds a maximum-margin boundary
- SWA: Sliding Window Attention: restricting each token to attend to nearby tokens only
- SWM: Generative Structured World Models (G-SWM): an object-centric world model
- SWS: Success When Silent: audio-goal navigation success when the sound source has stopped making
  noise
- TB: Terabyte: a unit of data storage
- TBTT: Truncated Backpropagation Through Time: training recurrent models by backpropagating over
  limited sequence windows
- TCC: Temporal Cycle-Consistency: learns per-frame video embeddings by matching frames between two
  videos of the same action
- TCN: Time-Contrastive Network: a self-supervised video embedding that uses closeness in time as
  its training signal
- TD: Temporal Difference: learning value estimates by bootstrapping from the next step's estimate
- TDW: ThreeDWorld: a platform using physics simulation in Unity3D, including impact sounds between
  objects
- TEE: Temporally Equalized Exploration: an exploration scheme that equalises exploration across
  timesteps
- TF [notes: huang2025self]: Teacher Forcing: training each prediction on ground-truth previous items instead of the model's own
- TFC: a variable-frame-rate acoustic tokenizer that assigns downsampling rates to segments by
  entropy under a shared quantizer
- TPIL: Third-Person Imitation Learning: learning from demonstrations seen from a different
  viewpoint than the agent's
- TPU: Tensor Processing Unit: Google's accelerator chip for machine learning
- TRACE: a method that learns an embedding per discrete action through a forward model to transfer
  policies across domains
- TRPO: Trust Region Policy Optimization: a policy-gradient algorithm that bounds each update by a
  divergence constraint
- TSN: Temporal Segment Networks: a video classifier that averages features from several segments of
  a video
- TSP: Travelling Salesman Problem: finding the shortest tour through a set of points
- TTM: Token Turing Machines: a transformer with an external token memory, used as a baseline
- TTS: Text-To-Speech: generating spoken audio from text
- TWM: Transformer-based World Models (Robine et al.): a transformer world-model agent evaluated on
  Atari 100k
- UCB: Upper Confidence Bound: an exploration rule that favours actions with high optimistic value
  estimates
- UCF: UCF101: a dataset of 101 human action classes from videos
- UDIL: Unsupervised Dimension-selection Imitation Learning: picks the expert-state dimensions that
  best distinguish expert transitions from shuffled ones
- UDRL: Upside-Down Reinforcement Learning: treating RL as supervised learning of actions given a
  target return
- UI: User Interface: the on-screen controls of a program
- UL: Unsupervised Learning: learning from unlabelled data
- UMA: Unsupervised manifold alignment: learns a linear map between states of two domains
- UMAP: Uniform Manifold Approximation and Projection for dimension reduction, used to map data to
  2D for visualisation
- URDF: Universal Robot Description Format: an XML file format describing a robot's links and joints
- URL: Uniform Resource Locator: a web address
- US: United States
- UTMOS: UTokyo-SaruLab System for VoiceMOS 2022: a model that predicts speech quality scores
- VAE: Variational Autoencoder: a network that compresses data to a probabilistic latent code and
  reconstructs it
- VALL-E: a neural codec language model from Microsoft that generates speech from text or acoustic
  prompts
- VC: Voice Conversion: changing a speaker's voice while keeping the words
- VEM: Vision Extraction Method: a colour-filter object extractor used as a baseline for Atari
  object detection
- VGG: Visual Geometry Group: the Oxford lab whose plain stacks of 3x3 convolutions (VGG-16, VGG-19)
  carry its name
- VHD: Very High Density: the setting with 90-110 objects per scene in the SCALOR tracking tests
- VIS: Video instance segmentation: segmenting and tracking each object instance across video frames
- VISQOL: Virtual Speech Quality Objective Listener: a perceptual audio quality metric
- VISR: Variational intrinsic successor features: an unsupervised skill-discovery method
- VL: Vision-Language: models handling both images and text
- VLA: Vision-Language-Action model: a model that maps images and language instructions to robot
  actions
- VLD: Very Low Density: a test setting with few objects per scene
- VLM: Vision-Language Model: a model that takes images and text and produces text
- VM22M: VideoMix22M: a curated pretraining dataset of 22 million video samples
- VOC: PASCAL Visual Object Classes: a standard object detection and segmentation benchmark
- VOS: Video Object Segmentation: tracking and outlining objects through a video
- VPT: Video PreTraining: a Minecraft agent trained to imitate gameplay from video labelled by an
  inverse-dynamics model
- VQ: Vector Quantization: snapping continuous vectors to the nearest entry of a learned codebook
- VQA: Visual question answering: answering questions about an image
- VR: Virtual Reality: immersive headset-based display
- VRAM: Video RAM: the memory on a graphics card
- VRNN: Variational Recurrent Neural Network: a recurrent generative baseline with latent variables
  at each step
- VRVQ: Variable-bitrate RVQ: residual vector quantization where the number of quantizers changes
  per frame
- VS: Voice Search: Google's Voice Search traffic test set of anonymised, human-transcribed spoken
  queries
- VT: Variable Terrain: a locomotion task with new hills, steps and rubble each episode
- MSR-VTT | MSRVTT: a large video description dataset for bridging video and language
- VVC: Versatile Video Coding: a standard video compression codec (H.266)
- WER: Word Error Rate: the fraction of words a speech recogniser gets wrong; lower is better
- WSC: Winograd Schema Challenge: a pronoun-resolution commonsense language task
- WSJ: Wall Street Journal: a newswire text corpus (Section 23 is the standard parsing test set)
- XIRL: Cross-embodiment Inverse Reinforcement Learning: self-supervised reward learning from videos
  of different embodiments via temporal cycle-consistency
- YCB: Yale-CMU-Berkeley object and model set: a standard benchmark set of household objects for
  manipulation
- YT1B | YT-Temporal-1B: a large YouTube video pretraining collection
- ZSG: Zero-Shot Generalisation: performing well in new situations in RL without further training

<!-- Terms of art. -->

- transformer: a neural network built from attention layers, which let every part of the input look
  at every other part; the standard architecture for sequences
- ablation: an experiment that removes or swaps one component of a system to measure how much that
  component contributes
- Core ML: Apple's framework for running trained models on its devices' CPU, GPU and Neural Engine
- fine-tuning: continuing to train an already pretrained model on a specific task or dataset,
  usually with a smaller learning rate
- pretraining | pre-training: training a model first on a large general dataset or objective so it
  can later be adapted to specific tasks
- zero-shot: evaluated on new tasks or environments with no further training or task-specific
  examples
- held-out: kept aside during training, so it can test how well the model handles data it has not
  seen
- rollout: one simulated or real run of a policy or model through time, step by step, producing a
  sequence of states and actions
- self-supervised: learned from the data itself, using labels derived automatically (such as
  predicting masked parts), without human annotation
- softmax: a function that turns a list of scores into probabilities that are positive and sum to
  one
- dropout: a regularisation trick that randomly switches off a fraction of units during training so
  the network does not over-rely on any one
- weight decay: a regularisation penalty that gently shrinks model weights toward zero during
  training to reduce overfitting
- object-centric: representing a scene as a set of separate objects rather than one undivided image
  feature
- warmup: starting training with a very small learning rate and raising it gradually over the first
  steps for stability
- backbone: the main feature-extracting network of a model, to which task-specific heads or later
  stages are attached
- world model: a learned model that predicts how the environment will change in response to actions,
  used to plan or train in imagination
- codebook: a table of learned vectors; each input is replaced by its nearest entry, giving a
  discrete token
- tokenizer | tokeniser: a component that converts raw data such as images, audio or text into a
  sequence of discrete tokens a model can process
- actor-critic: a reinforcement learning setup with an actor that picks actions and a critic that
  estimates how good states or actions are
- on-policy: learning only from data collected by the current version of the policy being trained
- off-policy: learning from data collected by other or older policies, such as a stored replay
  buffer
- autoregressive | auto-regressive: generating a sequence one element at a time, each conditioned on
  the elements already produced
- sticky actions: an Atari evaluation setting where each action is repeated with some probability
  (often 0.25), adding randomness to the game
- behaviour cloning | behavior cloning | behavioural cloning | behavioral cloning: training a policy
  by supervised learning to copy the actions an expert took in recorded data
- replay buffer: a memory of past experience (states, actions, rewards) from which training batches
  are sampled again and again
- distillation: training a model, usually a smaller one, to reproduce the outputs or behaviour of
  another model
- self-attention: an attention layer in which each element of a sequence weighs and combines
  information from the other elements of the same sequence
- cross-attention: an attention layer in which elements of one sequence draw on information from a
  different sequence, such as image features
- action repeat: executing each chosen action for several consecutive environment steps, which
  shortens the effective decision horizon
- frame skip | frameskip: advancing the game several emulator frames per agent step, so the agent
  sees and acts only on every few frames
- stop-gradient: blocking gradients from flowing through part of a computation, so that part is
  treated as a fixed target during training
- spectrogram: an image-like picture of a sound showing how energy at each frequency changes over
  time
- slot attention: an attention mechanism that splits a scene's features into a few slots, each
  competing to explain one object
- latent action: a learned, unlabelled code for what changed between two frames, standing in for the
  action when none was recorded
- dynamics model: a model that predicts the next state of the environment given the current state
  and action
- continuous control: tasks where actions are continuous values such as joint torques, as in robot
  locomotion and manipulation
- imitation learning: learning to perform a task by copying demonstrations rather than from a reward
  signal
- few-shot: given only a handful of examples of a task, either as prompt examples or as a small
  training set
- frame stacking | stacked frames: feeding the last few frames together as one input so the agent
  can perceive motion and short-term history
- sample efficiency | sample-efficient: how little experience or data a method needs to reach a
  given level of performance
- positional encoding: extra information added to the inputs that tells an attention model where
  each element sits in the sequence
- credit assignment: working out which earlier actions or events were responsible for a reward that
  arrives later
- return-to-go: the total reward still to be collected from the current step to the end of the
  episode, used as a conditioning input
- goal-conditioned: taking a goal as an extra input, so one policy or model can be asked to reach
  different goals
- linear probe | linear probing: a simple linear classifier trained on frozen features to test how
  much useful information they already contain
- policy gradient: a family of reinforcement learning methods that improve the policy directly by
  following the gradient of expected reward
- value function: an estimate of the total future reward expected from a state (or state and action)
  under a given policy
- epsilon-greedy | ε-greedy: an exploration rule that takes the best-known action most of the time
  and a random one with small probability epsilon
- inverse dynamics model: a model that infers which action was taken from the states before and
  after it
- human-normalized score | human-normalised score: an Atari score rescaled so that random play is 0
  and the human reference is 100%
- beam search: a decoding method that keeps the few most likely partial outputs at each step instead
  of only the single best
- intrinsic reward: a reward the agent generates for itself, such as for novelty or surprise, rather
  than one given by the environment
- target network: a slowly updated copy of a network used to compute stable learning targets
- perplexity: a language-model score measuring how surprised the model is by the text; lower means
  better prediction
- catastrophic forgetting: the loss of previously learned abilities when a network is trained
  further on new data or tasks
- sim-to-real: transferring a policy trained in simulation to the real world, where differences
  cause a performance gap
- commitment loss: a vector-quantisation penalty that keeps encoder outputs close to their chosen
  codebook entries
- posterior collapse: a failure where a latent-variable model learns to ignore its latent code, so
  the code carries no information

## Not terms

- AAAI: a conference name in venue mentions
- AT: Fragment of HTS-AT, an audio transformer model name
- BASE: Ordinary word: the smaller HuBERT model size (BASE vs LARGE)
- BEAT: part of BEATs, which has its own entry
- BY: The attribution element of a Creative Commons licence name such as CC BY
- COMP: A special compression token <COMP> in the CCM method, not an abbreviation
- DE: Language code for German in the EN-DE translation pair
- EN: Language code for English in the EN-DE and EN-FR translation pairs
- FR: Language code for French in the EN-FR translation pair
- GO: Fragment of CS:GO (Counter-Strike: Global Offensive), a video game
- GTX: part of NVIDIA GPU product names
- HERO: the Atari game H.E.R.O., not an abbreviation
- HUB: An ordinary word: a place in the game Satisfactory that the agent is told to go to
- IDF: Fragment of TF-IDF (term frequency-inverse document frequency), a keyword-weighting scheme
- IQ: Fragment of a method name (IQ-Learn), an imitation-learning baseline
- LARGE: An ordinary word: the LARGE model size of HuBERT
- LONG: An ordinary word in capitals, not an abbreviation
- MIT: The MIT software licence, not an abbreviation to define in context
- ML: Fragment of names: Core ML, Unity ML-Agents, Meta-World ML-1
- MNIST: a dataset name (handwritten digits)
- NA: Not applicable, or a fragment of a name
- OMRON: Part of the DUT-OMRON dataset name, a saliency-detection image set
- README: ordinary file name for a project's description file
- REAL: ordinary word in capitals (real, as opposed to simulated)
- SET: ordinary word in capitals
- SI: part of SI-SNR, which has its own entry
- SNE: fragment of t-SNE (t-distributed Stochastic Neighbor Embedding), a 2D visualisation method
  for high-dimensional data
- SST: fragment of SST-2, which has its own entry
- TAB: keyboard key name quoted from in-game instructions
- TV: several senses across notes (total variation, television, TV-L1 optical flow), each clear in context
- VALL: part of VALL-E, which has its own entry
- XL: a suffix of model names (Transformer-XL), not an abbreviation
- XXL: size suffix (extra-extra-large) in model names
