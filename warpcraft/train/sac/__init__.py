"""FlashSAC training lane for warpcraft.

Implements the FlashSAC algorithm from arXiv 2604.04539, adapted to our
multi-discrete diamond action space via the discrete-SAC formulation
(Christodoulou 2019). Reuses `train.envs.make_diamond_env` and the
warpcraft batched-env infrastructure so it can be benchmarked
head-to-head against the DreamerV3 lane.

Key FlashSAC bits we implement:
  * 6-layer inverted-residual MLP blocks for actor + twin critics
  * Unit-norm weight projection after every gradient step
  * Learned RMSNorm before each value head
  * BatchNorm before each nonlinearity (gradient stability)
  * Twin critics with clipped double-Q, target nets via τ=0.01 EMA
  * Adam + cosine LR decay 3e-4 → 1.5e-4
  * Low UTD: 2 gradient updates per 1024 collected transitions

Adaptations vs the paper:
  * Flat categorical actor head over 25 action combinations rather
    than continuous Gaussian; entropy regularization via the discrete
    SAC objective rather than fixed action-std σ_tgt
  * One scalar Q-value per action instead of a distribution over return
    atoms; the discrete SAC loss consumes this per-action vector
  * Fresh three-stage IMPALA-style CNN encoder instead
    of reusing DreamerV3's MultiEncoder
"""
