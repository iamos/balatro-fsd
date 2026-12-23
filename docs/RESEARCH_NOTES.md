# Research Notes — Iterative MLP (`mlp_v2`) Improvement (2026-12-16)

## Sources reviewed

1. **Reinforcement Learning for the Game of Balatro: A Fast Simulator and Two-Policy Training Approach** (Periasami et al., arXiv:2610.39049)
   - Balatro has a large state-dependent action space (~3,000 actions), horizons of several hundred decisions, and severe exploration/credit-assignment difficulty.
   - The authors separate the problem into a blind/combat policy and a shop policy, use action masking, and report that training/evaluation should be tracked separately (deterministic eval differs from training rollouts).
   - Sections on "Entropy schedule" and long runs indicate exploration must be maintained over long training; naive single-policy PPO has strong local optima.

2. **Entropy-preserving reinforcement learning** (arXiv:2603.11682)
   - Explicitly documents entropy collapse in online policy-gradient methods: excessive narrowing around high-probability actions gives premature convergence and hurts exploration.
   - PPO's clipped objective only bounds entropy change loosely; explicit entropy control / floor is needed to keep trainability.
   - Recommends monitoring entropy throughout training rather than only via a decaying bonus.

3. **Arbitrary Entropy Policy Optimization / Entropy Is Controllable in Reinforcement Fine-tuning** (arXiv:2510.08141)
   - Entropy can be stabilized at target levels; replacing pure entropy bonus with explicit control/adaptive mechanisms avoids collapse.

4. **Population Based Training of Neural Networks** (Jaderberg et al., arXiv:1711.09846)
   - Jointly optimizes hyperparameters and weights: exploit best checkpoints, mutate hyperparameters on lower-ranked population members.
   - Effective with small populations (e.g. 4–8) and periodic evaluation; diversity in hyperparameters escapes local optima faster than sequential schedules.

5. **Prioritized/curriculum sampling** (e.g. Prioritizing Samples with Reducible Loss, arXiv:2208.10483; DSCL arXiv:2509.14718)
   - Replaying failing/hard cases with bounded mixing can focus learning on frontier examples while avoiding overfitting to noisy cases.
   - We use the actual lost seeds from Blind evaluation (not a fixed prefix) as hard-seed replay data.

6. **Long-horizon credit assignment** (e.g. PiCA arXiv:2605.09287; AdaGamma arXiv:2605.06149)
   - Longer effective horizons (higher gamma / GAE lambda) help propagate win/ante outcomes back to shop and early-combat decisions; adaptive gamma is a candidate future upgrade.

## Decisions applied to this iteration (`v5.0`)

- **Restore exploration signal**: entropy floor raised (`ent_coef` glidepath cap 0.012–0.015 instead of 0.004), `combat_ent_mult` 1.0 instead of 0.5, `lr` floor raised to `1.5e-4` so PPO does not freeze in a low-KL plateau.
- **Longer credit horizon**: expose `--gamma`/`--gae-lambda` (defaults `0.997`/`0.95`), restore them on resume, and include `gamma`/`gae_lambda`/`combat_ent_mult` in PBT mutations.
- **Reward/eval alignment**: configurable `win_bonus` (default 100.0 vs 25.0), `boss_clear_bonus` 6.0 in `v5_balanced`, `zero_discard_penalty` 0.0 (removed from auto-tune; the old penalty discouraged useful discards).
- **Real hard-seed replay**: Rust eval arena now emits per-seed `outcomes`; telemetry picks actual Blind losses (deepest first, up to 150) and supports paired bootstrap promotion gates.
- **PBT + rollback**: 4-worker PBT mutates `lr`, `ent_coef`, `shop_ent_mult`, `combat_ent_mult`, `gamma`, `gae_lambda`, `clip_range`; every round saves a versioned champion snapshot `artifacts/mlp_v2_pbt_champion_r{round}.zip` in addition to worker checkpoints, so any prior generation can be restored.
- **Future (P4 if plateau)**: two-policy split (blind vs shop) following arXiv:2610.39049, entity-transformer representation, or explicit adaptive entropy control (REPO-style).
