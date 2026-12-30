# Academic Rigor & Design Audit (`ACADEMIC-RIGOR-AUDIT`)

- **Audit Date**: 2026-12-30
- **Base Commit**: `main` @ `1f1fedf` (strictly read-only static audit; zero source edits, zero builds, zero GPU/MPS interference)
- **Companion Architecture Reference**: `docs/architecture/MODEL_AND_TRAINING_DEEP_DIVE.md`
- **Scope**: 4-parallel audit covering (1) Entity Transformer / Tokenizer / Representation Health, (2) PPO / Dual HL-Gauss Critic / PLR / Calibration, (3) Asymmetric Actor-Critic / Information Fairness / Evaluation Statistics, and (4) NeurIPS/ICLR Reproducibility & Paper-Grade Test Suite.

> **Factual Corrections to `MODEL_AND_TRAINING_DEEP_DIVE.md` (Verified Against `main` @ `1f1fedf`)**:
> 1. **Encoder deepcopy symmetry**: `token_model.py:748-761` explicitly calls `_reset_parameters()` / `reset_parameters()` on every layer after `nn.TransformerEncoder(...)`; fresh layers are **not** identical.
> 2. **AdamW weight decay exclusions**: `ppo_trainer.py:386-410,445,507-528` explicitly **excludes** `LayerNorm`, `Embedding`, `.bias`, `<2D` params, and name tokens `("norm", "ln", "emb", "embed", "embedding")` whenever `base_weight_decay > 0.0`.
> 3. **Async PLR `set_fdr_priority`**: `ppo_trainer.py:7886-7896` and `shared_ring.py:462,690` already wire non-blocking IPC control messages for `"set_fdr_priority"` in async mode; it is **not** dead code.

---

## 1. Architecture & Algorithm Spec Table (Paper Appendix Style)

### 1.1 Observation & Tokenizer (`v11_zero_drop_p2`)
| Parameter | Value / Formula | Source (`file:line`) |
|---|---|---|
| Observation version | `v11_zero_drop_p2` | `crates/balatro-core/src/token_encoder.rs:143-189,213` |
| Sequence length | `49` (`1 GLOBAL [idx 0] + 48 entity/context tokens`) | `token_encoder.rs:61-62` |
| `GLOBAL_TOKEN_DIM_V11` | `252` (`211 + 7 + 34`) | `token_encoder.rs:143-189` |
| `GROUP_FLAT_DIM_V11` | `1497` | `token_encoder.rs:138,189` |
| `GROUP_NAMES` (10) | `[hand, jokers, consumables, shop, pack, boss, hand_levels, deck_summary, vouchers, tags]` | `token_encoder.rs:38-49` |
| `GROUP_MAX_SLOTS` | `[16, 10, 4, 8, 5, 1, 1, 1, 1, 1]` (sum `= 48`) | `token_encoder.rs:50,61` |
| `GROUP_DIMS_V11` | `[8, 43, 1, 44, 48, 78, 84, 100, 33, 48]` | `token_encoder.rs:124-135,187` |
| `GROUP_FLAT_OFFSETS_V11` | `[0, 128, 558, 562, 914, 1154, 1232, 1316, 1416, 1449, 1497]` | `token_encoder.rs:136-137,188` |
| Categorical fields / vocab | `NUM_CAT_FIELDS = 7`, vocab `[320, 8, 15, 5, 5, 10, 5]` (sum `= 368`, `padding_idx=0`) | `token_encoder.rs:282-292`; `token_model.py:708-714` |
| `PRIV_DIM` (train-only critic) | `32` (`PRIV_TOP_N = 8`; zero raw RNG/seed/draw-order leak into actor) | `crates/balatro-core/src/privileged.rs:38,41`; `token_model.py:46` |

### 1.2 Neural Backbone, Readout & Heads
| Parameter | Value / Formula | Source (`file:line`) |
|---|---|---|
| Encoder backbone | 4-layer Pre-LN Transformer (`d_model=256`, `nhead=4`, `head_dim=64`, `FFN=1024`, `GELU`, `dropout=0.0`, `norm_first=True`, `encoder.norm=None`) | `token_model.py:543-547,734-761` |
| Embeddings init | `type_embedding`: default `N(0, 1)`; `pos_embeddings`: `normal_(0, 0.02)` (`use_pos_embedding=True`) | `token_model.py:694-702` |
| `context_key_visible` | `True` default for `v8+` | `token_model.py:600,674-676` |
| `v42_readout_mode` | `("legacy", "replace", "balance_gate")`, alias `"direct_pool_replace" -> "replace"` | `token_model.py:131-134,1892-1929` |
| `v42_readout_gate_init` | `-2.0` (`sigmoid(-2.0) ≈ 0.1192`) | `token_model.py:134,1372-1384` |
| Post-readout PMA | `use_post_readout_queries`, `Q=4` (`randn * 0.02`), `readout_fuse_mode in ("add", "concat")` | `token_model.py:582,756-790,1601-1632` |
| Pointer & Subset heads | `POINTER_NUM_ACTION_TYPES=17`, `SEQ_LEN=49`; `SubsetScorerHead` (`d=256, h=64, feat=10×3=30`) | `token_model.py:48-62,287,1414-1420` |
| Head init | Policy/pointer/subset: `orthogonal_(gain=0.01)`; HL-Gauss value heads: `normal_(0, 0.01)`; `v41_cls_readout_proj`: `xavier_normal_(0.5)` (`replace`) / `normal_(0, 0.02)` (`balance_gate`) | `token_model.py:298,920,959,963,982,1027,1032,1367` |

### 1.3 RL Objective, Optimizer, PLR & Calibration
| Parameter | Value / Formula | Source (`file:line`) |
|---|---|---|
| Rollout & batching | `n_envs=256`, `steps_per_env=128`, `N=32768`, `minibatch=4096`, `n_epochs=4` | `native_collector.py:746-748`; `train_token_ppo.py:852-853` |
| Discount & GAE | `γ=0.996` (argparse default `0.998`), `λ=0.96` (preset split: `λ_combat=0.88`, `λ_macro=0.975`) | `cli_presets.py:124-125`; `policy_math.py:1174-1265` |
| Advantage normalization | `(A_mb - mean(A_mb)) / (std(A_mb) + 1e-8)` on full logical minibatch | `ppo_trainer.py:2690-2703` |
| PPO-Clip & KL early stop | `clip_range=0.2` (V41: `0.15`), `target_kl=0.03` (stop when `mean((r-1)-log r) > 1.5 * target_kl`) | `ppo_trainer.py:2908-2913,3437,3528` |
| Optimizer & grad clip | `AdamW(β1=0.9, β2=0.999, eps=1e-8, fused=True)`, `max_grad_norm=0.5`, WD excluded on `LayerNorm`/`Embedding`/`bias`/`<2D` | `ppo_trainer.py:386-410,447-569,3343-3345` |
| LR schedule | `min_frac + (1 - min_frac) * (1 - clamp(progress, 0, 1))`, `min_frac=0.3` (V41/V42 pilot: `1.0`) | `policy_math.py:1081-1084` |
| HL-Gauss Critic | `num_bins=51`, `support=[-0.1, 1.0]` (default `[0, 1]`), `Δ=(vmax-vmin)/51 ≈ 0.02157`, `σ=0.75·Δ ≈ 0.01618`, `erf` CDF mass, fp32 expectation `Σ softmax(z)_k c_k` | `policy_math.py:2036-2148`; `token_model.py:2922-2928` |
| Dual privileged critic loss | `L_V = L_HL(priv) + L_HL(pub)`, `vf_coef=0.5` (`priv` receives `value_in.detach()`) | `ppo_trainer.py:2920-2940`; `token_model.py:2934` |
| FDR / PLR sampling | `weight(e) = (max(priority, 0) + 1) * (1 + staleness)`, `staleness = generation - last_generation`; `priority(deck) = 1.0 + (1.0 - win_rate) ∈ [1.0, 2.0]` | `crates/balatro-infer/src/hybrid_env/fdr.rs:239-277`; `ppo_trainer.py:301-334` |
| `p_win_calib_head` & ECE | Masked fp32 BCE (`w=0` replay, `1/(1-q)` non-replay), self-normalized `Σ w_i BCE_i / max(1, Σ w_i)`; eval game-weighted `ECE_game` with `w_i = 1/(G·L_g)` | `ppo_trainer.py:1989-2013,3235`; `repr_health.py:1080-1240` |

### 1.4 Evaluation Protocol & Representation Health
| Parameter | Value / Formula | Source (`file:line`) |
|---|---|---|
| Official / V41 unseen windows | `UNSEEN_20000..20499` (`N=500`); `UNSEEN_V41_21500..22999` (`N=1500`); `MULTIDECK_UNSEEN_MIN_START=24000` | `seed_registry.py:39-42,67-68`; `run_v41.py:42-46` |
| Sealed holdout block | `("SEALED_HOLDOUT", "GOLD_HOLDOUT")` fail-closed | `postmortem.py:21,94-110` |
| Binary win-rate stats | Exact two-sided McNemar (`Fraction` + `math.comb`), Wilson 95% CI (`z=1.959964`), Newcombe Method 10 paired diff CI, `N >= 500` | `promotion_stats.py:21-22,102-157,287-329` |
| SLA latency gate | `p95 <= 100.0 ms`, `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, `nan/inf == 0` | `promotion_stats.py:23`; `eval_token_transformer.py:229-267` |
| Repr health metrics | `eff_rank` = Roy & Vetterli `exp(-Σ p_i log p_i)`; `e90/e95` = centered `cumsum(σ^2)`; dormant `τ=0.10` (post-GELU `linear2` input); `masked_decision_tv` in fp64 | `repr_health.py:457-509,567-577,796-810,1940-1988` |
| Red-flag thresholds | `CLS_COLLAPSE`: `e90 <= 16` or `cls/pool < 0.60`; `DORMANT_HIGH`: `>= 0.20`; `PWIN_CALIB_HIGH`: `> 0.08`; `MACRO_MISS`: `total >= 20 & share >= 0.70` | `repr_health.py:812,1715-1748` |

---

## 2. Academic Standard Alignment Matrix

| Item | Academic Standard | Code `file:line` | Verdict | Recommendation |
|---|---|---|---|---|
| **Tokenizer (`v11_zero_drop_p2`)** | Entity-centric RL token sets | `token_encoder.rs:50,143-189,1440-1448` | **Aligned** (F5 caveat) | Re-evaluate shop overflow order (`items→vouchers→boosters` drops vouchers/boosters at cap 8). |
| **4L Pre-LN Transformer** | Xiong et al. (2020), ICML | `token_model.py:734-761` | **Aligned** | Update stale Deep Dive §3.3 claim (layers are independently reset on fresh init). |
| **Embedding Init Scale** | `N(0, 0.02)` / `1/sqrt(d)` (`[확인 필요]`) | `token_model.py:694-702` | **Deviation** | `type_embedding` uses default `N(0,1)` (50× `pos_embeddings`'s `0.02`); standardize on fresh runs. |
| **Readout: `legacy` / `v41` additive** | Normalized multi-layer pool | `token_model.py:1635-1677,1918-1929` | **Deviation** | Unnormalized `L0..L3` taps (`3.68×` raw norm gap) drown `L0/L1`; superseded by `replace`/`balance_gate`. |
| **Readout: `replace` / `balance_gate`** | Normalized multi-layer pool / gated fusion | `token_model.py:1354-1384,1892-1917` | **Aligned** | Equalizes all 8 pooled branches to exact `12.50%` energy and normalizes `ctx_fuse_res` in `replace`. |
| **Readout: PMA (`use_post_readout_queries`)** | Set Transformer (Lee et al., 2019, ICML) | `token_model.py:766-790,1601-1632,2799` | **Aligned** (asymmetry caveat) | L3-only PMA inherits `L3 ffn_delta` collapse; see `V42-R1` for `L0..L3` Layer-Fused PMA. |
| **Permutation Equivariance (Slots)** | Set Transformer (Lee et al., 2019) | `token_model.py:696-704,1807-1813` | **Deviation** | `pos_embeddings` applied to all 10 groups; justified for `jokers` (order matters), unnecessary for `shop`/`pack`/`consumables`. |
| **`context_fuse` Index Coupling** | Fixed-slot singleton concat | `token_model.py:718-732,1876-1891` | **Aligned** | Distinct singleton roles `[boss, hand_levels, deck_summary, vouchers, tags]`. |
| **Encoder Padding Mask** | Bool mask → `-inf`; prevent NaN | `token_model.py:1819-1825,1843-1869` | **Aligned** | Index 0 (`GLOBAL`) forced `False` — all-pad NaN impossible in self-attention. |
| **`M_ctx` Mask & Docstring** | `-inf` mask / exact key blocking | `token_model.py:535-538,674-676,1544-1556` | **Deviation** | Uses finite `-1.0e4`; docstring says context keys blocked while default `context_key_visible=True` for `v8+`. |
| **Pool / Pointer AMP dtype** | fp32 reduction under AMP | `token_model.py:1665-1668,1827-1859` | **Bug-Risk** | External `bf16` autocast with `model.use_bf16_autocast=False` runs mean/max pool in `bf16`; force `.float()` inside pooler. |
| **`context_key_visible=True` Overlap** | Clean entity vs global context separation | `token_model.py:674-676,1600,1649,1876-1891` | **Deviation** | Context slots `44..48` enter 4 pathways (attn keys, pool, `context_fuse`, PMA KV), distorting unweighted `mean_pool`. |
| **`eff_rank` / `e90` / `e95`** | Roy & Vetterli (2007), EUSIPCO | `repr_health.py:457-509,560-564` | **Aligned** (scope caveat) | Exact Shannon `erank` formula; `layer_e90` monitors token `0` only (add `ffn_delta`/all-token hooks when debugging). |
| **Dormant Neuron Ratio** | Sokar et al. (2023), ICML; Dohare et al. (2024), Nature | `repr_health.py:567-577,796-810` | **Aligned** (GELU caveat) | Matches Sokar `τ=0.10` score; note GELU measures low-activity units rather than ReLU-dead units. |
| **`blind_shop_cos`** | Anisotropy-aware class separability | `repr_health.py:745-752` | **Deviation** | Uncentered mean cosine is inflated by shared mean offset; add centered cosine / Fisher ratio alongside. |
| **`masked_decision_tv`** | Exact TV `0.5‖P-Q‖₁` on valid support | `repr_health.py:1940-1988` | **Aligned** | CPU `float64`, fails closed to `NaN` on non-finite valid logits. |
| **PPO-1..6, 9–10 (GAE, Adv Norm, Clip, KL Stop, Grad Clip, LR)** | Schulman et al. (2016, 2017); Huang et al. (2022) | `policy_math.py:1049-1084,1174-1265`; `ppo_trainer.py:2690-2703,2908-2913,3343-3345,3437,3528` | **Aligned** | Exact canonical PPO-Clip, k3 KL estimator (`1.5×target_kl`), global clip `0.5`, logical-minibatch adv norm. |
| **PPO-8: AdamW `eps`** | Huang et al. (2022): `eps=1e-5` | `ppo_trainer.py:447-454,569` | **Deviation / Bug-Risk** | Uses PyTorch default `eps=1e-8` (sensitive under `amp_bf16=True` and small late gradients); A/B `eps=1e-5`. |
| **PPO-11: Weight Decay Exclusions** | Loshchilov & Hutter (2019), ICLR | `ppo_trainer.py:386-410,445,507-528` | **Aligned** | Correctly excludes `LayerNorm`, `Embedding`, `bias`, `<2D`. Update Deep Dive §5.3. |
| **HL-Gauss Critic (Support, `σ/ζ`, Recovery, Dual Loss)** | Farebrother et al. (2024), ICML | `policy_math.py:2036-2148`; `token_model.py:2922-2934`; `ppo_trainer.py:2920-2940` | **Aligned** | Exact `erf` bin mass (`σ=0.75·Δ`, `m=51`, `[-0.1, 1.0]`); `priv` takes `value_in.detach()` so only `vf_loss_pub` trains trunk. |
| **PLR Priority/Staleness Formula** | Jiang et al. (2021), ICML: `(1-ρ)P_S + ρP_C` | `crates/balatro-infer/src/hybrid_env/fdr.rs:239-277`; `ppo_trainer.py:301-334` | **Deviation** | Multiplicative `(max(p,0)+1)(1+s)` lets unbounded `staleness` overwhelm `priority ∈ [1,2]`. Bound `staleness` or switch to additive `(1-ρ)P_S + ρP_C`. |
| **PLR Async Updates** | Per-rollout priority refresh | `ppo_trainer.py:7886-7896`; `shared_ring.py:462,690` | **Aligned** | Functional via non-blocking IPC control message. Update Deep Dive §5.5 / §6. |
| **`p_win` Calib & FDR Debiasing** | Naeini et al. (2015); Guo et al. (2017); IPS | `ppo_trainer.py:1989-2013,3235`; `repr_health.py:1080-1240` | **Deviation / Bug-Risk** | Self-normalized ratio `Σ w·BCE / Σ w` cancels constant `1/(1-q)` (pure masking of FDR rows). Skew risk if `q` varies across `PwinReplayCache` blocks; eval `val_ece_pwin_g` properly weights by `1/(G·L_g)`. |
| **AAC Privileged Isolation & Zero Leak** | Pinto et al. (2018), RSS | `token_model.py:2773,2865-2877,2934-3044`; `eval_token_transformer.py:200-227`; `privileged.rs:6-7,169-197`; `extract.rs:687,728-755` | **Aligned** | Zero `privileged`/RNG/seed/draw-order path into actor, `p_win_calib_head`, GAE baseline (`V_pub`), or inference. |
| **Sealed Holdouts & Paired Binary Stats** | McNemar (1947); Wilson (1927); Newcombe (1998) | `postmortem.py:21,94-110`; `promotion_stats.py:21-22,102-157,287-329` | **Aligned** | Exact `Fraction` McNemar, Wilson 95% CI, Newcombe Method 10 paired diff CI, `N>=500`. |
| **Continuous Metric CIs & IQM** | Agarwal et al. (2021), NeurIPS | `promotion_gate.py:232-246`; `run_v41.py:113-116` | **Deviation** | No bootstrap CI or IQM for `mean_ante`, `val_ece_pwin_g`, or effort metrics (point estimates only). |
| **Multi-Arm A/B Stats (`run_v42.py`)** | Paired hypothesis test + CIs | `scripts/run_v42.py:493-582` | **Deviation / Bug-Risk** | `decide_readout_ab_winner` uses point thresholds only; add paired McNemar + Newcombe delta CI. |
| **Multiple-Comparison Correction** | Holm (1979); Benjamini-Hochberg (1995) | `review_lost_games.py:360-371` (only); absent in `promotion_gate.py`, `run_v41.py`, `run_v42.py` | **Deviation** | Add Holm-Bonferroni / BH for `15×8` multi-deck and multi-segment/multi-arm claims. |
| **Training-Seed Variance** | Agarwal et al. (2021); Henderson et al. (2018) `[확인 필요]` | Entire eval pipeline | **Deviation** (Scope) | CIs measure *eval-seed* variance conditional on 1 training seed; state explicitly or run ≥3 training seeds for flagship claims. |

---

## 3. Paper-Grade Test Suite Hardening Roadmap

| Priority | Test Name | Exists? | Target File | Exact Assertion & Tolerance |
|---|---|---|---|---|
| **P0** | **Padding invariance** | Missing | `tests/unit/test_model_invariants.py` (new) | Perturb all `pad_mask=True` features (`±1e4`) and `cat_ids`; assert `max_abs_diff == 0.0` (CPU fp32; `<= 1e-6` MPS/bf16) on all policy, pointer, value, `p_win_calib`, and subset logits. |
| **P0** | **Slot permutation invariance / equivariance** | Partial | `tests/unit/test_model_invariants.py` (new) | Permute valid slots inside `hand`/`jokers`/`shop`/`pack`; assert global value/type logits invariant (`atol=1e-5`) and `pointer_entity_logits` equivariant (`atol=1e-5`), documenting order-sensitive `jokers`. |
| **P0** | **Illegal action prob `== 0.0` (all pointer stages)** | Partial | `tests/unit/test_pointer_head.py` (extend) | Extreme logits (`±1e4`, bf16→fp32) across `action_type`, `entity`, `card_target`, `play_subset`, `disc_subset`; assert `(probs[~mask]==0.0).all()`, finite, `|sum-1|<1e-6`, all-pad row safe. |
| **P0** | **Asymmetric Critic zero-leakage (forward + grad)** | Partial (grad-only) | `tests/unit/test_model_invariants.py` (new) | Compare `privileged=zeros` vs `randn*100` vs `None`; assert exact `0.0` diff on ALL actor/policy/subset/pointer logits and public `value`/`p_win_calib_logit` + exact `0.0` priv grads on trunk/actor. |
| **P1** | **HL-Gauss expectation recovery dense sweep** | Partial | `tests/unit/test_fighting_spirit_aux.py` (extend) | 101-point sweep across `[0,1]` and `[-0.1,1.0]` (`m=51, σ/Δ=0.75`); `|sum(q)-1|<1e-6`, `q>=0`, interior error `<1e-4`, strict monotonicity. |
| **P1** | **PLR / FDR sampling distribution convergence** | Partial | `crates/balatro-infer/src/hybrid_env/fdr.rs` (extend) | `N=20,000` draws vs theoretical `(max(p,0)+1)(1+s)/Σw` (incl. negative `p`); TV `< 0.015` and Pearson χ² `p > 0.01`. |
| **P1** | **PPO-Clip 4-quadrant & GAE closed-form identity** | Partial (no clip test) | `tests/unit/test_policy_math_fp32.py` (extend) | All 4 PPO-clip quadrants (`adv ≶ 0`, `r ≶ 1±ε`) exact loss (`atol=1e-6`) + exact `0.0` grad in clipped regions; GAE mixed terminal/truncated toy trajectories (`atol=1e-6`). |
| **P2** | **IPS `p_win_calib_head` unbiasedness under FDR skew** | Partial | `tests/unit/test_v41_pwin_fdr_truncation.py` (extend) | Synthetic `p*=0.25`, losing FDR skew `p_fdr=0.05` (`mix_ratio=0.25`); assert unweighted BCE biased while masked/IW objective converges within `|p_hat - p*| < 0.02`. |

---

## 4. Reproducibility & Fairness Checklist (NeurIPS / ICLR)

| Criterion | Status | Evidence (`file:line`) | Action / Gap |
|---|---|---|---|
| Deterministic seeding & bit-exact rollout gate | **Met** (manual) | `scripts/verify_bit_exact_256x128.py:59-203`; `checkpoint.py:2331-2414` | Add CI trigger; expand beyond `b_red`/`stake=8`/`v9_all_deck` to `v11` + multi-deck. |
| Physics / zero-heuristic / solver parity gates | **Met** (manual) | `scripts/verify_solver_signoff.py:166-785` (120 combos, 75 states × v8–v11) | Wire into `.github/workflows/ci.yml`. |
| Checkpoint SHA-256 & config provenance | **Partial** | `checkpoint.py:111-171,2592-2795`; `run_v41.py:42-45`; `run_v42.py:24` | Record `git_commit`, `git_dirty`, `torch`/`numpy`/`rustc`, and `_native.abi3.so` SHA-256 inside checkpoints; upgrade `run_v42.py` from 8-char prefix to full 64-hex SHA-256. |
| CI gates (lint, build, unit tests, LuaJIT oracles) | **Partial** | `.github/workflows/ci.yml:22-190` | Add `verify_solver_signoff.py` and `verify_bit_exact_256x128.py` jobs. |
| Dependency / environment pinning | **Partial** | `rust-toolchain.toml:1-2`; `requirements-ci.txt:4-7`; `pyproject.toml:8` | Add GPU/MPS training stack lockfile (`uv.lock` or pinned `requirements-train.txt`). |
| Train-vs-eval split & sealed holdout hygiene | **Met** | `run_v41.py:47-49,179-214`; `test_seed_registry.py:15-245` | Register `UNSEEN_V41_` inside `SeedWindowRegistry`. |
| Statistical significance & multi-seed reporting | **Partial** | `promotion_stats.py:102-329`; `run_v41.py:907-957` | Add bootstrap CIs/IQM for continuous metrics, McNemar/CI inside `run_v42.py --compare`, Holm-Bonferroni for multi-deck, and document single-training-seed scope. |

---

## 5. Verified Academic References
- Lee, J., et al. (2019). *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*. ICML 2019.
- Xiong, R., et al. (2020). *On Layer Normalization in the Transformer Architecture*. ICML 2020.
- Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality*. EUSIPCO 2007.
- Sokar, G., et al. (2023). *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*. ICML 2023.
- Dohare, S., et al. (2024). *Loss of plasticity in deep continual learning*. Nature, 632, 768–774.
- Schulman, J., et al. (2016). *High-Dimensional Continuous Control Using GAE*. ICLR 2016.
- Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
- Huang, S., et al. (2022). *The 37 Implementation Details of Proximal Policy Optimization*. ICLR Blog Track.
- Farebrother, J., et al. (2024). *Stop Regressing: Training Value Functions via Classification*. ICML 2024.
- Jiang, M., et al. (2021). *Prioritized Level Replay*. ICML 2021.
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR 2019.
- Naeini, M. P., et al. (2015). *Obtaining Well Calibrated Probabilities Using Bayesian Binning*. AAAI 2015.
- Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
- Pinto, L., et al. (2018). *Asymmetric Actor Critic for Image-Based Robot Learning*. RSS 2018.
- Agarwal, R., et al. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice*. NeurIPS 2021.
- Wilson, E. B. (1927), McNemar, Q. (1947), Newcombe, R. G. (1998), Holm, S. (1979), Benjamini & Hochberg (1995).
- Henderson, P., et al. (2018). *Deep Reinforcement Learning that Matters*. AAAI 2018. `[확인 필요]`
- Devlin et al. (2019) / Radford et al. (2019) embedding init `N(0, 0.02)` convention. `[확인 필요]`
