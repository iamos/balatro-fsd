# Microbenchmark — 4L v4 deck64 c153 (`entity_token_v4`, MPS, 2026-12-18)

읽기 전용(코드/체크포인트 수정 없음) 실측. 체크포인트 `artifacts/entity_token_4l_ctx_step10_v4_deck64_lr5e5_c153.pt`
(4L, `d=256`, `nhead=4`, `bf16 autocast`, 3,776,183 params), anchor `entity_token_4l_ctx_step8_stopwin_latehs_lr5e5.pt`,
`torch 2.14.1` MPS, `torch.set_num_threads(10)`, `n_threads=10`.

## 1. 1 cycle(32,768 steps, n_envs=256, steps/env=128) 시간 분해

실제 경로 `collect_rollout_native` → `fill_anchor_logits` → `evaluate_buffer(pre)` → `ppo_update` →
`evaluate_buffer(post, post-eval-interval=5 가중 1/5)` 합계. 실측 JSON: `artifacts/bench_cycle_v4_c153.json`.

### 1-1. Cycle 구성 (실제 함수, minibatch 4096 vs 8192)

| 구성 | mb=4096 시간(s) | mb=4096 비중 | mb=8192 시간(s) | mb=8192 비중 |
| :--- | ---: | ---: | ---: | ---: |
| Rollout collect (`collect_rollout_native`) | 2.787 | 23.34% | 2.787 | 23.97% |
| `fill_anchor_logits` (8×4096 no-grad fwd) | 0.523 | 4.38% | 0.523 | 4.50% |
| `evaluate_buffer` pre (8×4096) | 0.609 | 5.10% | 0.609 | 5.24% |
| PPO update (4 epochs) | 7.904 | 66.21% | 7.592 | 65.30% |
| `evaluate_buffer` post ×1/5 (실측 0.580s) | 0.116 | 0.97% | 0.116 | 1.00% |
| **Cycle 합계 (post every 5)** | **11.938** | **100%** | **11.626** | **100%** |
| 참고: post every 1 cycle | 12.402 | — | — | — |

- 실제 c153 로그 평균(재개 103 cycles, post-eval every 5) ≈ **11.89 s/cycle**로 재현 일치.
- Cycle throughput: mb=4096 **2,745 steps/s**, mb=8192 **2,819 steps/s** (4096은 32 minibatch/4 epoch, 8192는 16 minibatch/4 epoch).

### 1-2. Rollout collect 내부 분해 (동일 루프 미러 + 구간별 MPS sync, 128 iterations)

| 구간 | 시간(s) | collect 비중 |
| :--- | ---: | ---: |
| H2D token/action-mask 입력 (`native_token_tensors` + mask, sync 포함) | 0.629 | 21.5% |
| MPS rollout forward (synced; 내부 host dispatch 0.886s = **31.8% / forward의 95.0%**) | 0.932 | 31.8% |
| `masked_distribution` (`log_softmax`/exp) | 0.039 | 1.3% |
| probs D2H + CPU `multinomial` | 0.039 | 1.3% |
| actions H2D + `gather` | 0.050 | 1.7% |
| logp/value D2H | 0.050 | 1.7% |
| buffer write (numpy scatter) | 0.047 | 1.6% |
| **Rust env step (`step_batch_zero_copy_tokens`)** | **1.119** | **38.2%** |
| info/episode bookkeeping | 0.003 | 0.1% |
| bootstrap forward + GAE numpy | 0.018 | 0.6% |
| **미러 loop total wall (extra sync 포함)** | **2.930** | **100%** |
| 실제 `collect_rollout_native` | 2.787 | — |

- **Rollout forward eager/MPS 오버헤드**: forward host dispatch가 synced forward의 **95.0%**(0.886/0.932s).
  별도 batch 실측: bs=256 eager synced 6.14–6.91ms vs dispatch-only 5.88–6.00ms, GPU wait ≈0.012ms;
  bs=512 synced 9.18–9.44ms vs dispatch-only 8.97–9.22ms, GPU wait ≈0.012ms.
  → rollout forward는 사실상 **Python/ATen eager launch-bound**(GPU 커널은 숨겨짐).
- Rollout forward 절대 비중: cycle의 **7.8%**(0.932/11.938), collect의 31.8%.

### 1-3. PPO update 4-epoch 분해 (미러, 실제 7.904/7.592s 대비 +1.5% sync 오버헤드)

| 구간 | mb=4096(s) | mb=4096 비중 | mb=8192(s) | mb=8192 비중 |
| :--- | ---: | ---: | ---: | ---: |
| Minibatch H2D (`batch_tensors`) | 0.246 | 3.1% | 0.179 | 2.4% |
| Forward (fwd) | 2.580 | 32.2% | 2.527 | 33.7% |
| Loss terms (mask/KL/entropy) | 0.101 | 1.3% | 0.050 | 0.7% |
| **Backward** | **4.495** | **56.0%** | **4.460** | **59.5%** |
| clip_grad_norm + AdamW step | 0.542 | 6.8% | 0.248 | 3.3% |
| metric `.item()` sync | 0.056 | 0.7% | 0.027 | 0.4% |
| 기타(initial H2D/randperm) | 0.003 | ~0% | 0.003 | ~0% |
| **미러 합계 (실제: 7.904 / 7.592)** | **8.024** | **100%** | **7.495** | **100%** |

- **PyTorch eager/MPS fwd+bwd 절대 비중: cycle의 59.3%(mb4096) / 60.1%(mb8192)** — 압도적 최대 병목.

## 2. n_envs / rollout_steps 스케일링 + GPU/RAM/swap

`minibatch=8192`, 4 epochs, post-eval every 5 가중 cycle wall 기준. GPU/RAM은 250ms 시스템 메트릭 샘플 전체 평균/최대.
JSON: `artifacts/bench_scaling_v4_c153.json`.

| n_envs | rollout_steps | steps/env (GAE horizon) | collect(s) | collect steps/s | cycle wall(s) | cycle steps/s | GPU util mean/max | GPU power mean/max(W) | chip power mean/max(W) | RSS peak(MB) | system RAM max(GB) | swap max(GB) | RAM pressure max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 32,768 | 128 (>=64,>=128) | 2.861 | 11,453 | 11.925 | 2,748 | 88.3% / 100% | 57.6 / 84.7 | 129.7 / 196.3 | 932 | 70.77 | 1.675 | 16% |
| 512 | 32,768 | 64 (>=64 only) | 1.910 | 17,153 | 10.986 | 2,983 | 89.5% / 100% | 62.4 / 84.7 | 140.6 / 193.5 | 999 | 70.04 | 1.675 | 16% |
| 1024 | 32,768 | **32 (<64 탈락)** | 1.575 | 20,810 | 10.618 | 3,086 | 88.4% / 100% | 63.6 / 84.9 | 140.8 / 196.9 | 1,093 | 70.79 | 1.675 | 16% |
| 512 | 65,536 | 128 (>=64,>=128) | 4.469 | 14,664 | 22.230 | 2,948 | 87.8% / 100% | 62.1 / 88.0 | 142.5 / 198.1 | 1,399 | 71.52 | 1.675 | 16% |

- **안전 가드레일**: system RAM 및 swap 사용량이 모두 안전 예산 이내(swap 증가 ~0.08GB), RAM pressure 16%. 모두 통과.
- **GAE horizon**: 1024×32,768은 steps/env=32로 권장 하한(>=64) 미달 → **부적격**. 512×32,768은 정확히 64(하한 통과), 512×65,536은 128 유지.
- **효과**: n_envs를 256→512로 올리면 collect 2.861→1.910s(-33%)로 cycle 11.925→10.986s(**+8.5% cycle throughput**), 1024는 collect만 1.575s로 줄고 PPO update 7.8s가 고정이라 cycle 이득 포화(+12.3%, 단 horizon 탈락). 512×65,536은 horizon 128을 유지하지만 cycle wall 2배(22.23s)로 throughput은 512×32,768과 거의 동일(2,948 vs 2,983 steps/s). GPU util은 전 조합 88–90%로 PPO update가 이미 MPS를 포화.

## 3. `torch.compile(MPS)` 동작·그래프 브레이크·속도·수치차

`torch.compile(model)` (default inductor backend), fresh inductor cache. JSON: `artifacts/bench_compile_v4_c153.json`.

- **동작**: 성공(오류 없음). `torch._dynamo.explain`: **Graph Count 2, Graph Break Count 1, Op Count 140**.
  - 유일한 break: `token_model.py:308` `with warnings.catch_warnings():` (`step_unsupported` Python context manager) — fullgraph 불가 원인 1곳.
  - 나머지 140 ops(projection/embedding/TransformerEncoder/context fuse/heads)는 graph capture.
- **컴파일 시간**: bs=256 첫 호출 1.29s(캐시 warm; cold probe 3.81s), bs=512 2.57s, update bs=4096 첫 train step 5.34s, bs=8192 0.53s(자동 dynamic shape 재사용).

| 대상 | bs | Eager(ms) | Compiled(ms) | Speedup | `max_abs_diff` logits / value | argmax mismatch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rollout forward (synced) | 256 | 6.145 | 5.020 | **1.224×** | 0.1068 / 0.00447 | 0 / 256 |
| Rollout forward (synced) | 512 | 9.185 | 7.811 | **1.176×** | 0.1633 / 0.00298 | 0 / 512 |
| Rollout forward dispatch-only | 256 | 5.884 | 4.940 | 1.191× | — | — |
| Rollout forward dispatch-only | 512 | 8.970 | 7.608 | 1.179× | — | — |
| PPO fwd+bwd | 4096 | 220.37 (fwd 79.67/bwd 140.69) | 202.87 (69.27/133.60) | **1.086×** (fwd 1.15×) | 0.1274 / — | — |
| PPO fwd+bwd | 8192 | 449.22 (158.50/290.72) | 405.76 (140.16/265.61) | **1.107×** (fwd 1.131×) | 0.3507 / — | — |

- **수치 주의**: compiled 경로는 **bit-exact가 아님**(bf16 autocast graph lowering 차이로 logits max diff 0.11–0.35, value diff <=0.0045; 샘플 batch argmax mismatch 0). canonical SLA/결정성(`max_logit_diff 0.0`) 및 결정 경계 flip 가능성 때문에 평가/승격 전에는 수치 검증이 필수.
- **MLX(`mx.compile`) 전환 판단**: 현재 cycle에서 PyTorch eager/MPS fwd+bwd가 **59–60%**, rollout forward **7.8%**, anchor+pre+post forward ~10.4%, Rust env step ~9.4%. `torch.compile`으로 obtainable ceiling은 update 1.09–1.11×, rollout 1.18–1.22× → cycle 전체 이론 이득 약 **7–9%**(GPU util 이미 88–90% 포화, rollout forward는 compiled도 dispatch 4.9–7.6ms로 여전히 host-bound). MLX 전면 전환은 모델/옵티마이저/체크포인트 호환·수치 재검증 비용 대비 이득이 작아 **현 시점 비추천**. 단기 개선은 ① warnings context manager 제거로 graph break 0(fullgraph) 후 compiled rollout/eval만 수치검증 하에 적용, ② PPO update 병목(65–66%)은 n_envs 512×64(+8.5%) 또는 epochs/compute 튜닝이 더 직접적.
