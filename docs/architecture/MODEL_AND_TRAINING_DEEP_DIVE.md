# Balatro FSD 모델 아키텍처·학습 파이프라인 Deep Dive (Read-Only 정적 감사)

- **감사 기준**: `main` `28b02f7` (2026-12-30), 정적 코드 감사 + 공개 아티팩트 텍스트/JSON 읽기 전용.
- **갱신 이력**: Updated for `main @ 1f1fedf` (`ACADEMIC-RIGOR-AUDIT` corrections applied: encoder fresh-init symmetry, AdamW weight decay exclusions, async PLR `set_fdr_priority`).
- **제약 준수**: 소스 코드/빌드/학습/MPS/GPU/`_native.abi3.so` 무접촉. 실행 중 `task-770`(Track 1 MPS, V42 Readout A/B Arm A)과 완전 분리. `torch`/`_native` import 및 프로세스 조작 없음.
- **범위**: 입력 Tokenizer(`v11_zero_drop_p2`) → 4L EntityTokenTransformer Backbone → Pooling/Readout/Heads → PPO Loss/Update/Optimizer/Curriculum.
- **표기**: 별도 언급이 없으면 `file:line`은 저장소 루트 기준 상대 경로. `[추론]`은 코드에서 직접 측정하지 않은 해석/가설이다.

### 기존 진단 교차 참조에 관한 명시

요청된 라벨 `L3-DEEP-DIAG`, `V42-TRANSFORMER-ARCH-AUDIT`, `V42-POOLING-DIAG`는 `docs/`, `artifacts/v41_run/`, `artifacts/v42_readout_ab/` 검색에서 **정확히 일치하는 산출물이 발견되지 않았다**. 따라서 해당 이름의 수치를 임의로 재인용하지 않았고, 동일 취지의 기존 진단 근거를 다음 위치에 교차 참조한다.

- V41 `seg6` 대표 표현 진단치와 L3[0] 붕괴 해석: `docs/archive/plans/V42_READOUT_AB_PILOT_PLAN.md:13-36` (layers E90 `[22,25,23,10]`, mean-pool `39`, final-CLS `9`, `cls_to_pool_ratio 0.4399`, `blind_shop_cos 0.9103`, `dormant 0.34%`), 실제 eval JSON: `artifacts/v41_run/main/eval_entity_token_v41_main_seg6_gold500.json:1357-1389`.
- V41/V42 후속 백로그(V42-R1/R2/R3): `docs/BACKLOG.md:114-141`.
- V41 학습/성능/전투 진단 요약: `artifacts/v41_run/V41_REPORT.md`.
- `L3 ffn_delta` 붕괴(`e90: 15->7`)는 `docs/BACKLOG.md:119,131`에만 언급되며, 현재 코드/`ReprHealthCollector`에 해당 텐서·지표 구현은 없다(§3.6 참조).

---

## 1. End-to-End 텐서 흐름 요약

현재 라이브 V42 Readout A/B는 `n_envs=256`, `rollout_steps=32768`(환경당 128 step), `minibatch_size=4096`(microbatch 동일), `n_epochs=4`, v11 layout, `pointer_v1`, `hl_gauss` 51-bin, dual privileged critic, `physics_summary_dim=64` 조건이다 (`artifacts/v42_readout_ab/direct_pool_replace/entity_token_v42_direct_pool_replace_seg1.log:37-43`; `scripts/run_v32a_converge.py:86-97`; `scripts/run_v42.py:146-200`).

```text
Rust 환경 상태 + physics hint
  │  encode_entity_tokens_into / encode_entity_tokens_json
  ▼
Token batch (B=n_envs=256; rollout N=32768 = 256×128)
  global_feats [B,252] f32
  group_feats  [B,1497] f32 → 10개 그룹 텐서로 split/reshape
    hand [B,16,8] · jokers [B,10,43] · consumables [B,4,1] · shop [B,8,44] · pack [B,5,48]
    boss [B,1,78] · hand_levels [B,1,84] · deck_summary [B,1,100] · vouchers [B,1,33] · tags [B,1,48]
  cat_ids [B,48,7] i64 · pad_mask [B,49] bool (True=padding) · truncation [10]
  + physics_summary [B,64] f32 + privileged(학습만) [B,32]
  │
  ▼ Token embedding (token_model.py:677-723,1767-1818)
  global_proj: Linear(252→256)+LN → [B,256]
  group_projs[g]: Linear(Dg→256)+LN → [B,slots_g,256] → concat [B,48,256]
  + type_embedding [B,48,256] + per-group pos_embedding [B,slots_g,256]
  + 7 catalog embeddings 합 [B,48,256]
  concat GLOBAL → seq [B,49,256]
  full_pad_mask [B,49] (index 0 GLOBAL은 항상 False/valid)
  │
  ▼ Backbone: 4 × Pre-LN TransformerEncoderLayer (d=256, h=4, head_dim=64, FFN=1024, GELU exact)
  L0..L2 tap 저장 [B,49,256] ×3 (pre-final-norm)
  L3 raw encoded [B,49,256] (post-layer, final-self.norm 이전; encoder.norm=None)
  │
  ▼ Readout (token_model.py:1591-1939)
  masked Mean+Max over token 1..48, per L0..L3 → 4×2×256 = 2048
  v41_cls_readout_ln(2048) → v41_cls_readout_proj(2048→256) → pooled [B,256]
  cls_out: legacy=L3[0]+pooled_add+ctx_fuse / replace=LN(pooled)+LN(ctx) / balance_gate=per-channel convex mix
  self.norm(256) → cls_out [B,256]
  optional post-readout query (L3-only KV): query_readout [B,256]
  head_in = concat(cls_out, query_readout) [B,512]  (concat mode)
  pol_head_in / val_head_in = concat(head_in, physics_summary) [B,576]
  │
  ▼ Heads
  pointer_v1 type logits [B,17] (+ split combat/shop)
  pointer entity logits [B,17,49] 또는 selected [B,49]
  pointer card target: 5-step autoregressive over 16 hand slots + stop → [B,17]/step, logp [B]
  SubsetScorerHead: play_scorer/disc_scorer → subset logits [B,M] (valid mask -1e9)
  Value: HL-Gauss logits [B,51] (pub/priv split heads) → value [B]=Σ softmax·centers
  p_win_calib_logit [B], p_win_logit [B], ante_pred [B], aux_survival_logits [B,2]
  │
  ▼ Rollout buffer (N=32768) → minibatch B_mb=4096 × 4 epochs × 8 MBs
  old_log_probs [N], values/value_pub [N], rewards/dones/truncated [N]
  GAE γ=0.996, λ=0.96 → returns/advantages [N]; advantage는 minibatch 내부에서 정규화
  policy surrogate + vf_coef×HL critict loss + entropy + subset entropy + 선택적 aux/p_win/ExIt
  │
  ▼ Backward / Grad clip(global L2 0.5) / AdamW step (5 param groups, fused on MPS/CUDA)
  │
  ▼ 매 cycle: eval_pre/staleness → PPO update → weight publish → 다음 rollout → 주기적 eval/checkpoint
```

- 토큰 입력 shape/버퍼 근거: `crates/balatro-core/src/token_encoder.rs:282-292,323-359,1495-1501`; `crates/balatro-py/src/json_api.rs:189-218`; `src/balatro_fsd/training/native_collector.py:399-408`; `src/balatro_fsd/training/policy_math.py:841-874`.
- 모델 전방향 및 출력 key: `src/balatro_fsd/training/token_model.py:1767-1939,2654-3116`.
- PPO rollout/업데이트 shape·loss: `src/balatro_fsd/training/ppo_trainer.py:2228-2273,2608-2661,2814-3184`.

---

## 2. SUB-ARCH-1 — 입력 & Tokenizer (`v11_zero_drop_p2`)

### 2.1 버전별 레이아웃

| obs_version | GLOBAL dim | GROUP_FLAT dim | 그룹 dims `[hand,jokers,cons,shop,pack,boss,hand_levels,deck_summary,vouchers,tags]` | 근거 |
|---|---:|---:|---|---|
| v7 | 186 | 666 | `[8,11,1,12,11,64,60,68,33,48]` | `crates/balatro-core/src/token_encoder.rs:56-63`; `src/balatro_fsd/training/obs_versions.py:103-114` |
| v8_physics | 190 | 825 | `[8,15,1,16,15,75,84,100,33,48]` | `token_encoder.rs:86-91`; `obs_versions.py:115-126` |
| v9_all_deck | 211 | 825 | v8과 동일 | `token_encoder.rs:96-115`; `obs_versions.py:148,269-275` |
| v10_zero_drop | 211 | 1497 | `[8,43,1,44,48,78,84,100,33,48]` | `token_encoder.rs:120-138`; `obs_versions.py:129-138` |
| **v11_zero_drop_p2** | **252** | **1497** | **v10과 동일** | `token_encoder.rs:143-189,1558-1559`; `obs_versions.py:150-200,238-240` |

- `v11`은 v10 대비 GLOBAL에만 41열 추가: 라운드/사용량 7 스칼라 + `last_tarot_planet` 34-way one-hot (`token_encoder.rs:143-189,1244-1275`; `obs_versions.py:150-200`).
- 활성 Rust enum은 `V7/V8Physics/V9AllDeck/V10ZeroDrop/V11ZeroDropP2`만 허용 (`token_encoder.rs:197-220`). 레거시 v1~v6 체크포인트 호환은 모델 config/`slice_token_inputs_for_model`에서 별도 처리 (`token_model.py:3138-3143`; `policy_math.py:788-838`).

### 2.2 시퀀스 토큰/슬롯 순서 (총 49 토큰)

**별도의 학습 가능한 CLS 토큰은 없다.** index `0`의 GLOBAL 토큰이 CLS/readout anchor 역할을 하며 항상 unmasked다 (`token_encoder.rs:327,1327,1495-1501`; `token_model.py:1819-1822`).

| Index | 그룹 | 슬롯 수 | 토큰당 dim | 그룹 flat 범위 | 비고 |
|---:|---|---:|---:|---|---|
| 0 | GLOBAL | 1 | 252 | — | readout anchor, 항상 valid |
| 1..16 | hand | 16 | 8 | 0..128 | `snapshot.hand` 순서 |
| 17..26 | jokers | 10 | 43 | 128..558 | |
| 27..30 | consumables | 4 | 1 | 558..562 | |
| 31..38 | shop | 8 | 44 | 562..914 | `shop_items → shop_vouchers → shop_boosters` 순 |
| 39..43 | pack | 5 | 48 | 914..1154 | |
| 44 | boss | 1 | 78 | 1154..1232 | singleton, 항상 emit |
| 45 | hand_levels | 1 | 84 | 1232..1316 | singleton, 항상 emit |
| 46 | deck_summary | 1 | 100 | 1316..1416 | singleton, 항상 emit |
| 47 | vouchers | 1 | 33 | 1416..1449 | `has_any`일 때만 emit |
| 48 | tags | 1 | 48 | 1449..1497 | `has_any`일 때만 emit |

- `GROUP_MAX_SLOTS=[16,10,4,8,5,1,1,1,1,1]`, `GROUP_FLAT_OFFSETS_V11=[0,128,558,562,914,1154,1232,1316,1416,1449,1497]` (`token_encoder.rs:50,124-138,188`; Python parity `obs_versions.py:70-78,221-240`).
- pointer 메타의 절대 토큰 offset도 동일: hand 1..16, jokers 17..26, consumables 27..30, shop 31..38, pack 39..43, context 44..48 (`crates/balatro-core/src/pointer.rs:55-67`; 모델 검증 `token_model.py:1408-1438`).
- `vouchers`/`tags`는 소스가 비어 있으면 push되지 않아 pad_mask가 `True`로 남는다 (`token_encoder.rs:1480-1493`; `token_encoder.py:1530-1552`).

### 2.3 GLOBAL 252차원 구성과 정규화

- 공통 primitives (`token_encoder.rs:363-396`; Python parity `token_encoder.py:725-762`): `clamp_finite`, `clamp01`, `log_scale(x,s)=ln(1+max(x,0))/s`, `abs_log_scale(x)=ln(1+max(x,0))/16`, `log_ratio_norm(a,b)=clamp(ln(1+a)-ln(1+b),-10,10)/5`.
- 주요 블록:

| Index | 내용/수식 | 근거 |
|---|---|---|
| 0..5 | phase one-hot `[BlindSelect, SelectingHand, RoundEval, Shop, PackOpening, GameOver]` | `crates/balatro-core/src/encoder.rs:166-175,234` |
| 6..15 | `min(1.5, ante/8)`, `min(1.5, round/24)`, `stake/8`, `clamp(dollars/25,-0.5,2)`, `hands_left/6`, `discards_left/6`, `min(2, chips/blind_chips)`, `log_scale(blind_chips,16)`, `len(jokers)/limit`, `deck_rem/deck_tot` | `encoder.rs:248-261` |
| 16..48 | 12 hand `chips*mult` log-scaled, 9 hand level/8, suit/face/ace/enhance/steel/glass/edition/seal/xmult counts | `encoder.rs:264-297` |
| 49..112 | boss active/upcoming 28, flags, 32 voucher multi-hot, blind-tag 2 preview | `encoder.rs:300-334` |
| 114..176 | reroll/interest/limits/played counts, remaining deck rank/suit, held-tag flags, `last_tarot_planet is Some` presence | `encoder.rs:335-423` |
| 177..180 | solver hints: expected score `ln1p/16`, `clears_blind`, best-score ratio, availability | `encoder.rs:428-442` |
| 181..185 | stake modifiers (no small blind reward, `clamp(stake_scaling/3,0,1)`, eternals/perishables/rentals flags) | `token_encoder.rs:1341-1354` |
| 186..189 | v8: joker/cons free, interest progression, spendable mod 5 | `token_encoder.rs:1206-1222` |
| 190..210 | v9: 15 deck one-hot, no-interest, ante scaling, money/hand/discard, spectral rate, plasma flag | `token_encoder.rs:1226-1240` |
| 211..217 | v11: `clamp(round_hands/8,0,2)`, `clamp(round_discards/6,0,2)`, `clamp(log_scale(round_cash_out,4),0,3)`, tarot/planet/spectral/all usage log-scaled | `token_encoder.rs:1257-1263` |
| 218..251 | v11: 22 tarot + 12 planet canonical one-hot | `token_encoder.rs:1264-1272`; keys `145-183` |

### 2.4 그룹 피처 요약 (정확한 차원·수식)

| 그룹(dim) | 핵심 피처/정규화 | Catalog `[item,subtype,rank,suit,edition,enhancement,seal]` | 근거 |
|---|---|---|---|
| hand (8) | rank/14, suit 4 flag, base_chips/50, debuffed, forced_selection | `[0, 7(playing), rank, suit, edition, enh, seal]`; stone는 rank/suit 0 | `token_encoder.rs:551-578` |
| jokers (43) | base 15: chips/100, mult/30, xmult `log_scale/2`, scaling, sell_cost/15, debuff/eternal/perishable/rental, perish_tally, physics delta 3, dead slot 14=0; appended 28 ability feats (`mult, h_mult, h_x_mult, dollars, ...`) | `[item,1,0,0,edition,0,0]` | `token_encoder.rs:594-687` |
| consumables (1) | `sell_cost/10 clamp[0,1]` | `[item, subtype(set/key default 2),0,0,0,0,0]` (edition 미포함) | `token_encoder.rs:689-701`; `docs/ZERO_DROP_CONTRACT_NOTES.md:212-222` |
| shop (44) | 16 base(cost/15, joker-gated vals, voucher/booster flag, stickers, deltas, interest_loss) + 28 joker ability | `[item,subtype,0,0,edition,0,0]` | `token_encoder.rs:703-769` |
| pack (48) | 15 base(playing rank/suit/chips, nonplaying flag, joker stickers, deltas, dead 14) + 5 joker func + 28 ability | playing이면 item=0·rank/suit/enh/seal 유지, joker면 `[item,1,...]` | `token_encoder.rs:771-850` |
| boss (78) | active 28 + upcoming 28 + flags, `abs_log_scale` best chips/mult, lethal, ratios, boss target ratios, ante rem, orbital hand small/big/boss | zero cats | `token_encoder.rs:879-972` |
| hand_levels (84) | 12 hands×4(level, log chips×mult, played, round flag), most_played 12 one-hot, 12×2 chips/mult abs log | zero cats | `token_encoder.rs:974-1004` |
| deck_summary (100) | full/remaining suit·rank counts, enhancements/seals/editions, suit shape(dominant, frac-0.25, max/min/spread/entropy), discard EV/upgrade prob, boss score ratio, dead 44..47 | zero cats | `token_encoder.rs:1006-1161` |
| vouchers (33) | 32 voucher multi-hot + `min(2,count/8)` | zero cats | `token_encoder.rs:1163-1179` |
| tags (48) | held 24 + blind_tags 24 (duplicates collapse to 1.0; F16 known gap) | zero cats | `token_encoder.rs:1181-1204`; `docs/archive/plans/V42_V12_SPEC.md:64-66` |

- subtype enum: `0 none,1 joker,2 tarot,3 planet,4 spectral,5 voucher,6 booster,7 playing card` (`token_encoder.rs:294-301`; `token_encoder.py:221-228`).
- `item_id` registry: 150 jokers + 52 consumables + 32 vouchers + 33 boosters = 267 keys → id 1..267, unknown 0 (`token_encoder.rs:481-483`; `vocab.rs:13-164,166-219,221-254,256-290,350-369`). Playing card는 item_id 0.

### 2.5 ID 임베딩·타입/위치 임베딩

| 항목 | 구조/스케일 | 근거 |
|---|---|---|
| `NUM_CAT_FIELDS=7` | 필드 순서 `item_id, subtype, rank, suit, edition, enhancement, seal` | `token_encoder.rs:282-292`; `token_encoder.py:201-219` |
| vocab | `[320, 8, 15, 5, 5, 10, 5]` (합 368); `item_id`는 Python에서 `max(320, max_id+1)` 동적 산출 | `token_encoder.rs:292`; `token_encoder.py:211-219` |
| padding/OOV | 모든 테이블 `padding_idx=0`, **OOV 별도 인덱스 없음**; 0=unknown/none/pad 공유, row 0 zero 고정 | `token_model.py:708-714` |
| GLOBAL proj | `Sequential(Linear(252,256), LayerNorm(256))` | `token_model.py:677-685` |
| 그룹 proj | 그룹별 독립 `Sequential(Linear(Dg,256), LayerNorm(256))` 10개 | `token_model.py:686-693` |
| type embedding | `nn.Embedding(11,256)` (0=GLOBAL, 그룹 gi+1). 명시 init 없음 → PyTorch 기본 `N(0,1)` | `token_model.py:694-695` |
| position embedding | 그룹별 독립 `Embedding(max_slots,256)`, `normal_(0,0.02)`; GLOBAL은 위치 임베딩 없음; 절대 49-position 테이블 아님 | `token_model.py:696-704` |
| catalog embeddings | 7개 테이블 모두 `d_model=256`, 7벡터 단순 합산 후 시퀀스에 직접 가산 | `token_model.py:708-714,1525-1532` |
| 최종 조립 | GLOBAL=proj+type[0]; 그룹=proj+type[gi+1]+pos[group]+cat_sum; no norm/scale/dropout after add | `token_model.py:1767-1818` |

### 2.6 Padding mask·truncation(F5)·Rust→Python 전달

- **mask 규약**: `pad_mask=True`가 padding/empty, `False`가 valid. Rust `u8` 0/1 → PyO3 bool → NumPy bool view (`token_encoder.rs:312-332,1495-1501`; `crates/balatro-py/src/json_api.rs:215-217`; `policy_math.py:872-873`). 모델은 `full_pad_mask = [False, pad_mask[:,1:]]`로 index 0을 항상 valid로 강제 (`token_model.py:1819-1822`).
- **truncation/F5**: `push_row`가 cap 초과 행을 삭제하고 `truncation[group]`만 증가 (`token_encoder.rs:852-877`). shop은 `items → vouchers → boosters` 순이라 items가 cap 8을 채우면 vouchers/boosters가 먼저 잘린다 (`token_encoder.rs:1440-1448,1598-1677`; `docs/archive/plans/V42_PHASE1_MULTIDECK_PLR_IMPL.md:54-64`). 잘린 entity는 토큰/포인터 비트 모두에서 사라지고, 누적 카운터만 telemetry로 제공된다 (`native_collector.py:1504-1537`; `ppo_trainer.py:7186-7216`). v11은 F5 미해결 상태다 (`tests/unit/test_zero_drop_sensitivity.py:90-96`; `docs/BACKLOG.md:104`).
- 초기 reset 시 truncation은 `aggregate_outcomes`가 step outcome만 합산하므로 누적 totals에서 누락될 수 있다 `[추론]` (`crates/balatro-infer/src/hybrid_env/single.rs:959-985,1485-1504`; `vec_pool.rs:523-562`).

---

## 3. SUB-ARCH-2 — Transformer Backbone (`encoder.layers[0..3]`)

### 3.1 구조·기본값

| 항목 | 값 | 근거 |
|---|---:|---|
| Encoder layers | **4** | `src/balatro_fsd/cli_presets.py:118`; `ppo_trainer.py:4946` |
| `d_model` / `nhead` / `head_dim` | 256 / 4 / 64 | `token_model.py:543-544,601-607` |
| FFN hidden | 1024 | `token_model.py:546,3148` |
| Activation | **GELU exact** (`F.gelu`, `approximate='none'`, erf 기반) | `token_model.py:739`; PyTorch `transformer.py:1204-1210` |
| GLU / gated FFN | 없음 (`linear1→GELU→linear2`) | `token_model.py:734-742` |
| Bias | attention/FFN Linear, LayerNorm 모두 bias=True | PyTorch `transformer.py:745-778` |
| Norm | **Pre-LN**, LayerNorm `eps=1e-5`, affine; `self.norm` 최종 1개, `encoder.norm=None` | `token_model.py:741-748`; PyTorch `transformer.py:752,775-776` |
| QK-Norm / RMSNorm / residual scaling | **전부 없음** | `token_model.py:734-792` |
| Dropout | attention/FFN/residual 모두 0.0 | `token_model.py:547,738,776` |
| Attention 방향 | non-causal, **fully bidirectional** | `token_model.py:1844-1855`; PyTorch `transformer.py:799-805` |

### 3.2 Forward 수식 (layer별 동일)

```text
a   = LN1(x)                                         # [B,49,256]
QKV = a · W_in^T + b_in                              # W_in = [768,256]
Q_h,K_h,V_h = split(QKV)                             # [B,4,49,64]
S_h = Q_h K_h^T / sqrt(64) + M_ctx + M_pad            # M_pad bool→-inf, M_ctx=-1e4 if enabled
A_h = softmax(S_h, dim=-1)                           # dropout=0
x1  = x + (concat_h(A_h V_h)) · W_O^T + b_O
v   = linear2(GELU(linear1(LN2(x1))))
x2  = x1 + v
```

- `M_pad`: `full_pad_mask`는 layer에 전달되어 bool이 `-inf` additive mask로 canonicalize됨 (`token_model.py:1843-1855`; PyTorch `functional.py:6743-6769`).
- `M_ctx`: context token 위치 `[44..48]`의 key column을 모든 query row에서 `-1e4`로 차단하는 float mask이며, `context_key_visible=False`일 때만 적용된다 (`token_model.py:1544-1556,1823-1825`).
- **v8 이상 기본값은 `context_key_visible=True`** (`is_v8 = version != v7`, `context_key_visible = is_v8 if None`), 따라서 v11 현재 경로는 context key 차단이 꺼져 있고 context 토큰이 일반 attention key로 참여한다 (`token_model.py:600,674-676,3160`; `ppo_trainer.py:4983,5000`). 이는 “context tokens are readout queries whose keys are blocked”라는 class docstring (`token_model.py:535-538`)과 반대다.
- 모든 layer는 동일한 `full_pad_mask`를 재사용하며 layer별 mask 변형/decay는 없다 (`token_model.py:1843-1866`). GLOBAL(index 0)이 항상 valid key라 all-masked softmax NaN은 구조적으로 불가 (`token_model.py:1819-1822`).
- L0..L2 tap과 L3 final state는 모두 **pre-`self.norm`** 상태로 저장된다 (`token_model.py:1843-1871,1929`). `self.norm`은 `cls_out`에만 적용되고 raw `encoded`와 `hand_out`에는 적용되지 않는다.

### 3.3 초기화·레이어 독립성

| 모듈 | 초기화 | 근거 |
|---|---|---|
| Attention `in_proj_weight` | Xavier uniform, bias 0 | PyTorch `activation.py:1236-1245` |
| Attention `out_proj.weight` | Linear default Kaiming uniform, bias 0 | `activation.py:1222-1224,1246` |
| `linear1` (256→1024) | Kaiming uniform(default); bias `±1/sqrt(256)` | PyTorch `linear.py:117-128` |
| `linear2` (1024→256) | Kaiming uniform; bias `±1/sqrt(1024)` | 동일 |
| LayerNorm weight/bias | 1 / 0 | PyTorch `normalization.py:221-225` |
| 출력 head `out` 등 | 일부 orthogonal(gain 0.01) 사용(encoder 아님) | `token_model.py:297-308,945-968` |

**정정 (`main @ 1f1fedf`, `ACADEMIC-RIGOR-AUDIT`)**: `nn.TransformerEncoder`는 생성 시 하나의 layer template을 `copy.deepcopy`로 복제하지만 (`PyTorch transformer.py:332-334,365,1199-1201`), `token_model.py:748-761`이 직후 각 layer에 `_reset_parameters()` / `reset_parameters()`를 명시적으로 호출한다. 따라서 fresh `encoder.layers[0..3]`는 **서로 독립적으로 초기화**되며(동일한 deepcopy clone이 아님), 초기 layer symmetry 문제는 존재하지 않는다.

### 3.4 파라미터 수 (state_dict 기준 산술)

| Block (`encoder.layers.i.` prefix) | Shape | Params |
|---|---|---:|
| `self_attn.in_proj_weight` (Q/K/V packed) | `[768,256]` | 196,608 |
| `self_attn.in_proj_bias` | `[768]` | 768 |
| `self_attn.out_proj.weight/bias` | `[256,256]` / `[256]` | 65,792 |
| `linear1.weight/bias` | `[1024,256]` / `[1024]` | 263,168 |
| `linear2.weight/bias` | `[256,1024]` / `[256]` | 262,400 |
| `norm1.weight/bias`, `norm2.weight/bias` | `[256]` ×4 | 1,024 |
| **layer당 합계** | | **789,760** |
| **4 layer 합계** | | **3,159,040** |

- 입력/임베딩 서브시스템: global proj 65,280 + group projs 132,096 + type emb 2,816 + pos emb 12,288 + catalog emb `368×256=94,208` = **306,688** (`token_model.py:677-714,1515-1532`).
- **V42 backbone optimizer group**(`g3`) = encoder 3,159,040 + input 306,688 = **3,465,728** (110 tensors). V41 new-feature adapter 34,048은 별도 adapter group 소속 (`ppo_trainer.py:210-224,433-447`; live log `...seg1.log:42`).
- V41 adapter group(`g2`) = `v41_cls_readout_ln` 4,096 + `v41_cls_readout_proj` 524,544 + `new_feat_*` 34,048 = **562,688** (9 tensors; balance_gate면 `v42_readout_gate` +256).
- Readout/context/post-query 군(`g0`와 일부) = 855,552(base) + v41 readout LN/proj 528,640 = 1,384,192; mean/l2 skip 포함 시 1,909,504. Heads/Subset/Physics skip은 별도 그대로 존재한다. 전체 모델 단일 총합은 state_dict를 열지 않아 미산출.

### 3.5 L3 `ffn_delta` 붕괴와 관련된 코드 사실 vs 가설

- **코드 사실**:
  1. L0..L3은 완전히 동일한 구조/초기화/norm·activation이며 QK-Norm, residual scaling, LayerScale, depth init, layer-wise LR이 없다 (`token_model.py:734-748`; `ppo_trainer.py:217-224,433-447`).
  2. Pre-LN residual stream은 branch 출력을 무스케일로 계속 더하며, final `self.norm`은 `cls_out`에만 적용된다.
  3. `layer_e90`는 layer 출력의 **token index 0(CLS/GLOBAL)만** hook하여 SVD effective rank를 계산한 값이다 (`src/balatro_fsd/diagnostics/repr_health.py:556-565,782-795,457-510`). V41 `[22,25,23,10]`은 전체 토큰이나 FFN delta의 rank가 아니다.
  4. `ReprHealthCollector`는 FFN activation의 `dormant_pct`만 측정하며, `ffn_delta` norm/rank/E90 지표는 코드에 없다 (`repr_health.py:567-577,712-730,796-810`). `docs/BACKLOG.md:119,131`의 `ffn_delta e90 15→7`은 현재 저장소에서 재현 불가한 외부/이전 진단 인용이다.
  5. V41 `use_v41_cls_readout` + `init_std=0.0`은 additive readout projection을 zero-init했고, `L3[0]`이 readout anchor로 지배했다 (`token_model.py:1349-1369,1918-1929`; `docs/archive/plans/V42_READOUT_AB_PILOT_PLAN.md:30-36`). V42 `replace`는 `L3[0]`을 main readout에서 제거하지만, L3 non-CLS 토큰은 여전히 pooled mean/max와 post-readout query KV로 들어간다 (`token_model.py:1600-1601,1662-1673`).
- **가설 `[추론]`**: Pre-LN 4L + residual norm 성장 + readout/head 공동 적응 + L3 전용 보호 부재가 L3 표현 붕괴를 촉진할 수 있다. 다만 현재 telemetry(residual norm, FFN delta rank, all-token E90)가 없어 인과는 미확정이다.

### 3.6 Dropout/정밀도/MPS 경로

- 모델 내부 `dropout=0.0`; stochastic depth/grad checkpoint/`torch.compile` 없음 (`token_model.py:547,734-792`).
- `use_bf16_autocast` fresh default True (`ppo_trainer.py:4994`), 내부 autocast branch는 `mps`/bf16 CUDA에서 동작하고 layer loop 후 tap/encoded를 `.float()` (`token_model.py:1827-1859`). 단 PPO training은 `model.use_bf16_autocast=False`로 강제 (`ppo_trainer.py:5829-5830`)하고 minibatch outer `torch.amp.autocast`를 사용 (`ppo_trainer.py:2743-2748`).
- eval은 `use_bf16_autocast=False`, `.eval()`, fp32 (`scripts/eval_token_transformer.py:166-181`).
- MPS는 PyTorch Fast Transformer path 미지원(generic path)이고 `SDPA` generic kernel 사용 (`PyTorch transformer.py:896-910`; `activation.py:1416-1420`), `fused=True` AdamW on MPS/CUDA (`ppo_trainer.py:419`).
- **BF16 pooling 비대칭 `[추론/코드 사실]`**: outer autocast 경로에서는 `encoded`/taps가 bf16으로 유지되어 `_compute_v41_cls_readout`의 mean/max pooling이 bf16에서 수행될 수 있다(내부 autocast의 `.float()` 변환 경로와 다름) (`token_model.py:1635-1677,1856-1871`; live `amp_bf16=True` log `...seg1.log:38`).

---

## 4. SUB-ARCH-3 — Pooling, Readout & Output Heads

### 4.1 Readout 분기 전체 인벤토리

| 분기/플래그 | 정확한 구성 (`self.norm` 이전) | LN 순서 | state_dict 추가 key | 근거 |
|---|---|---|---|---|
| **legacy pure** (`v42_readout_mode=legacy`, `use_v41_cls_readout=False`) | `cls_out = L3[0] + ctx_fuse_res` | `ctx_fuse` zero Linear → `self.norm` | base keys | `token_model.py:718-723,1877-1891,1918-1929` |
| **v41 additive** (`use_v41_cls_readout=True`, mode=legacy) | `L3[0] + ctx_fuse_res + pooled_proj(v41_ln(concat_mean_max_L0..L3))` | `v41_ln(2048)` → Linear(2048→256) → residual add → `self.norm` | `v41_cls_readout_ln/proj` | `token_model.py:1635-1677,1918-1929` |
| **V42 `replace`** (alias `direct_pool_replace`) | `LN(pooled_out) + LN(ctx_fuse_res)` (`L3[0]` main readout 제외); mode≠legacy이면 `use_v41_cls_readout` 자동 ON | 각 tap mean/max `F.layer_norm(256)` → `v41_ln(2048)` → Linear → `F.layer_norm(256)` pooled → `F.layer_norm(256)` ctx 후 add → `self.norm` | 기존 v41 keys, gate 없음 | `token_model.py:1317-1384,1892-1902` |
| **V42 `balance_gate`** | `g=sigmoid(v42_readout_gate)`; `cls_out=(1-g)·LN(L3[0]+ctx) + g·LN(pooled_out)` | 각 branch LN + pooled branch LN들 → convex mix → `self.norm` | `+ v42_readout_gate [256]` (`init=-2.0`, g≈0.119) | `token_model.py:1354-1384,1903-1917` |
| **`context_fuse`** | context outputs `encoded[:, ctx_idx]`를 valid mask 후 `Linear(1280→256)` | 없음 (`ctx_fuse_res` 자체는 Linear만) | `context_fuse.{w,b}` zero-init | `token_model.py:718-732,1876-1891` |
| **`use_post_readout_queries`** | KV=`encoded[:,1:]`(48 토큰, context 포함), Q=`readout_queries[4,256]`; key pad mask=`full_pad_mask[:,1:]`; attention→`readout_norm`→`readout_proj` | `readout_norm` LN(256) | `readout_queries`, `readout_attn`, `readout_norm`, `readout_proj` | `token_model.py:749-793,1591-1633` |
| └ `readout_fuse_mode="add"` | `cls_out += query_readout` | 위와 동일 | `readout_proj` zero-init | `token_model.py:783-788,1699-1707` |
| └ `readout_fuse_mode="concat"` (현재 V41/V42) | `head_in = concat(cls_out, query_readout)` width 512 | 동일 | 동일 | `token_model.py:756-764,853-858,1703-1704` |
| **mean/L2/phase readout skip** | `pol_base += pol_skip(LN(mask-mean(tokens)))`, `val_base += val_skip(...)`; L2는 `l2_encoded[:,1:]`; phase adapter는 combat/shop 분기 | 각 pool LN(256), phase는 LN concat(512) | `mean_pool_*`, `l2_pool_*`, `phase_readout_*` | `token_model.py:1189-1248,2661-2723` |
| **physics skip concat** | `pol_head_in/val_head_in = concat(base[512], ps[64])` → 576; `ps`는 nan_to_num→clamp[-10,10] fp32→dtype | 없음 | perskip Linear/MLP keys | `token_model.py:2724-2758` |

### 4.2 Masked Mean+Max Pooling 정확성

- `token_valid = ~full_pad_mask[:, 1:]` → **GLOBAL index 0 제외, 48개 entity+context 토큰 대상** (`token_model.py:1649`). 따라서 `boss/hand_levels/deck_summary`와 non-empty `vouchers/tags` context 토큰이 pool에 포함된다.
- 공식 (`token_model.py:1658-1677`):
  - `mean = Σ(ent·valid_f) / clamp(Σvalid, min=1.0)` — 분모는 시퀀스 길이가 아닌 valid 토큰 수.
  - `max = amax(masked_fill(~valid, -1e9))` — `-inf`가 아니라 유한 `-1e9`; valid row가 없으면 명시적으로 `0.0` (`token_model.py:1665-1668`). 따라서 NaN은 없지만 `-1e9` fill은 all-masked가 아닌 경우에도 극단값(< -1e9)에서만 미세 leak 가능.
  - `normalize_branches = (v42_readout_mode != "legacy")` → **replace/balance_gate만** 각 level mean/max에 `F.layer_norm(256)`을 추가 (`token_model.py:1669-1671,1892`). Legacy V41은 이 branch LN이 없다.
  - tap level 수: `tap_indices = range(min(3, num_layers-1))` → 4L이면 L0/L1/L2 + final L3 = 4 레벨 → `4×2×256=2048` → `v41_cls_readout_ln` → `Linear(2048→256)` (`token_model.py:1337-1348`).
- **주의**: `v41_taps` L0..L2는 pre-final-norm, `encoded` L3는 final norm 없이도 layer stack 출력이며, V42 replace/balance_gate에서는 branch LN으로 scale을 정규화한다. V41 additive는 정규화 없이 서로 다른 scale의 tap을 concat한다 (`token_model.py:1843-1851,1892`).

### 4.3 Policy Head 구조 (`pointer_v1` + `SubsetScorerHead`)

- macro action space 36종 (`NUM_MACRO_ACTIONS=36`, `RerollBoss=33`) (`src/balatro_fsd/training/vocab.py:5-7`; `encoder.py:471-535`). `pointer_v1` type logits `[B,17]` (`POINTER_NUM_ACTION_TYPES=17`) (`token_model.py:54,891-914`).
- `phase_multi`(legacy)는 blind/combat/shop/pack/action_net 각 `Linear(256,36)`; `single`은 `Linear(256,36)`; `pointer_v1`은 `pointer_type_head`(또는 split `pointer_type_head_combat/shop`) `Linear(512,17)` + optional `pointer_type_skip_{combat,shop}` `Linear(64,17,bias=False)` + nonlinear `PhysicsSkipResidualMLP(in=64,out=17,h=128,ctx=256)` (`token_model.py:886-965,1124-1180,1941-2012`).
- split 기준: `is_combat = global_feats[:,1] > 0.5` (= SelectingHand phase one-hot) `token_model.py:1957-1999`.
- entity pointer/dense `[B,17,49]`: `q_{b,t}=query(cat([cls_out_b, type_emb_t]))`, `k_i=key(encoded[:,:49])`, logit=`q·k / sqrt(256)` (scale `d_model^-0.5`) (`token_model.py:955-958,2793-2843`). sparse training path는 active action type 8종 `(5,6,7,8,11,13,14,15)`만 `pointer_entity_selected_logits [B,49]`를 계산하고 inactive row는 `-1e9` (`policy_math.py:57,596-655`; `token_model.py:2763-2821`).
- card target: 5-step autoregressive over 16 hand slots + stop index 16, `hand_key`/`stop_key`/step embedding/prev summary, allowed/forced bitmasks, invalid `-1e9` (`token_model.py:2110-2613`).
- 마스킹 위치: **model.forward는 `action_type_mask`를 `del`하고 raw logits만 반환**한다 (`token_model.py:2628,2844-2845`). 실제 `-1e9` masking과 fp32 `log_softmax`는 caller의 `masked_distribution`/policy_math에서 적용 (`policy_math.py:883-900`; `ppo_trainer.py:2816,3808,4106`). entity는 model 내부 `masked_fill(~em,-1e9)` + policy_math 재마스킹 (`token_model.py:2840-2843`; `policy_math.py:596-655`).
- `SubsetScorerHead(d=256,h=64,feat=10)`: play/disc 독립 인스턴스; valid slot mask에 대해 `pool_sum + ctx + phys_proj(30d) → LN → FFN 64 → GELU → out`로 `[B,M]` logits 산출, invalid `-1e9`; play에는 `play_score_prior`가 log-ratio score에 곱해짐 (`token_model.py:261-476,1456-1461`). subset logits는 `cls_out`만 사용하고 query_readout/physics skip/skip adapter는 입력되지 않는다 (`token_model.py:3015,3103-3110`).
- **all-false action mask edge `[추론]`**: `masked_distribution`은 `masked_fill(~mask, -1e9)` 후 `log_softmax`만 수행하므로 모두 False면 균등분포가 된다 (`policy_math.py:883-900`). legacy encoder에는 fallback이 있지만 (`encoder.py:221-228`) model/policy_math 자체에는 fail-closed guard가 없다.

### 4.4 Value / Calibration / Auxiliary Heads

| Head / 경로 | 출력/구조 | 활성/기본 | 근거 |
|---|---|---|---|
| `value_head` scalar mode | `Linear(256,1)` → `value [B]` | `critic_mode="scalar"` | `token_model.py:970-974,1015-1043,3011` |
| `value_head_{combat,shop}` HL-Gauss | split linear `Linear(512,51)` (+ skip 64→51); `value_logits [B,51]`; `value = Σ softmax(logits.float())·centers.float()`; support `[vmin,vmax]` default `[0,1]`, live fighting-spirit `[-0.1,1.0]`, bins 51, sigma_ratio 0.75 | live `hl_gauss` | `token_model.py:975-1043,2867-2918,2990-3011`; `cli_presets.py:108-115` |
| HL-Gauss target | bin edges linspace, `σ=0.75·Δ`, CDF erf 차분, clamp≥0, row normalize | loss `-Σ q log_softmax(logits.float())` | `policy_math.py:2080-2148`; `ppo_trainer.py:2262-2273` |
| dual privileged critic | public heads + private heads(`value_head_priv_*`, `value_priv_skip_*`, `value_priv_extra_*`); `priv_in=cat([value_in.detach(), priv])`; inference `privileged=None` → public path | live dual true | `token_model.py:1065-1123,2920-3001` |
| `p_win_calib_head` | `LN(576)→Linear(576,128)→GELU→Linear(128,1)`; `p_win_calib_logit/p_win_prob`; trunk grad scale `p_win_trunk_grad_scale` via detach trick; last W/b zero-init | V41 `p_win_coef=1.0`; **V42 arm command는 flag 미전달로 loss OFF**, head는 checkpoint config에 따라 존재 가능 | `token_model.py:1386-1396,3020-3030`; `ppo_trainer.py:2397-2402,3105-3184` |
| `p_win_head` / `ante_head` | `Linear(256,1)` → `p_win_logit`, `ante_pred` | always created (aux block) | `token_model.py:1044-1045,2864-2866,3042-3043` |
| `aux_survival_head` | `Linear(256,2)` → `aux_survival_logits [B,2]`; init N(0,0.01)/0 | V41 `0.08`; V42 flag 미전달로 OFF | `token_model.py:1182-1187,3044-3045`; `ppo_trainer.py:3088-3104` |
| `critic_mlp` | `PrivilegedCriticMLP`: base 256→1 + residual MLP(288→256→256→1) | `use_privileged_critic` only (V41/V42 OFF) | `token_model.py:227-258,2851-2863` |

- HL-Gauss target support는 `physical_return_value_support(loss_terminal_score_coef, v_max=1.0)`와 정합: standard `loss_terminal_score_coef=0.01` → `v_min=-0.1` (`policy_math.py:2036-2076`; `cli_presets.py:108-113`).
- value loss는 dual 모드에서 `L_HL_priv + L_HL_pub`의 **합**이며 `vf_coef=0.5`; HL-Gauss에서는 value clipping 미사용 (`ppo_trainer.py:2873-2915`; `train_token_ppo.py:980-986`).

### 4.5 공유 병목 vs 독립 경로

- **공유**: encoder trunk + input embedding + final `self.norm` + `v41_cls_readout_ln/proj`(2048→256) + `head_in`(base 512 + physics skip 64)는 policy macro/value/aux가 공유한다. `detach_value_trunk` default False → value/aux/pwin gradient가 actor 표현으로 직접 역전파 (`token_model.py:659,2654-2658,2864-2866`).
- **독립/분기**: pointer type heads와 value heads는 서로 다른 Linear; mean/L2/phase readout skip은 policy/value별 가중치; private critic은 `value_in.detach()`로 분리; `p_win_calib_head`는 별도 MLP지만 `val_head_in`(512+64)을 입력받고 custom grad scale을 공유 trunk에 적용 (`token_model.py:2920-3001,3020-3028`).
- **공유 병목 hotspot**:
  1. `cls_out`이 pointer entity query, SubsetScorer, `p_win_head`/`ante_head`/`aux_survival_head`의 유일 입력이자 `head_in` concat의 절반이다 (`token_model.py:2657-2658,2799,2864-2866,3015-3045`).
  2. `v41_cls_readout_proj(2048→256)`은 policy/value calibration 모두의 공통 readout projection이다. V42-R3의 `pol_readout_proj`/`val_readout_proj` 분리는 **미구현**이다 (`docs/BACKLOG.md:137-141`; 저장소 grep 0건).
  3. `readout_fuse_mode="concat"`에서는 `query_readout`이 L3-only KV로 계산되지만 policy/value macro head에만 concat되고, pointer entity/subset/aux는 `cls_out`만 본다. 따라서 같은 backbone 안에서도 head별로 보는 readout 표현이 비대칭이다 (`token_model.py:1591-1604,1703-1704,2799,3105-3110`).

### 4.6 Readout/Head 파라미터 산술 (V41/V42 활성 config)

| 군 | 구성 | Params |
|---|---|---:|
| base readout/context | `norm` 512 + `context_fuse` 327,936 + `readout_queries` 1,024 + `readout_attn` 263,168 + `readout_norm` 512 + `readout_proj` 262,400 | 855,552 |
| V41 CLS readout | `v41_cls_readout_ln` 4,096 + `v41_cls_readout_proj` 524,544 | 528,640 |
| mean/L2 pool skip | 각 `pool_ln` 512 + 2×Linear(256→512)=262,144 | 262,656 ×2 |
| `v42_readout_gate` | `[256]` (balance_gate only) | +256 |
| pointer_v1/type/entity/card head군 | 위 테이블 산술 합 | 704,418 |
| SubsetScorer 2개 + prior | play/disc 각 55,681 + prior scalar | 111,363 |
| Value/critic/aux/calib군 | dual split HL head + skip + MLP + p_win_calib + p_win/ante/aux | 520,721 |

- `play_scorer`/`disc_scorer` 각각 `3×(256×64+64)+ (30×64+64)+LN64(128)+(64×64+64)+(64+1)=55,681` (`token_model.py:261-476`).
- `p_win_calib_head` 75,137; pointer head군은 prefix 기준 산술이며 optimizer 그룹 `g4`(62 tensors)의 일부다 (`...seg1.log:42`).

---

## 5. SUB-ARCH-4 — 학습 루프, RL 알고리즘 & Loss

### 5.1 실제 V42 Readout A/B 해석된 PPO 스펙

`scripts/run_v42.py`는 `--preset`을 넘기지 않으므로 `STANDARD_DEFAULTS`가 자동 적용되지 않고, `run_v32a_converge.py`/`train_token_ppo.py` argparse defaults가 적용된다 (`scripts/run_v42.py:146-200`; `scripts/run_v32a_converge.py:2336-2410`; `scripts/train_token_ppo.py:1093-1118`).

| 항목 | live Arm A 값 | 근거 |
|---|---:|---|
| PPO | single-clip PPO (`min(rA, clip(r,1-ε,1+ε)A)`), dual clip 없음, policy-KL 항 없음 | `ppo_trainer.py:2851-2865` |
| 환경/rollout | 256 env × 128 step/env = **N=32768** transition/cycle | `native_collector.py:746-748`; `ppo_trainer.py:6415-6416` |
| minibatch/epoch | 4096 MB × 8 MB/epoch × **4 epochs** = 최대 32 optimizer step/cycle; microbatch=4096, accum=1 | `train_token_ppo.py:852-853`; `ppo_trainer.py:2228-2234,2608-2619` |
| clip / target_kl | `clip_range=0.2`; epoch 평균 `approx_kl > 1.5×target_kl(0.03)`이면 epoch 조기 종료 | `train_token_ppo.py:1214-1215`; `ppo_trainer.py:3472-3476` |
| GAE | `gamma=0.996`, `gae_lambda=0.96` (combat/macro split λ None → uniform), `R=A+V`; truncated bootstrap next value, terminal 0; reward_std 없음(HL-Gauss `value_std=1`) | `run_v32a_converge.py:90-91`; `policy_math.py:1214-1265,1329-1360` |
| Advantage normalization | **minibatch 내부**에서 `(adv-mean)/std` | `ppo_trainer.py:2638-2650` |
| public baseline | dual critic + public baseline default ON; `value_pub` collector-reused; privileged 입력은 collector에서만 | `ppo_trainer.py:1391-1396,1643-1813`; `native_collector.py:606-624,1443-1474` |
| async | `async_ring_buffer=True`, `prefetch_mode=lag0`, 2 shm slots, `max_policy_lag_cycles=2`, actual lag 0 | `ppo_trainer.py:6346-6482,7550-7616`; `shared_ring.py:645-770` |
| reward | `reward_mode=pure_win` + fighting-spirit `loss_terminal_score_coef=0.01`: loss에 `-0.01*(1-clamp(chips/blind_chips,0,1))`; win +1, refused -1 | `cli_presets.py:108-113`; `crates/balatro-infer/src/hybrid_env/single.rs:1560-1731`; `reward.rs:99-113` |

### 5.2 Loss 전체 구성

```text
L = L_pg
  + vf_coef * (L_HL_priv + L_HL_pub)          # dual hl_gauss, vf_coef=0.5
  + ent_coef * L_ent                          # 0.012
  + kl_beta * L_teacher_kl                    # live beta=0 → OFF
  + subset_ent_coef * L_subset_ent            # live 0.002
  + [aux_survival_coef * L_aux]               # V42 flag 미전달 → 0
  + [p_win_coef * L_pwin_calib]               # V42 flag 미전달 → 0
  + [exit_coef * L_exit]                      # dataset 미지정 → 0
```

| Loss 항 | live 값/상태 | 정확한 수식·세부 | 근거 |
|---|---|---|---|
| Policy surrogate | clip 0.2 | `-mean[min(r·A, clip(r,1-ε,1+ε)·A)]`; `logπ = logπ_type + logπ_entity + logπ_card + logπ_subset` | `ppo_trainer.py:2814-2865` |
| Value HL-Gauss | `vf_coef=0.5`; dual 합; clipping 없음 | `L_HL=-Σ q_k(y)·log_softmax(z)_k`; support `[-0.1,1.0]`, 51 bins, σ=0.75Δ | `ppo_trainer.py:2873-2915`; `policy_math.py:2080-2148` |
| Value calibration | OFF (`val_calib_coef=0.0`) | 조건부 SmoothL1(β=0.5) | `ppo_trainer.py:2891-2904` |
| Public/private consistency | OFF (`0.0`) | 조건부 MSE(priv, detach(pub)) | `ppo_trainer.py:2905-2912` |
| Entropy bonus | `ent_coef=0.012`; `combat_ent_mult=0.35`, shop/pack weight=`shop_ent_mult` (1.0→adaptive target 0.5, clamp [1,6]) | `L_ent=-mean_s[w_s·(H_type+H_entity+H_card)]`; subset entropy는 별도 항 | `ppo_trainer.py:2948-2979`; `policy_math.py:1108-1126`; `train_token_ppo.py:1184-1213` |
| Subset entropy | `subset_ent_coef=0.002`, adaptive floor/ceil OFF | `-(1/N_active)Σ_active H_subset` | `policy_math.py:2403-2570`; `ppo_trainer.py:3070-3087` |
| Teacher KL anchor | live `beta=0` (`--kl-beta0 0.0`, `--kl-kickstart-steps 0`), anchor load만 하고 미사용 | 조건부 `T² KL(p_teacher^T || p_student^T)`, T=1.5, phase weights | `run_v42.py:178-183`; `ppo_trainer.py:2981-3068,6016-6075`; `policy_math.py:127-172,1954-2003` |
| p_win calibration | V42 flag 미전달 → `p_win_coef=0.0` | 조건부 masked weighted BCE, FDR replay `w=0`, non-replay `1/(1-q)`; head gradient scale V41 0.15/V42 default 1.0 | `train_token_ppo.py:437-464`; `ppo_trainer.py:2397-2472,3105-3184` |
| Aux survival | V42 flag 미전달 → `0.0` | 2-logit masked BCE `[clear_blind, survive_next_ante]` | `ppo_trainer.py:3088-3104`; `policy_math.py:1436-1506` |
| ExIt / GISE | `exit_coef=0.0` (dataset 미지정) | 조건부 CE/GISE score-ratio tie-break (`tau=0.03`, min delta 등) | `train_token_ppo.py:513-639`; `ppo_trainer.py:3236-3288` |

- **Critic warmup 중**: `L = vf_coef * L_V`만 사용하고 actor/policy/entropy/KL/aux를 모두 제외, critic head prefix만 trainable (`ppo_trainer.py:1083-1090,3075-3087,3347-3358`). V42 arm A는 warmup 4 updates.
- loss backward는 minibatch scalar × `grad_weight` (`micro_n/mb_count`, live micro=mb → 1.0) (`ppo_trainer.py:2661-2672,3188-3190`).
- `approx_kl = mean(exp(logp-old)-1-(logp-old))`; clip fraction, gnorm(클립 전) 로깅 (`ppo_trainer.py:3381-3385`).

### 5.3 Optimizer·LR Schedule·Gradient Clipping

| 항목 | 구현 | 근거 |
|---|---|---|
| Optimizer | `AdamW` (β1=0.9, β2=0.999, eps=1e-8 PyTorch defaults), MPS/CUDA `fused=True` | `ppo_trainer.py:386-426` |
| Gradient clipping | minibatch 종료 후 global L2 norm을 `max_grad_norm=0.5`로 clip; `_fast_clip_grad_norm_`; log `gnorm`은 pre-clip | `ppo_trainer.py:3290-3292,1362-1384`; `train_token_ppo.py:1296` |
| LR formula | `progress=cycle_global/ppo_total_cycles`; `lr = base_lr * (min_frac + (1-min_frac)·(1-clamp(progress))) * warmup_factor`; `lr_warmup_cycles=0` live | `ppo_trainer.py:674-685,6932-6964`; `policy_math.py:1081-1084` |
| Live LR | cycle1501에서 progress≈0.491 → `1e-4×0.6564=6.564e-5`; `lr_min_frac=0.3` | live log `...seg1.log:37,49`; `run_v32a_converge.py:96-97` |
| Optimizer groups (live) | g0 base 13 tensors lr 1e-4 (1×), g1 skip/pwin-skip 64 tensors 1e-4, g2 V41 adapter 9 tensors **1e-3 (10×)**, g3 backbone 110 tensors **2.5e-5 (0.25×)**, g4 V42 head 62 tensors **5e-4 (5×)**; decay 대상 파라미터에 한해 wd=1e-4 (아래 예외 참조) | live `...seg1.log:42`; `ppo_trainer.py:210-246,386-410,433-528` |
| Weight decay | **정정 (`main @ 1f1fedf`, `ACADEMIC-RIGOR-AUDIT`)**: live `weight_decay=1e-4`, `skip_wd=None → base wd`; 단 `base_weight_decay > 0.0`일 때 `LayerNorm`, `Embedding`, `.bias`, `<2D` 파라미터 및 이름 토큰 `("norm", "ln", "emb", "embed", "embedding")`은 명시적으로 **제외(wd=0.0)** 된다 | `run_v42.py:174-175`; `ppo_trainer.py:386-410,445,507-528` |
| Prefix boundary 주의 | `context_fuse`, `norm`, `readout_queries/attn/norm/proj`는 어떤 multiplier prefix에도 없어 base g0(1×); `v41_cls_readout_ln/proj`는 adapter 10×; `p_win_calib_head`는 skip group에 분류 | `ppo_trainer.py:210-246,433-447`; `token_model.py:3254-3276` |
| Segment LR schedule | `seg_lr=max(lr_floor, base_lr·0.5^decay_count)`, floor `1.5e-5`; V42 readout-ab는 `warmup_segments=2`라 seg1/2 모두 warmup-deferred(승격/LR decay 없음) | `run_v32a_converge.py:195-211,1051-1091`; `progress.json` |

### 5.4 V41 vs V42 Readout A/B 실제 설정 차이 (중요한 실험 통제 이슈)

| 설정 | V41 main (preset `v39c-mps`) | V42 Readout A/B live | 근거 |
|---|---:|---:|---|
| base LR | `1.5e-6` | **`1e-4`** (약 66×) | `run_v41.py:62-67`; `run_v32a_converge.py:96` |
| `clip_range` | `0.15` | `0.2` | `run_v41.py:63`; `train_token_ppo.py:1214` |
| `target_kl` | `0.02` | `0.03` | `run_v41.py:66-67`; `run_v32a_converge.py:92` |
| GAE λ | combat `0.88`, macro `0.975` preset | **uniform 0.96** (None) | `cli_presets.py:679-680`; `train_token_ppo.py:1218-1229` |
| `fdr_mix_ratio` | `0.25` | **0.0 (OFF)** | `run_v41.py:256-262`; `run_v42.py:178-199` |
| `subset_ent_coef` | `0.0002` + adaptive floor/ceil | **0.002** (10×), adaptive OFF | `cli_presets.py:684-688`; `train_token_ppo.py:1007-1012` |
| `p_win_coef` / aux | `1.0` / `0.08` | **0.0 / 0.0** (flags 누락) | `cli_presets.py:700-704`; `train_token_ppo.py:240-264` |
| `p_win_lr_mult` / grad scale | `20.0` / `0.15` | **1.0 / 1.0** | V41 log `artifacts/v41_run/main/entity_token_v41_main_seg6.log:3`; V42 log `...seg1.log:37` |
| skip LR / wd | `5.0` / `0.0` | **1.0 / None(→1e-4)** | `cli_presets.py:692-693`; `train_token_ppo.py:775-791` |
| EMA | decay `0.9985`, eval `--use-ema-eval` | **decay 0.0, online eval** | `cli_presets.py:715-716`; V41 `main_driver.log:6-7`; `eval_token_transformer.py:2083-2087` |
| prefetch | `lag1` | **`lag0`** | `run_v41.py:333-334`; `ppo_trainer.py:5185-5187` |
| V41 adapter LR | `5.0` (arm A `10.0`) | arm A `10.0`; main default `1.0` | `run_v41.py:264-265`; `run_v42.py:115,198-199` |
| critic warmup | `2` default | arm A **4** | `run_v42.py:112`; `train_token_ppo.py:1154-1161` |
| `weight_decay` | `0.0` (V41 cmd 미전달) | `1e-4` | `run_v41.py:306-308`; `run_v42.py:174-175` |

> A/B의 두 arm은 동일 설정으로 서로 비교 가능하지만, **V41 `seg6` 기준선과의 비교는 readout mode 단일 변수가 아니다.** 또한 EMA eval vs online eval 변수도 추가된다.

### 5.5 안정화·커리큘럼·데이터 흐름

- **Critic warmup**: cycle 시작 시 `remaining = total - online_state.get("critic_warmup_updates_done", 0)`; 각 MB update 후 remaining 감소, 0이면 unfreeze (`ppo_trainer.py:5922-5927,3347-3358`). **버그(코드 확인)**: `online_state["critic_warmup_updates_done"]`를 갱신하는 line `7464-7467` 뒤 같은 cycle에서 `online_state = {...}` 새 dict로 덮어쓰며 해당 키가 빠져 저장되지 않는다 (`ppo_trainer.py:7998-8010`). 따라서 segment/process마다 warmup 4 updates가 반복된다.
- **EMA**: `e=decay·e+(1-decay)θ`, 신규 param fast-warmup `min(decay,(1+step)/(10+step))` (`ppo_trainer.py:892-932`). V42 `ema_decay=0` → 비활성; V41은 `0.9985`+EMA eval.
- **Warm-start / Shrink-and-Perturb**: `apply_warmstart_shrink_perturb`는 linear ≥2D `.weight`만 대상으로 `θ'=λθ+σ·noise(seed+idx)`; embedding/LayerNorm/bias/p_win_calib_head 보호; V42 flags 미전달로 `alpha=1.0,std=0.0` no-op (`ppo_trainer.py:519-569,5716-5732`; `train_token_ppo.py:729-745`). V42-R2의 `include_prefixes` 3-tier λ 확장은 미구현 (§6).
- **deck_mixture/stake_mixture**: Rust `sample_deck/sample_stake`는 run seed FNV hash + domain separation(`\x1fdeck`) deterministic. V42 readout-ab는 `deck_mixture=None`(b_red), `stake_mix=[(8,1.0)]` (Gold only) (`native_collector.py:121-161`; `crates/balatro-infer/src/hybrid_env/single.rs:696-745`). V42 main은 `deck_mixture` opt-in 및 `fdr_weighted_selection=True` 기본 (`run_v42.py:32-39,281-308`; `docs/archive/plans/V42_PHASE1_MULTIDECK_PLR_IMPL.md`).
- **PLR / FDR weighted selection**: Rust `FdrConfig.weighted_selection` weight=`(max(priority,0)+1)*(1+staleness)`; staleness=`generation-last_generation` (`fdr.rs:24-56,239-277,558-585`). **정정 (`main @ 1f1fedf`, `ACADEMIC-RIGOR-AUDIT`)**: async 모드(`async_ring_buffer=True`)에서도 `ppo_trainer.py:7886-7896` 및 `shared_ring.py:462,690`이 `"set_fdr_priority"` 비블로킹 IPC 제어 메시지를 이미 배선하고 있어 dead code가 아니다(non-async 경로와 동일하게 priority 갱신 가능). `reset_queue` push/pop API는 존재하나 training loop에서 호출되지 않는다 (`single.rs:539-573`; `crates/balatro-py/src/vec_env.rs:1138-1155`; test/verify만 사용).
- **Seed / resume**: env prefix `{seed_prefix}C{ppo_cycle}_`, episode seed counter; V42 두 arm은 동일 `seed_prefix=TOKEN_TRAIN_V42_AB_`를 공유해 paired seed stream을 형성 (`ppo_trainer.py:6301,7161-7163`; `run_v42.py:139`). `next_seed`는 저장/증가만 하고 env seed에 사용되지 않음 (`ppo_trainer.py:7231,8002`). Per-cycle atomic checkpoint(`tmp→fsync→replace`) + partial resume 시 optimizer/RNG 복원 (`ppo_trainer.py:4170-4256,5965-5996`; `segment_runner.py:1106-1153`). 정상 segment 전환은 weights만 load하고 Adam moments 초기화.
- **평가/선택**: `white100`(DIAG_PROBE_W 100, stake1), `gold500`(GOLD_BENCH 500, stake8), `--stop-on-win`; eval은 CPU/online weights, `--use-ema-eval`는 V42 미사용 (`segment_runner.py:703-783`; `eval_token_transformer.py:2083-2087`). V42 readout-ab 판정 매트릭스는 `policy_head_in_e90>=25, final_cls_e90>=20, cls_to_pool_ratio>=0.70, blind_shop_cos<0.85`, gold `>=27.2`, white `>=85`, SLA/NaN gate (`run_v42.py:440-593`).
- **configs/v15 ppo 섹션**: `configs/v15_transformer.json`의 `ppo` 섹션은 `run_ppo`/`ppo_trainer.py` signature에 전달되지만 본문에서 사용되지 않는다 (`train_token_ppo.py:1428-1433`; `ppo_trainer.py:5413-5418`). 실제 하이퍼파라미터는 CLI defaults/preset이 결정한다.

### 5.6 현재 task-770 스냅샷 (읽기 전용, 최종 판정 아님)

작성 시점(2026-12-30 12:16 KST) `artifacts/v42_readout_ab/direct_pool_replace/`에는 seg1 완료 산출물과 seg2 초기 산출물이 존재하고, Arm B `balance_gate` 디렉터리는 아직 없다. `progress.json` 기준 `direct_pool_replace` Arm A seg1 100 cycle(1501→1600)과 seg1 eval 완료, seg2가 시작된 상태다.

- seg1 `white100`: win 83.0% (83/100), mean Ante 8.19, `val_ece_pwin_g=0.1044`, `final_cls_e90=8`, `cls_to_pool_ratio=0.2865`, `blind_shop_cos=0.9477`, `policy_head_in_e90=13`, `value_head_in_e90=20`, SLA pass, NaN/Inf/softlock/refusal 0 (`artifacts/v42_readout_ab/direct_pool_replace/eval_entity_token_v42_direct_pool_replace_seg1_white100.json`).
- seg1 `gold500`: win 12.4% (62/500), mean Ante 4.49, `val_ece_pwin_g=0.0318`, `final_cls_e90=8`, `cls_to_pool_ratio=0.2918`, `blind_shop_cos=0.9594`, `policy_head_in_e90=13`, `value_head_in_e90=19`, SLA pass, NaN/Inf/softlock/refusal 0 (`...eval_entity_token_v42_direct_pool_replace_seg1_gold500.json`).
- 학습 summary 첫 cycle shock: cycle 1501 `approx_kl=0.0843`, `grad_norm=20.55`, `epochs=1`; cycle 1600 `approx_kl≈0.0196`, `grad_norm≈0.77`, `epochs=4`, `p_win_loss=0.0`, `aux_survival_loss=0.0`, `fdr_episodes_completed=0` (`...seg1.summary.json`).
- **해석 제약**: 위 수치는 진행 중 run의 seg1 관찰치이며 Arm B/seg2 결과 전 최종 verdict가 아니다. 다만 `gold500 12.4%` 및 `final_cls_e90=8`/`cls_to_pool_ratio<0.30`은 readout replace만으로 표현 붕괴가 해소되지 않았음을 보여주는 조기 신호다. 원인 후보는 §6의 설정 회귀/공유 병목/warm-start 무효화를 함께 봐야 한다.

---

## 6. 초기 설계에서 놓쳤거나 개선 여지가 큰 항목 (우선순위)

> 우선순위는 (1) 실험 타당성/재현성 훼손, (2) 표현·학습 병목 지속, (3) 전이/확장 리스크 순. 모든 항목은 현재 코드/아티팩트 근거와 기존 V42 백로그 연결을 함께 적는다.

| 우선순위 | 심각도 | 항목 | 현재 구현(근거) | 영향 | 기존 V42 백로그/해법 연결 |
|---|---|---|---|---|---|
| **P0-1** | **High** | V42 드라이버가 V41 preset 하이퍼파라미터를 대부분 누락 | `run_v42.py` no `--preset`, base LR `1e-4` vs V41 `1.5e-6`, p_win/aux coef 0, FDR 0, EMA 0, subset entropy 10×, uniform GAE. 근거: `run_v42.py:146-200`; `...seg1.log:37`; V41 log `:3`. | A/B 내부 비교는 가능하나 V41 seg6 대비 “readout 단일 변수” 비교가 성립하지 않음. 초기 cycle KL/grad shock 및 gold 급락의 교란 변수. | `V42_READOUT_AB_PILOT_PLAN.md §3.1-3.2`의 통제 조건 재검증 필요. V41 설정을 control로 재현하거나 readout A/B를 V42 기본 config 안에서만 해석해야 함. |
| **P0-2** | **High** | Readout warm-start safeguard(Xavier/0.02 init)가 실제로 발동하지 않음 + replace에 branch LN 추가 | V41 seg6 checkpoint의 non-zero `v41_cls_readout_proj`를 그대로 strict load; `all_zero`일 때만 Xavier 재초기화 (`checkpoint.py:2146-2159`). 또 replace/balance_gate는 `normalize_branches`의 level LN, `F.layer_norm(pooled)`, `F.layer_norm(ctx)`를 추가 (`token_model.py:1669-1671,1898-1917`). | “L3[0] 제거” 외에 좌표계 변환이 추가되어 단일변수 A/B가 아님. V41 readout weight manifold에 arm A가 갇히거나 scale/LN 재적응이 필요. | V42 plan의 init/safeguard 설계 재검토. 필요 시 readout projection을 실제 재초기화하는 별도 옵션 또는 R1/R3와 함께 clean init/warm-start protocol 정의. |
| **P0-3** | **High** | L3 표현 붕괴가 readout 교체 후에도 지속되고, 진단은 `L3[0]`만 측정 | seg1 eval `final_cls_e90=8`, `cls_to_pool_ratio 0.2865~0.2918` (V41 0.4399 대비 악화). `layer_e90`는 token 0만 hook (`repr_health.py:556-565`); all-token/FFN delta rank 지표 없음. `ffn_delta`는 문서에만 존재. | readout만으로는 해소되지 않는 trunk/FFN 표현 붕괴 가능성. 원인을 입증할 telemetry 부재로 다음 실험 방향이 불확실. | **V42-R1 L0–L3 Layer-Fused Multi-Query PMA**(`docs/BACKLOG.md:118-135`)가 직접 대응. 선행으로 all-token `layer_e90`, `ffn_delta` norm/rank, branch norm telemetry 계측 필요. |
| **P0-4** | **High** | Policy/Value가 단일 readout projection을 공유하고 dual HL value loss가 합산됨 | `v41_cls_readout_proj(2048→256)` 공유; `detach_value_trunk=False`; `L_V=L_HL_priv+L_HL_pub`, `vf_coef=0.5` (`token_model.py:659,1346-1348`; `ppo_trainer.py:2875-2915`). live `vf≈3.6-3.9` vs `pg` magnitude ~0.008. | critic gradient이 actor 표현을 지배할 수 있고, policy readout이 value/calibration 요구와 충돌. seg1 gold 하락의 구조적 후보. | **V42-R3 Policy/Value Decoupled Readout**(`docs/BACKLOG.md:137-141`, `pol_readout_proj`/`val_readout_proj` warm-start clone) 최우선 단일변수 후보. |
| **P0-5** | **High** | V11 context token이 attention key로 열려 있고 pooling/context_fuse/query에서 중복 사용됨 | `context_key_visible=True` for v8+ default (`token_model.py:600,674-676,3160`), docstring과 반대; context tokens가 pool(`1649,1662-1667`), `context_fuse`(`1877-1891`), query KV(`1600-1602`)에 모두 관여. | phase/context 정보가 readout마다 다른 경로로 섞여 표현 진단/readout A/B 해석이 불가능하고, “key-blocked query-only” 설계가 무효화됨. | V42-R1의 strict token/padding mask 설계 및 context/readout 재설계에 포함. 필요 시 v11/v12 명시적 context visibility 정책을 checkpoint config에 고정. |
| **P0-6** | **High** | V42 readout-ab flagship 설정이 objective loss 대부분을 OFF | `p_win_coef=0`, `aux_survival_coef=0`, KL anchor beta=0, FDR=0 (`run_v42.py`; `train_token_ppo.py:240-264`). `p_win_calib_head`는 checkpoint config로 존재해도 BCE가 0이면 학습되지 않음. | `val_ece_pwin_g` 악화(seg1 white 0.1044 vs V41 0.0387)와 calib head drift가 설명됨. A/B가 objective 차이까지 포함해 readout 결론을 흐림. | V41 objective 복원 또는 A/B를 readout 외 objective 고정 하에서 재실행. `evaluated calibration gate <0.08`은 현재 즉시 fail 상태. |
| **P1-7** | **Medium-High** | `context_fuse`/`readout_*`/`norm`과 adapter/backbone의 LR 경계 불일치 | V42 live: backbone 0.25×, adapter 10×, head 5×, base(readout/context/norm) 1× (`...seg1.log:42`; `ppo_trainer.py:210-246,433-447`). `v42_readout_gate`도 adapter 10×? arm B base prefix에 포함되어 5×. | readout 구성 요소가 서로 다른 속도로 이동해 최적화 불안정. arm A/B 간 LR 차이가 순수 readout 효과를 교란. | V42-R2 selective S&P/LR tier 설계(`docs/BACKLOG.md:126-136`)와 함께 readout prefix 그룹 정비. |
| **P1-8** | **Medium** | `replace`인데도 L3-only `query_readout` concat 분기가 유지되고 그 분기는 5× head LR을 못 받음 | `use_post_readout_queries=True` + concat; `query_readout`은 `encoded[:,1:]`(L3) KV; prefix `readout_*`는 base group (`token_model.py:1591-1604,1703-1704`; `ppo_trainer.py:210-245`). | “L3[0] 제거”가 실제로는 L3-query concat을 통한 L3 우회 경로를 남김. L3 의존도를 측정/차단하지 않으면 replace 해석이 부분적. | V42-R1 layer-fused queries/L3-only 탈피 로드맵과 연결. 단기적으로는 query branch on/off ablation 필요. |
| **P1-9** | **Resolved / Note** | *(정정, `main @ 1f1fedf`)* Async PLR `set_fdr_priority`는 dead code가 아님 | `ppo_trainer.py:7886-7896` 및 `shared_ring.py:462,690`이 `"set_fdr_priority"` 비블로킹 IPC 제어 메시지를 이미 배선. (별도 후속: `reset_queue` training 미사용 및 `fdr.rs` multiplicative weight 개선) | async 모드에서도 deck 성공률 기반 priority 갱신 경로가 정상 동작. | `V42_PHASE1_MULTIDECK_PLR_IMPL.md`; `docs/BACKLOG.md` Next Rust Rebuild Cycle (`fdr.rs` additive mixture). |
| **P1-10** | **Medium** | `critic_warmup_updates_done` checkpoint state 누락 | cycle 내 dict 재할당에서 키 소실(`ppo_trainer.py:7464-7467` vs `7998-8010`); segment마다 warmup 반복. | 매 segment 시작마다 critic만 4 updates freeze되어 policy 학습이 지연되고 segment 비교에 불연속 발생. | 수정 필요(문서) — 체크포인트 online_state에 필드 보존. |
| **P1-11** | **Resolved** | *(정정, `main @ 1f1fedf`)* Fresh layer 초기화는 독립적 | `nn.TransformerEncoder` 생성 직후 `token_model.py:748-761`이 각 layer에 `_reset_parameters()` / `reset_parameters()`를 명시적으로 호출. | fresh `encoder.layers[0..3]`는 동일한 deepcopy clone이 아니라 서로 독립 초기화됨. | 조치 불필요 (감사 오기 정정 완료). |
| **P1-12** | **Medium** | BF16 pooling 경로 비대칭 | PPO outer autocast + model `use_bf16_autocast=False` → pooling이 bf16에서 수행 (`token_model.py:1635-1677,1856-1871`; `ppo_trainer.py:5829-5830`). | AMP on/off 간 pooling 수치 차이, `-1e9` fill/mean-max 안정성, eval(fp32)과 train 분포 차이 위험. | policy_math의 fp32 규칙처럼 pooling도 fp32 캐스트 강제 검토. |
| **P1-13** | **Medium** | Tokenizer truncation(F5) 및 reset truncation 누락 | `push_row` silent drop + shop 순서상 voucher/booster 우선 손실 (`token_encoder.rs:852-877,1440-1448`); `aggregate_outcomes`가 reset token truncation 미집계 가능. | multi-deck(Painted/Black/Magic)에서 상점/소모품 정보 소실, pointer action type과 토큰 불일치 위험. | `docs/BACKLOG.md:104` F5 해결(Rust rebuild) — slot/overflow 계약 및 cap 확대 필요. |
| **P1-14** | **Medium** | 임베딩 스케일 불균형/타입·카탈로그 기본 init | type emb/catalog emb PyTorch default `N(0,1)`, pos만 `0.02`; 7 catalog 단순 합산 후 norm/scale 없음 (`token_model.py:694-714,1525-1532,1813-1815`). | 토큰 표현이 discrete embedding에 지배되어 continuous physics 피처가 묻힐 가능성. warm-start/초기 학습 민감. | V41/V42 readout과 별개로 tokenizer normalization/init ablation 필요. |
| **P1-15** | **Medium** | V41 EMA eval 주석과 V42 online eval 비교 | V41 eval은 `--use-ema-eval`(decay 0.9985), V42는 online (`eval_token_transformer.py:2083-2087`; V41 `main_driver.log:6-7`). | V42 gold gate가 비교하는 V41 27.2%는 EMA checkpoint 수치라 online 비교와 apples-to-apples가 아님. | V42 판정 보고서에 EMA/online 변수 명시 및 필요 시 V41 online 기준선 재평가. |
| **P2-16** | **Medium** | 진단 telemetry 미연결 | `run_v42.py:405-406`가 기대하는 `readout_e90` producer 없음; `v42_readout_gate_stats` per-cycle steering 미출력(eval only); `v42_readout_branch_norms`는 테스트만 호출 (`repr_health.py:2130-2220`). | readout gate/convergence 및 layer branch norm을 실시간 추적 못 해 원인 귀속이 어렵다. | V42 plan §2.5/§4.1 telemetry 계약을 trainer/steering에 배선. |
| **P2-17** | **Low-Medium** | 설정/seed hygiene dead path | `configs/v15 ppo` 섹션 미사용 (`train_token_ppo.py:1428-1433`); `next_seed` env 미사용 (`ppo_trainer.py:7231,8002`); `--pwin-calib-mask-fdr-replay`가 p_win OFF/FDR 0에서 inert (`ppo_trainer.py:2444-2472`); mask all-false 시 uniform fallback. | 설정 JSON 수정이 학습에 반영되지 않거나, telemetry flag가 실제로 작동하는 것처럼 보여 오해 유발. | CLI/default 단일화 및 inert flag fail-fast/warn 정리. |

### 6.1 기존 V42 백로그와의 직접 매핑 요약

- **V42-R1 (L0–L3 Layer-Fused Multi-Query PMA)**: P0-3(L3 표현 붕괴), P0-5(context/mask 오염), P1-8(L3-only query 우회)에 직접 대응. 현재 미구현. `docs/BACKLOG.md:118-135`.
- **V42-R2 (Selective Asymmetric Shrink-and-Perturb)**: P1-7(LR 경계), P1-9/10(안정성)과 결합. 현재 `apply_warmstart_shrink_perturb`는 include_prefixes 없이 선형 weight에만 적용되며 V42에서 no-op. `docs/BACKLOG.md:126-136`.
- **V42-R3 (Policy/Value Decoupled Readout)**: P0-4 공유 병목의 직접 해법. `pol_readout_proj`/`val_readout_proj` 미구현, 예상 +524,544 params. `docs/BACKLOG.md:137-141`.
- **V42 Phase 1 Multi-deck/PLR**: P1-9 strict priority dead code, P1-13 F5 truncation과 직결. `docs/archive/plans/V42_PHASE1_MULTIDECK_PLR_IMPL.md`.
- **V42 Readout pilot protocol**: P0-1/P0-2/P0-6 실험 통제 이슈는 `docs/archive/plans/V42_READOUT_AB_PILOT_PLAN.md:107-175,181-219`의 pre-registered control/decision matrix와 대조 수정이 필요하다.

---

## 7. 결론 요약

1. **입력/Tokenizer**: v11은 49-token(GLOBAL 1 + 48 entity/context) 252/1497 layout이며, GLOBAL이 CLS/readout anchor다. 그룹 dims는 `[8,43,1,44,48,78,84,100,33,48]`, catalog vocab은 `[320,8,15,5,5,10,5]`, padding mask는 True=padding이다. F5 silent truncation과 context visibility 기본값(True)은 구조적 리스크다.
2. **Backbone**: PyTorch 2.16.0 standard 4L Pre-LN encoder, `d=256/nhead=4/head_dim=64/FFN=1024/exact GELU`, LayerNorm `eps=1e-5`, bias=True, no QK-Norm/residual scaling/dropout. Layer당 789,760, encoder 총 3,159,040 params. fresh layer는 `nn.TransformerEncoder` 생성 직후 layer별 재초기화(`token_model.py:748-761`)로 서로 독립 초기화된다.
3. **Readout/Heads**: V41/V42는 `v41_cls_readout` + post-readout query concat + split phase heads + dual privileged HL-Gauss critic 구조다. `replace`는 L3[0]을 main readout에서 제거하지만 L3 query concat과 branch LN/공유 projection은 남는다. Policy/Value/Subset/Calibration이 하나의 readout과 encoder를 공유한다.
4. **Training**: live V42는 single-clip PPO(ε=0.2, γ=0.996, λ=0.96, minibatch 4096, 4 epochs), HL-Gauss 51-bin dual CE sum, entropy/subset-entropy만 활성이고 p_win/aux/KL/FDR/EMA는 OFF인 구성이다. AdamW fused, global grad clip 0.5, 5 param groups(LR 0.25×~10×). V41 preset 대비 설정 차이가 커서 readout A/B는 내부 비교로 한정 해석해야 한다.
5. **현재 라이브 관찰**: task-770 Arm A seg1은 white 83.0% / gold 12.4% / `final_cls_e90=8` / `cls_to_pool_ratio≈0.29`로, 중간 시점 기준 표현 붕괴와 성능 회귀가 지속된다. 최종 판정은 Arm B 및 seg2 완료 후 재평가가 필요하다.
