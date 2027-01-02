"""Entity-token Transformer (`entity_token_2l` / expanded 4L) for Balatro tokenized observations."""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from balatro_fsd.training.encoder import GLOBAL_DIM, NUM_MACRO_ACTIONS
from balatro_fsd.training.obs_versions import (
    CONTEXT_GROUPS,
    DEFAULT_OBS_VERSION,
    GLOBAL_TOKEN_DIM,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V10,
    GROUP_DIMS_V8,
    GROUP_MAX_SLOTS,
    OBS_VERSION_V7,
    OBS_VERSION_V8,
    OBS_VERSION_V9,
    OBS_VERSION_V10,
    OBS_VERSION_V11,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    normalize_obs_version,
    obs_layout_for_version,
)
from balatro_fsd.training.token_encoder import (
    CAT_FIELDS,
    CAT_VOCAB,
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_H3_START,
    PHYSICS_SUMMARY_VERSION_H3,
    PHYSICS_SUMMARY_VERSION_LEGACY,
)

warnings.filterwarnings(
    "ignore",
    message="Support for mismatched src_key_padding_mask and mask is deprecated",
    category=UserWarning,
)

# Training-only privileged critic width; must match `balatro_core::privileged::PRIV_DIM`.
PRIV_DIM = 32

# Pure-physics combat subset dimensions; must match the Rust native side.
SUBSET_MAX = 256
SUBSET_FEAT_DIM = 10
SUBSET_HIDDEN_DIM = 64

# Pointer policy (`pointer_v1`) geometry; must match `balatro_core::pointer`.
POINTER_NUM_ACTION_TYPES = 17
POINTER_ENTITY_SEQ_LEN = 49
POINTER_CARD_ENTITY_SLOTS = (27, 28, 29, 30, 39, 40, 41, 42, 43)
POINTER_NUM_CARD_ENTITIES = 9
POINTER_CARD_MAX_STEPS = 5
POINTER_CARD_HAND_SLOTS = 16
POINTER_CARD_STOP_INDEX = 16
POINTER_ACT_PICK_PACK_ITEM = 11
POINTER_ACT_USE_CONSUMABLE = 15

# Fixed batch-size buckets for dynamic active-row subgraphs (mitigates MPSGraph
# variable-shape cache growth / recompilation, #181213; device-neutral).
FIXED_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def next_fixed_bucket(k: int, buckets: tuple[int, ...] = FIXED_BUCKETS) -> int:
    """Return smallest bucket ``b >= k`` from ``buckets`` (or ``k`` if larger)."""
    ki = int(k)
    for b in buckets:
        if ki <= b:
            return b
    return ki


def pad_first_dim(
    t: torch.Tensor, target: int, value: float | int | bool = 0
) -> torch.Tensor:
    """Pad ``t`` along dim 0 to ``target`` with a non-grad constant fill value."""
    n = int(t.shape[0])
    if n >= target:
        return t
    pad = t.new_full((target - n, *t.shape[1:]), value)
    return torch.cat([t, pad], dim=0)


def ensure_native_physics_summary_support(version: int) -> None:
    """Reject v2 checkpoints/models running against a pre-v39b native extension."""
    if int(version) < PHYSICS_SUMMARY_VERSION_H3:
        return
    try:
        from balatro_fsd import _native
    except Exception:
        warnings.warn(
            "physics_summary_version=2 requires v39b+ native extension; "
            "native is unavailable, skipping capability probe",
            RuntimeWarning,
            stacklevel=3,
        )
        return
    probe = getattr(_native, "physics_summary_version", None)
    if not callable(probe):
        raise RuntimeError(
            "physics_summary_version=2 requires v39b+ native extension "
            "(missing _native.physics_summary_version); rebuild _native.abi3.so"
        )
    try:
        native_version = int(probe())
    except Exception as exc:
        raise RuntimeError(
            "physics_summary_version=2: _native.physics_summary_version probe failed"
        ) from exc
    if native_version < PHYSICS_SUMMARY_VERSION_H3:
        raise RuntimeError(
            "physics_summary_version=2 requires native physics_summary version >= "
            f"{PHYSICS_SUMMARY_VERSION_H3}, got {native_version}"
        )


# v41 opt-in architecture options. Defaults preserve v11 checkpoint behavior exactly.
V41_NEW_FEATURE_GROUP_LABELS: dict[str, str] = {
    "jokers": "jokers_f2",
    "shop": "shop_f2",
    "pack": "pack_f3_f2",
    "boss": "boss_f8_orbital",
}
V41_DEFAULT_NEW_FEATURE_INIT_STD: float = 0.02
V41_DEFAULT_NEW_FEATURE_INIT_SCALE: float = 0.0
V41_DEFAULT_CLS_READOUT_INIT_STD: float = 0.02

# v42 opt-in readout modes. "legacy" preserves existing v40/v41 behavior (0-ULP).
V42_READOUT_MODES: tuple[str, ...] = ("legacy", "replace", "balance_gate")
V42_READOUT_MODE_ALIASES: dict[str, str] = {"direct_pool_replace": "replace"}
V42_DEFAULT_READOUT_MODE: str = "legacy"
V42_DEFAULT_READOUT_GATE_INIT: float = -2.0


def normalize_v42_readout_mode(mode: object) -> str:
    """Validate and canonicalize ``v42_readout_mode`` (aliasing ``direct_pool_replace`` -> ``replace``)."""
    if not isinstance(mode, str):
        raise ValueError(
            f"v42_readout_mode must be a string in {V42_READOUT_MODES}, got {mode!r}"
        )
    canonical = V42_READOUT_MODE_ALIASES.get(mode, mode)
    if canonical not in V42_READOUT_MODES:
        raise ValueError(
            f"v42_readout_mode must be one of {V42_READOUT_MODES} "
            f"(alias 'direct_pool_replace'), got {mode!r}"
        )
    return canonical


def v41_new_feature_blocks_for_layout(
    obs_version: object,
    group_dims: dict[str, int],
    global_token_dim: int,
    token_groups: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, object]]:
    """Describe the v10/v11 append-only feature columns relative to v9 baseline.

    Blocks (133 columns total for v11):
      - jokers_f2: 28 cols appended to jokers (15 -> 43)
      - shop_f2: 28 cols appended to shop (16 -> 44)
      - pack_f3_f2: 33 cols appended to pack (15 -> 48)
      - boss_f8_orbital: 3 cols appended to boss (75 -> 78)
      - global_f6_f10: 41 cols appended to GLOBAL in v11 (211 -> 252)
    """
    try:
        version = normalize_obs_version(obs_version)
    except Exception:
        return []
    if version not in (OBS_VERSION_V10, OBS_VERSION_V11):
        return []
    groups = tuple(str(g) for g in (token_groups or TOKEN_GROUPS))
    blocks: list[dict[str, object]] = []
    for idx, name in enumerate(groups):
        label = V41_NEW_FEATURE_GROUP_LABELS.get(name)
        if label is None:
            continue
        old_dim = int(GROUP_DIMS_V8.get(name, 0))
        new_dim = int((group_dims or {}).get(name, old_dim))
        if new_dim <= old_dim:
            continue
        blocks.append(
            {
                "name": label,
                "kind": "group",
                "group": name,
                "start": old_dim,
                "end": new_dim,
                "width": new_dim - old_dim,
                "param": f"group_projs.{idx}.0.weight",
                "adapter_param": f"new_feat_group_projs.{name}.weight",
            }
        )
    if version == OBS_VERSION_V11:
        old_global = int(GLOBAL_TOKEN_DIM_V10)
        new_global = int(global_token_dim)
        if new_global > old_global:
            blocks.append(
                {
                    "name": "global_f6_f10",
                    "kind": "global",
                    "group": None,
                    "start": old_global,
                    "end": new_global,
                    "width": new_global - old_global,
                    "param": "global_proj.0.weight",
                    "adapter_param": "new_feat_global_proj.weight",
                }
            )
    return blocks


def v41_new_feature_block_specs(model: object) -> list[dict[str, object]]:
    """Return v41 new-feature block descriptors for a model instance."""
    return v41_new_feature_blocks_for_layout(
        getattr(model, "obs_version", DEFAULT_OBS_VERSION),
        getattr(model, "group_dims", None) or {},
        int(getattr(model, "global_token_dim", 0) or 0),
        getattr(model, "token_groups", None),
    )


class PrivilegedCriticMLP(nn.Module):
    """Asymmetric critic MLP: ``value = base(cls) + residual([cls, privileged])``.

    `base` mirrors the public `value_head` (transplanted from the previous checkpoint so
    the critic starts function-preserving), while `residual` reads the concatenated
    ``[cls_out.detach(), privileged_vec]`` and is zero-initialized so the initial value is
    exactly the public value head. Only this critic and the public value/aux heads ever
    see privileged features; the actor path never receives them.
    """

    def __init__(
        self,
        d_model: int,
        priv_dim: int = PRIV_DIM,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(d_model, 1)
        self.priv_dim = int(priv_dim)
        self.residual = nn.Sequential(
            nn.Linear(d_model + self.priv_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_in = x[..., : self.base.in_features]
        return (self.base(base_in) + self.residual(x)).squeeze(-1)


class SubsetScorerHead(nn.Module):
    """Score pure-physics Play/Discard subset masks with masked hand-token pooling.

    For each subset mask ``m``:
      ``sel_sum = M_bin @ W_sel(hand_out)``
      ``keep_sum = K_bin @ W_keep(hand_out)`` where ``K_bin = valid_hand * (1 - M_bin)``
      ``h = LayerNorm(sel_sum + keep_sum + W_cls(cls_out) + W_phys([feats, rel_max, is_col_max]))``
      ``logit = out(GELU(ff(h)))``
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = SUBSET_HIDDEN_DIM,
        feat_dim: int = SUBSET_FEAT_DIM,
        is_play: bool = False,
        play_score_prior_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.feat_dim = int(feat_dim)
        self.is_play = bool(is_play)
        prior_init = float(play_score_prior_init)
        if not math.isfinite(prior_init) or prior_init < 0.0:
            raise ValueError(
                f"play_score_prior_init must be finite and >= 0, got {play_score_prior_init}"
            )
        self.play_score_prior_init = prior_init
        self.sel_proj = nn.Linear(self.d_model, self.hidden_dim)
        self.keep_proj = nn.Linear(self.d_model, self.hidden_dim)
        self.cls_proj = nn.Linear(self.d_model, self.hidden_dim)
        # Original physics features + within-hand rel-max / is-col-max features.
        self.phys_proj = nn.Linear(self.feat_dim * 3, self.hidden_dim)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.ff = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, 1)
        nn.init.orthogonal_(self.out.weight, gain=0.01)
        nn.init.constant_(self.out.bias, 0.0)
        # Optional learnable pure-physics score-ratio prior for the Play subset scorer.
        # When init == 0.0 the parameter is omitted completely so legacy checkpoints
        # keep an identical state_dict and bit-exact forward logits.
        if self.is_play and prior_init > 0.0:
            self.play_score_prior = nn.Parameter(
                torch.tensor(prior_init, dtype=torch.float32)
            )
        else:
            self.play_score_prior = None
        # Non-persistent index/scale buffers to avoid per-forward allocations and H2D copies.
        self.register_buffer(
            "_bit_pos", torch.arange(16, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "_slot_idx",
            torch.arange(SUBSET_MAX, dtype=torch.int32).unsqueeze(0),
            persistent=False,
        )
        if self.is_play:
            play_scale = torch.ones(self.feat_dim, dtype=torch.float32)
            play_scale[0] = 20.0
            self.register_buffer("_play_scale", play_scale, persistent=False)
        else:
            self._play_scale = None

    @torch.no_grad()
    def precompute_static_phys(
        self,
        feats: torch.Tensor,
        counts: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Precompute static fp32-derived physics features and optional play score_ratio."""
        _b, m, _ = feats.shape
        device = feats.device
        feats_f = feats.to(device=device, dtype=torch.float32)
        slot_idx = (
            self._slot_idx[:, :m].to(device=device)
            if m <= self._slot_idx.shape[1]
            else torch.arange(m, device=device, dtype=torch.int32).unsqueeze(0)
        )
        counts_i = counts.to(device=device, dtype=torch.int32).reshape(-1, 1)
        valid_mask = slot_idx < counts_i
        neg_fill = -1.0e9
        col_max = feats_f.masked_fill(~valid_mask.unsqueeze(-1), neg_fill).amax(
            dim=1, keepdim=True
        )
        col_max = torch.where(
            (counts_i > 0).unsqueeze(-1),
            col_max,
            torch.zeros_like(col_max),
        )
        diff = feats_f - col_max
        if self.is_play:
            assert self._play_scale is not None
            diff = diff * self._play_scale.to(device=device, dtype=torch.float32)
        rel_max = diff.clamp(-5.0, 0.0)
        is_col_max = (
            (feats_f >= col_max - 1.0e-6) & valid_mask.unsqueeze(-1)
        ).to(dtype=torch.float32)
        phys_in = torch.cat([feats_f, rel_max, is_col_max], dim=-1)
        if out_dtype is not None and phys_in.dtype != out_dtype:
            phys_in = phys_in.to(dtype=out_dtype)
        score_ratio: torch.Tensor | None = None
        if self.is_play:
            f0 = feats_f[..., 0]
            row_max = f0.masked_fill(~valid_mask, -1.0e9).amax(dim=1, keepdim=True)
            row_max = torch.where(
                (counts_i > 0).reshape(-1, 1),
                row_max,
                torch.zeros_like(row_max),
            )
            score_ratio = torch.exp((16.0 * (f0 - row_max)).clamp(min=-20.0, max=0.0))
            score_ratio = torch.where(
                valid_mask, score_ratio, torch.zeros_like(score_ratio)
            )
        return phys_in, score_ratio

    def forward(
        self,
        cls_out: torch.Tensor,
        hand_out: torch.Tensor,
        hand_valid: torch.Tensor,
        masks: torch.Tensor,
        feats: torch.Tensor,
        counts: torch.Tensor,
        *,
        precomputed_phys_in: torch.Tensor | None = None,
        precomputed_score_ratio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``[B, M]`` subset logits; slots ``>= counts`` are masked to ``-1e9``."""
        b, m, _ = feats.shape
        h_slots = hand_out.shape[1]
        dtype = hand_out.dtype
        device = hand_out.device
        masks_i = masks.to(device=device, dtype=torch.int32)
        bit_pos = (
            self._bit_pos[:h_slots]
            if h_slots <= self._bit_pos.numel()
            else torch.arange(h_slots, device=device, dtype=torch.int32)
        )
        m_bin = ((masks_i.unsqueeze(-1) >> bit_pos) & 1).to(dtype=dtype)
        valid_hand = hand_valid.to(device=device, dtype=dtype).unsqueeze(-1)
        hand_h = hand_out.to(dtype=dtype)
        # Algebraically fused sel_sum + keep_sum (2 bmm -> 1 bmm, zero state_dict change):
        #   m_bin @ sel(h) + (valid * (1 - m_bin)) @ keep(h)
        #   = m_bin @ (sel(h) - kh) + sum_i kh_i, where kh = keep(h) * valid.
        kh = self.keep_proj(hand_h) * valid_hand
        net_proj = self.sel_proj(hand_h) - kh
        pool_sum = torch.bmm(m_bin, net_proj) + kh.sum(dim=1, keepdim=True)
        ctx = self.cls_proj(cls_out.to(dtype=dtype)).unsqueeze(1)
        slot_idx = (
            self._slot_idx[:, :m]
            if m <= self._slot_idx.shape[1]
            else torch.arange(m, device=device, dtype=torch.int32).unsqueeze(0)
        )
        counts_i = counts.to(device=device, dtype=torch.int32).reshape(-1, 1)
        valid_mask = slot_idx < counts_i
        if precomputed_phys_in is not None:
            phys_in = precomputed_phys_in.to(device=device, dtype=dtype)
            feats_f = None
        else:
            # Keep col_max / diff / rel_max / is_col_max in fp32 so 1e-6 never underflows bf16.
            feats_f = feats.to(device=device, dtype=torch.float32)
            neg_fill = -1.0e9
            col_max = feats_f.masked_fill(~valid_mask.unsqueeze(-1), neg_fill).amax(
                dim=1, keepdim=True
            )
            col_max = torch.where(
                (counts_i > 0).unsqueeze(-1),
                col_max,
                torch.zeros_like(col_max),
            )
            diff = feats_f - col_max
            if self.is_play:
                assert self._play_scale is not None
                diff = diff * self._play_scale.to(device=device, dtype=torch.float32)
            rel_max = diff.clamp(-5.0, 0.0)
            is_col_max = (
                (feats_f >= col_max - 1.0e-6) & valid_mask.unsqueeze(-1)
            ).to(dtype=torch.float32)
            phys_in = torch.cat([feats_f, rel_max, is_col_max], dim=-1).to(dtype=dtype)
        phys = self.phys_proj(phys_in)
        h = self.norm(pool_sum + ctx + phys)
        logits = self.out(torch.nn.functional.gelu(self.ff(h))).squeeze(-1)
        if logits.shape != (b, m):
            raise ValueError(
                f"subset scorer expected logits shape {(b, m)}, got {tuple(logits.shape)}"
            )
        if self.is_play and self.play_score_prior is not None:
            if precomputed_score_ratio is not None:
                score_ratio = precomputed_score_ratio.to(
                    device=device, dtype=torch.float32
                )
            else:
                if feats_f is None:
                    feats_f = feats.to(device=device, dtype=torch.float32)
                # Pure-physics score ratio in [0, 1]: Rust stores feats[..., 0] as
                # ln(1 + exact_score) / 20 (combat.rs), so exp(16 * (f0 - f0_max)) is
                # ((1 + score) / (1 + max_score)) ** 0.8 over the valid subset slots.
                # v32b/v33b weights were trained with this /20 scale; do not change it.
                f0 = feats_f[..., 0]
                row_max = f0.masked_fill(~valid_mask, -1.0e9).amax(dim=1, keepdim=True)
                row_max = torch.where(
                    (counts_i > 0).reshape(-1, 1),
                    row_max,
                    torch.zeros_like(row_max),
                )
                score_ratio = torch.exp((16.0 * (f0 - row_max)).clamp(min=-20.0, max=0.0))
                score_ratio = torch.where(
                    valid_mask, score_ratio, torch.zeros_like(score_ratio)
                )
            logits = logits + (
                self.play_score_prior.float() * score_ratio
            ).to(device=logits.device, dtype=logits.dtype)
        return logits.masked_fill(~valid_mask, -1.0e9)


class PhysicsSkipResidualMLP(nn.Module):
    """2-layer zero-init residual MLP over the 64d pure-physics summary vector.

    Architecture: Linear(in_dim, 128) -> LayerNorm(128) -> [optional FiLM(ctx)] ->
    GELU -> Linear(128, out_dim, bias=False). Final projection weight (and optional
    FiLM gate) are initialized to exact zero so step-0 warm-start from a linear or
    unconditioned nonlinear physics-skip checkpoint is 0-ULP identical.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 128,
        context_dim: int = 0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.ln = nn.LayerNorm(int(hidden_dim))
        self.context_dim = int(context_dim)
        if self.context_dim > 0:
            self.ctx_film: nn.Linear | None = nn.Linear(
                self.context_dim, int(hidden_dim) * 2
            )
            nn.init.zeros_(self.ctx_film.weight)
            nn.init.zeros_(self.ctx_film.bias)
        else:
            self.ctx_film = None
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(hidden_dim), int(out_dim), bias=False)
        nn.init.zeros_(self.fc2.weight)

    def forward(
        self, x: torch.Tensor, ctx: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.ln(self.fc1(x))
        if self.ctx_film is not None and ctx is not None:
            gamma, beta = self.ctx_film(ctx).chunk(2, dim=-1)
            h = h * (1.0 + gamma) + beta
        return self.fc2(self.act(h))


class BalatroEntityTokenTransformer(nn.Module):
    """Transformer over `GLOBAL + entity-group tokens + context tokens`.

    Default token layout:
      index 0: GLOBAL token (`Linear(global_token_dim, d)` + type embedding; legacy
      checkpoints pass `global_token_dim=181`, current v7 layout uses 186)
      then entity tokens in group order `hand(16), jokers(10), consumables(4), shop(8), pack(5)`,
      followed by singleton context tokens `boss(1), hand_levels(1), deck_summary(1),
      vouchers(1), tags(1)`.
      Each group is projected by its per-group `Linear(D_type, d)` + type embedding +
      per-group slot position embedding + catalog attribute embeddings.

    Legacy 44-token / 47-token checkpoints are supported by passing the checkpoint's
    `token_groups` / `group_dims` / `group_max_slots` / `cat_fields` explicitly (see
    `model_kwargs_from_config`). Context tokens are appended as readout queries whose
    keys are blocked for every attention row, and their trunk outputs are fused back
    into the CLS readout through a `Linear(n_ctx * d, d)`. Masked context tokens
    (`pad_mask=True`, e.g. empty `[VOUCHERS]`/`[TAGS]`) contribute zero to the fusion.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_actions: int = NUM_MACRO_ACTIONS,
        use_bf16_autocast: bool = False,
        use_pos_embedding: bool = True,
        use_catalog_embeddings: bool = True,
        policy_head_mode: str = "phase_multi",
        detach_value_trunk: bool = False,
        global_token_dim: int | None = None,
        token_groups: tuple[str, ...] | list[str] | None = None,
        group_dims: dict[str, int] | None = None,
        group_max_slots: dict[str, int] | None = None,
        cat_fields: tuple[str, ...] | list[str] | None = None,
        context_groups: tuple[str, ...] | list[str] | None = None,
        use_privileged_critic: bool = False,
        priv_dim: int = PRIV_DIM,
        critic_hidden_dim: int = 256,
        enable_subset_scorer: bool = False,
        obs_version: str = DEFAULT_OBS_VERSION,
        context_key_visible: bool | None = None,
        play_score_prior_init: float = 0.0,
        critic_mode: str = "scalar",
        critic_num_bins: int = 51,
        critic_vmin: float = 0.0,
        critic_vmax: float = 1.0,
        critic_sigma_ratio: float = 0.75,
        use_post_readout_queries: bool = False,
        num_readout_queries: int = 4,
        use_split_phase_heads: bool = False,
        readout_fuse_mode: str = "add",
        use_physics_skip: bool = False,
        physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
        physics_summary_version: int = PHYSICS_SUMMARY_VERSION_LEGACY,
        separate_physics_skip_heads: bool = False,
        use_nonlinear_physics_skip: bool = False,
        use_context_conditioned_physics_skip: bool = False,
        use_aux_survival_head: bool = False,
        use_p_win_head: bool = False,
        p_win_trunk_grad_scale: float = 1.0,
        use_mean_pool_readout_skip: bool = False,
        use_l2_readout_skip: bool = False,
        use_phase_readout_adapter: bool = False,
        use_dual_privileged_critic: bool = False,
        use_v41_new_feature_adapter: bool = False,
        v41_new_feature_init_std: float = V41_DEFAULT_NEW_FEATURE_INIT_STD,
        v41_new_feature_init_scale: float = V41_DEFAULT_NEW_FEATURE_INIT_SCALE,
        use_v41_cls_readout: bool = False,
        v41_cls_readout_init_std: float = V41_DEFAULT_CLS_READOUT_INIT_STD,
        v42_readout_mode: str = V42_DEFAULT_READOUT_MODE,
        v42_readout_gate_init: float = V42_DEFAULT_READOUT_GATE_INIT,
        use_v42_decoupled_readout: bool = False,
        use_v42_layer_fused_pma: bool = False,
        v42_pma_pol_queries: int = 4,
        v42_pma_val_queries: int = 4,
        v43_val_l3_grad_scale: float = 1.0,
        use_v43_phase_routed_pma: bool = False,
        use_v43_combat_macro_gate: bool = False,
        use_deck_stake_film: bool = False,
        checkpoint_schema_version: int = 1,
    ) -> None:
        super().__init__()
        layout = obs_layout_for_version(obs_version)
        normalized_version = layout.version
        is_v8 = normalized_version != OBS_VERSION_V7
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        head_dim = d_model // nhead
        if head_dim < 32:
            raise ValueError(
                f"d_model/nhead = {d_model}/{nhead} = {head_dim} must be >= 32"
            )

        if group_max_slots is None and token_groups is None:
            normalized_slots = {str(k): int(v) for k, v in GROUP_MAX_SLOTS.items()}
            normalized_dims = {
                str(k): int(v) for k, v in layout.group_dims.items()
            }
            normalized_groups = tuple(TOKEN_GROUPS)
        else:
            if group_max_slots is None or group_dims is None:
                raise ValueError(
                    "group_dims and group_max_slots must both be provided with custom token_groups"
                )
            normalized_slots = {str(k): int(v) for k, v in group_max_slots.items()}
            normalized_dims = {str(k): int(v) for k, v in group_dims.items()}
            normalized_groups = (
                tuple(str(g) for g in token_groups)
                if token_groups is not None
                else tuple(normalized_slots.keys())
            )
        for name in normalized_groups:
            if name not in normalized_slots or name not in normalized_dims:
                raise ValueError(f"Missing dims/slots for token group {name!r}")
        normalized_cat_fields = tuple(
            str(f) for f in (cat_fields if cat_fields is not None else CAT_FIELDS)
        )
        if len(normalized_cat_fields) != NUM_CAT_FIELDS:
            raise ValueError(
                f"Expected {NUM_CAT_FIELDS} cat fields, got {len(normalized_cat_fields)}"
            )
        if context_groups is None:
            normalized_context = tuple(g for g in normalized_groups if g in CONTEXT_GROUPS)
        else:
            normalized_context = tuple(str(g) for g in context_groups)
        for name in normalized_context:
            if name not in normalized_groups:
                raise ValueError(f"Unknown context group {name!r}")

        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        if (
            isinstance(checkpoint_schema_version, bool)
            or not isinstance(checkpoint_schema_version, int)
            or int(checkpoint_schema_version) not in (1, 2)
        ):
            raise ValueError(
                f"checkpoint_schema_version must be 1 or 2, got {checkpoint_schema_version!r}"
            )
        self.checkpoint_schema_version = int(checkpoint_schema_version)
        self.dropout = float(dropout)
        self.num_actions = int(num_actions)
        self.use_bf16_autocast = bool(use_bf16_autocast)
        self.use_pos_embedding = bool(use_pos_embedding)
        self.use_catalog_embeddings = bool(use_catalog_embeddings)
        if policy_head_mode not in ("single", "phase_multi", "pointer_v1"):
            raise ValueError(f"Unsupported policy_head_mode={policy_head_mode!r}")
        self.policy_head_mode = str(policy_head_mode)
        # When enabled, the value head reads the trunk output with stop-gradient so
        # critic updates cannot move the shared actor representation.
        self.detach_value_trunk = bool(detach_value_trunk)

        self.token_groups = normalized_groups
        self.group_dims = normalized_dims
        self.group_max_slots = normalized_slots
        self.cat_fields = normalized_cat_fields
        self.cat_vocab = tuple(int(CAT_VOCAB[field]) for field in normalized_cat_fields)
        self.context_groups = normalized_context
        self.token_seq_len = 1 + sum(self.group_max_slots[name] for name in self.token_groups)
        if self.token_groups == tuple(TOKEN_GROUPS) and self.token_seq_len != TOKEN_SEQ_LEN:
            raise ValueError(
                f"token layout mismatch: computed seq len {self.token_seq_len} != {TOKEN_SEQ_LEN}"
            )

        self.obs_version = normalized_version
        self.context_key_visible = (
            bool(is_v8) if context_key_visible is None else bool(context_key_visible)
        )
        if global_token_dim is None:
            global_token_dim = layout.global_token_dim
        self.global_token_dim = int(global_token_dim)
        if self.global_token_dim <= 0:
            raise ValueError(f"global_token_dim must be positive, got {self.global_token_dim}")
        self.global_proj = nn.Sequential(
            nn.Linear(self.global_token_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.group_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.group_dims[name], d_model), nn.LayerNorm(d_model)
                )
                for name in self.token_groups
            ]
        )
        # 0 = GLOBAL, 1..N = token_groups order
        self.type_embedding = nn.Embedding(1 + len(self.token_groups), d_model)
        if self.use_pos_embedding:
            self.pos_embeddings = nn.ModuleList(
                [
                    nn.Embedding(self.group_max_slots[name], d_model)
                    for name in self.token_groups
                ]
            )
            for emb in self.pos_embeddings:
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        else:
            self.pos_embeddings = None

        if self.use_catalog_embeddings:
            self.cat_embeddings = nn.ModuleList(
                [nn.Embedding(vocab, d_model, padding_idx=0) for vocab in self.cat_vocab]
            )
            for emb in self.cat_embeddings:
                if emb.padding_idx is not None:
                    nn.init.zeros_(emb.weight[emb.padding_idx])
        else:
            self.cat_embeddings = None

        if self.context_groups:
            self._context_positions_list = self._context_token_positions()
            ctx_slots = len(self._context_positions_list)
            self.context_fuse = nn.Linear(d_model * ctx_slots, d_model)
            nn.init.zeros_(self.context_fuse.weight)
            nn.init.zeros_(self.context_fuse.bias)
            self.register_buffer(
                "_ctx_idx",
                torch.tensor(self._context_positions_list, dtype=torch.long),
                persistent=False,
            )
        else:
            self._context_positions_list = []
            self.context_fuse = None
            self._ctx_idx = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        # Break nn.TransformerEncoder's deepcopy weight symmetry across layers on fresh init.
        for layer in self.encoder.layers:
            if hasattr(layer, "self_attn") and hasattr(
                layer.self_attn, "_reset_parameters"
            ):
                layer.self_attn._reset_parameters()
            if hasattr(layer, "linear1") and hasattr(layer.linear1, "reset_parameters"):
                layer.linear1.reset_parameters()
            if hasattr(layer, "linear2") and hasattr(layer.linear2, "reset_parameters"):
                layer.linear2.reset_parameters()
            if hasattr(layer, "norm1") and hasattr(layer.norm1, "reset_parameters"):
                layer.norm1.reset_parameters()
            if hasattr(layer, "norm2") and hasattr(layer.norm2, "reset_parameters"):
                layer.norm2.reset_parameters()
        self.norm = nn.LayerNorm(d_model)
        self.use_post_readout_queries = bool(use_post_readout_queries)
        self.num_readout_queries = int(num_readout_queries)
        self.readout_fuse_mode = str(readout_fuse_mode or "add")
        if self.readout_fuse_mode not in ("add", "concat"):
            raise ValueError(
                f"readout_fuse_mode must be 'add' or 'concat', got {self.readout_fuse_mode!r}"
            )
        if self.readout_fuse_mode == "concat":
            if not self.use_post_readout_queries:
                raise ValueError(
                    "readout_fuse_mode='concat' requires use_post_readout_queries=True"
                )
            if not bool(use_split_phase_heads):
                raise ValueError(
                    "readout_fuse_mode='concat' requires use_split_phase_heads=True"
                )
        if self.use_post_readout_queries:
            if self.num_readout_queries < 1:
                raise ValueError(
                    f"num_readout_queries must be >= 1, got {self.num_readout_queries}"
                )
            self.readout_queries: nn.Parameter | None = nn.Parameter(
                torch.randn(1, self.num_readout_queries, d_model) * 0.02
            )
            self.readout_attn: nn.MultiheadAttention | None = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True,
            )
            self.readout_norm: nn.LayerNorm | None = nn.LayerNorm(d_model)
            self.readout_proj: nn.Linear | None = nn.Linear(
                self.num_readout_queries * d_model, d_model
            )
            # In 'add' mode, zero-init readout_proj guarantees 0-ULP warm-start.
            # In 'concat' mode, the split heads' upper 256 cols are zero-initialized
            # instead so readout_proj keeps O(1) variance (no dead 0*0 saddle point).
            if self.readout_fuse_mode == "add":
                nn.init.zeros_(self.readout_proj.weight)
                nn.init.zeros_(self.readout_proj.bias)
        else:
            self.readout_queries = None
            self.readout_attn = None
            self.readout_norm = None
            self.readout_proj = None
        self.use_split_phase_heads = bool(use_split_phase_heads)
        self.use_physics_skip = bool(use_physics_skip)
        if isinstance(physics_summary_version, bool) or not isinstance(
            physics_summary_version, int
        ):
            raise ValueError(
                f"physics_summary_version must be int 1|2, got {physics_summary_version!r}"
            )
        if int(physics_summary_version) not in (
            PHYSICS_SUMMARY_VERSION_LEGACY,
            PHYSICS_SUMMARY_VERSION_H3,
        ):
            raise ValueError(
                f"physics_summary_version must be 1 or 2, got {physics_summary_version!r}"
            )
        self.physics_summary_version = int(physics_summary_version)
        ensure_native_physics_summary_support(self.physics_summary_version)
        skip_dim = int(physics_skip_dim) if self.use_physics_skip else 0
        if self.use_physics_skip:
            if policy_head_mode != "pointer_v1" or not self.use_split_phase_heads:
                raise ValueError(
                    "use_physics_skip=True requires policy_head_mode='pointer_v1' and "
                    "use_split_phase_heads=True"
                )
            if skip_dim <= 0 or skip_dim > PHYSICS_SUMMARY_DIM:
                raise ValueError(
                    f"physics_skip_dim must be in 1..{PHYSICS_SUMMARY_DIM}, got {physics_skip_dim}"
                )
        self.physics_skip_dim = skip_dim
        self.separate_physics_skip_heads = bool(separate_physics_skip_heads)
        if self.separate_physics_skip_heads and not self.use_physics_skip:
            raise ValueError(
                "separate_physics_skip_heads=True requires use_physics_skip=True"
            )
        self.use_nonlinear_physics_skip = bool(use_nonlinear_physics_skip)
        if self.use_nonlinear_physics_skip and (
            not self.use_physics_skip or not self.use_split_phase_heads
        ):
            raise ValueError(
                "use_nonlinear_physics_skip=True requires use_physics_skip=True and "
                "use_split_phase_heads=True"
            )
        self.use_context_conditioned_physics_skip = bool(
            use_context_conditioned_physics_skip
        )
        if (
            self.use_context_conditioned_physics_skip
            and not self.use_nonlinear_physics_skip
        ):
            raise ValueError(
                "use_context_conditioned_physics_skip=True requires "
                "use_nonlinear_physics_skip=True"
            )
        self.use_aux_survival_head = bool(use_aux_survival_head)
        self.use_p_win_head = bool(use_p_win_head)
        self.p_win_trunk_grad_scale = float(p_win_trunk_grad_scale)
        self.use_mean_pool_readout_skip = bool(use_mean_pool_readout_skip)
        self.use_l2_readout_skip = bool(use_l2_readout_skip)
        self.use_phase_readout_adapter = bool(use_phase_readout_adapter)
        self.base_head_in_dim = (
            d_model * 2
            if (self.use_post_readout_queries and self.readout_fuse_mode == "concat")
            else d_model
        )
        self.head_in_dim = self.base_head_in_dim + self.physics_skip_dim
        self.use_dual_privileged_critic = bool(use_dual_privileged_critic)
        if self.use_split_phase_heads:
            if policy_head_mode != "pointer_v1":
                raise ValueError(
                    "use_split_phase_heads=True requires policy_head_mode='pointer_v1'"
                )
            if use_privileged_critic and not self.use_dual_privileged_critic:
                raise ValueError(
                    "use_split_phase_heads=True cannot be combined with "
                    "legacy use_privileged_critic=True (use use_dual_privileged_critic=True)"
                )
        if self.use_dual_privileged_critic:
            if policy_head_mode != "pointer_v1" or not self.use_split_phase_heads:
                raise ValueError(
                    "use_dual_privileged_critic=True requires policy_head_mode='pointer_v1' "
                    "and use_split_phase_heads=True"
                )
            if use_privileged_critic:
                raise ValueError(
                    "use_dual_privileged_critic=True is mutually exclusive with "
                    "legacy use_privileged_critic=True"
                )
        self.pointer_action_types = POINTER_NUM_ACTION_TYPES
        self.pointer_entity_seq_len = POINTER_ENTITY_SEQ_LEN
        self.pointer_card_entity_slots = POINTER_CARD_ENTITY_SLOTS
        self.pointer_num_card_entities = POINTER_NUM_CARD_ENTITIES
        self.pointer_card_max_steps = POINTER_CARD_MAX_STEPS
        if self.policy_head_mode == "phase_multi":
            # 1:1 routing with the MLP teacher (`PhaseMultiHeadMaskablePolicy`):
            #   blind_head   <- BlindSelect (phase[0]) + RoundEval (phase[2])
            #   combat_head  <- SelectingHand (phase[1])
            #   shop_head    <- Shop (phase[3])
            #   pack_head    <- PackOpening (phase[4])
            #   action_net   <- GameOver / other fallback
            # All heads share the same 36-way macro-action index space as `single`.
            self.blind_head = nn.Linear(d_model, num_actions)
            self.combat_head = nn.Linear(d_model, num_actions)
            self.shop_head = nn.Linear(d_model, num_actions)
            self.pack_head = nn.Linear(d_model, num_actions)
            self.action_net = nn.Linear(d_model, num_actions)
            for head in (
                self.blind_head,
                self.combat_head,
                self.shop_head,
                self.pack_head,
                self.action_net,
            ):
                nn.init.orthogonal_(head.weight, gain=0.01)
                nn.init.constant_(head.bias, 0.0)
            self.policy_head = None
        elif self.policy_head_mode == "pointer_v1":
            # Two-stage pointer policy: 17-way action type, then an entity pointer
            # over the 49-token trunk (logit_i = q_a^T W_k h_i / sqrt(d) + mask_i),
            # plus an autoregressive hand-card target pointer for selection-taking
            # consumables and pack cards. Play/Discard still use SubsetScorerHead.
            self.policy_head = None
            if self.use_split_phase_heads:
                self.pointer_type_head = None
                if self.separate_physics_skip_heads:
                    self.pointer_type_head_combat: nn.Linear | None = nn.Linear(
                        self.base_head_in_dim, POINTER_NUM_ACTION_TYPES
                    )
                    self.pointer_type_head_shop: nn.Linear | None = nn.Linear(
                        self.base_head_in_dim, POINTER_NUM_ACTION_TYPES
                    )
                    self.pointer_type_skip_combat: nn.Linear | None = nn.Linear(
                        self.physics_skip_dim, POINTER_NUM_ACTION_TYPES, bias=False
                    )
                    self.pointer_type_skip_shop: nn.Linear | None = nn.Linear(
                        self.physics_skip_dim, POINTER_NUM_ACTION_TYPES, bias=False
                    )
                    nn.init.zeros_(self.pointer_type_skip_combat.weight)
                    nn.init.zeros_(self.pointer_type_skip_shop.weight)
                else:
                    self.pointer_type_head_combat = nn.Linear(
                        self.head_in_dim, POINTER_NUM_ACTION_TYPES
                    )
                    self.pointer_type_head_shop = nn.Linear(
                        self.head_in_dim, POINTER_NUM_ACTION_TYPES
                    )
                    self.pointer_type_skip_combat = None
                    self.pointer_type_skip_shop = None
                for _head in (
                    self.pointer_type_head_combat,
                    self.pointer_type_head_shop,
                ):
                    nn.init.orthogonal_(_head.weight, gain=0.01)
                    nn.init.constant_(_head.bias, 0.0)
            else:
                self.pointer_type_head = nn.Linear(d_model, POINTER_NUM_ACTION_TYPES)
                nn.init.orthogonal_(self.pointer_type_head.weight, gain=0.01)
                nn.init.constant_(self.pointer_type_head.bias, 0.0)
                self.pointer_type_head_combat = None
                self.pointer_type_head_shop = None
                self.pointer_type_skip_combat = None
                self.pointer_type_skip_shop = None
            self.pointer_type_embed = nn.Embedding(POINTER_NUM_ACTION_TYPES, d_model)
            nn.init.normal_(self.pointer_type_embed.weight, mean=0.0, std=0.02)
            self.pointer_entity_query = nn.Linear(d_model * 2, d_model)
            self.pointer_entity_key = nn.Linear(d_model, d_model)
            self.pointer_card_query = nn.Linear(d_model * 2, d_model)
            self.pointer_card_key = nn.Linear(d_model, d_model)
            self.pointer_card_val = nn.Linear(d_model, d_model)
            self.pointer_card_prev = nn.Linear(d_model, d_model)
            self.pointer_card_step_embed = nn.Embedding(POINTER_CARD_MAX_STEPS, d_model)
            nn.init.normal_(self.pointer_card_step_embed.weight, mean=0.0, std=0.02)
            self.pointer_card_stop_key = nn.Parameter(torch.randn(d_model) * 0.02)
        else:
            self.policy_head = nn.Linear(d_model, num_actions)
            nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
            nn.init.constant_(self.policy_head.bias, 0.0)
        self.critic_mode = str(critic_mode or "scalar")
        if self.critic_mode not in ("scalar", "hl_gauss"):
            raise ValueError(
                f"critic_mode must be 'scalar' or 'hl_gauss', got {self.critic_mode!r}"
            )
        self.critic_num_bins = int(critic_num_bins)
        self.critic_vmin = float(critic_vmin)
        self.critic_vmax = float(critic_vmax)
        self.value_v_min = float(critic_vmin)
        self.value_v_max = float(critic_vmax)
        self.critic_sigma_ratio = float(critic_sigma_ratio)
        v_out_dim = self.critic_num_bins if self.critic_mode == "hl_gauss" else 1
        if self.critic_mode == "hl_gauss":
            if self.critic_num_bins < 2:
                raise ValueError(f"critic_num_bins must be >= 2, got {self.critic_num_bins}")
            edges = torch.linspace(
                self.critic_vmin, self.critic_vmax, self.critic_num_bins + 1, dtype=torch.float32
            )
            centers = 0.5 * (edges[:-1] + edges[1:])
            if self.use_split_phase_heads:
                self.value_head = None
                if self.separate_physics_skip_heads:
                    self.value_head_combat: nn.Linear | None = nn.Linear(
                        self.base_head_in_dim, v_out_dim
                    )
                    self.value_head_shop: nn.Linear | None = nn.Linear(
                        self.base_head_in_dim, v_out_dim
                    )
                    self.value_skip_combat: nn.Linear | None = nn.Linear(
                        self.physics_skip_dim, v_out_dim, bias=False
                    )
                    self.value_skip_shop: nn.Linear | None = nn.Linear(
                        self.physics_skip_dim, v_out_dim, bias=False
                    )
                    nn.init.zeros_(self.value_skip_combat.weight)
                    nn.init.zeros_(self.value_skip_shop.weight)
                else:
                    self.value_head_combat = nn.Linear(self.head_in_dim, v_out_dim)
                    self.value_head_shop = nn.Linear(self.head_in_dim, v_out_dim)
                    self.value_skip_combat = None
                    self.value_skip_shop = None
                for _vh in (self.value_head_combat, self.value_head_shop):
                    nn.init.normal_(_vh.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(_vh.bias)
            else:
                self.value_head = nn.Linear(d_model, v_out_dim)
                nn.init.normal_(self.value_head.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.value_head.bias)
                self.value_head_combat = None
                self.value_head_shop = None
                self.value_skip_combat = None
                self.value_skip_shop = None
            self.register_buffer("_hl_bin_centers", centers, persistent=False)
        else:
            if self.use_split_phase_heads:
                self.value_head = None
                if self.separate_physics_skip_heads:
                    self.value_head_combat = nn.Linear(self.base_head_in_dim, 1)
                    self.value_head_shop = nn.Linear(self.base_head_in_dim, 1)
                    self.value_skip_combat = nn.Linear(self.physics_skip_dim, 1, bias=False)
                    self.value_skip_shop = nn.Linear(self.physics_skip_dim, 1, bias=False)
                    nn.init.zeros_(self.value_skip_combat.weight)
                    nn.init.zeros_(self.value_skip_shop.weight)
                else:
                    self.value_head_combat = nn.Linear(self.head_in_dim, 1)
                    self.value_head_shop = nn.Linear(self.head_in_dim, 1)
                    self.value_skip_combat = None
                    self.value_skip_shop = None
            else:
                self.value_head = nn.Linear(d_model, 1)
                self.value_head_combat = None
                self.value_head_shop = None
                self.value_skip_combat = None
                self.value_skip_shop = None
        self.p_win_head = nn.Linear(d_model, 1)
        self.ante_head = nn.Linear(d_model, 1)
        # Training-only asymmetric critic reading `[cls_out.detach(), privileged_vec]`.
        # Disabled by default so legacy/Stage-1 checkpoints keep their exact value path.
        self.use_privileged_critic = bool(use_privileged_critic)
        self.priv_dim = int(priv_dim)
        self.critic_hidden_dim = int(critic_hidden_dim)
        if self.use_privileged_critic:
            if self.critic_mode == "hl_gauss":
                raise ValueError(
                    "critic_mode='hl_gauss' cannot be combined with "
                    "use_privileged_critic=True"
                )
            self.critic_mlp: PrivilegedCriticMLP | None = PrivilegedCriticMLP(
                d_model, self.priv_dim, self.critic_hidden_dim
            )
            with torch.no_grad():
                self.critic_mlp.base.weight.copy_(self.value_head.weight)
                self.critic_mlp.base.bias.copy_(self.value_head.bias)
        else:
            self.critic_mlp = None
        if self.use_dual_privileged_critic:
            assert (
                self.value_head_combat is not None
                and self.value_head_shop is not None
            )
            if self.separate_physics_skip_heads:
                assert (
                    self.value_skip_combat is not None
                    and self.value_skip_shop is not None
                )
                self.value_head_priv_combat: nn.Linear | None = nn.Linear(
                    self.base_head_in_dim, v_out_dim
                )
                self.value_head_priv_shop: nn.Linear | None = nn.Linear(
                    self.base_head_in_dim, v_out_dim
                )
                self.value_priv_skip_combat: nn.Linear | None = nn.Linear(
                    self.physics_skip_dim, v_out_dim, bias=False
                )
                self.value_priv_skip_shop: nn.Linear | None = nn.Linear(
                    self.physics_skip_dim, v_out_dim, bias=False
                )
                self.value_priv_extra_combat: nn.Linear | None = nn.Linear(
                    self.priv_dim, v_out_dim, bias=False
                )
                self.value_priv_extra_shop: nn.Linear | None = nn.Linear(
                    self.priv_dim, v_out_dim, bias=False
                )
                with torch.no_grad():
                    self.value_head_priv_combat.weight.copy_(self.value_head_combat.weight)
                    self.value_head_priv_combat.bias.copy_(self.value_head_combat.bias)
                    self.value_head_priv_shop.weight.copy_(self.value_head_shop.weight)
                    self.value_head_priv_shop.bias.copy_(self.value_head_shop.bias)
                    self.value_priv_skip_combat.weight.copy_(self.value_skip_combat.weight)
                    self.value_priv_skip_shop.weight.copy_(self.value_skip_shop.weight)
                    self.value_priv_extra_combat.weight.zero_()
                    self.value_priv_extra_shop.weight.zero_()
            else:
                self.value_head_priv_combat = nn.Linear(
                    self.head_in_dim + self.priv_dim, v_out_dim
                )
                self.value_head_priv_shop = nn.Linear(
                    self.head_in_dim + self.priv_dim, v_out_dim
                )
                self.value_priv_skip_combat = None
                self.value_priv_skip_shop = None
                self.value_priv_extra_combat = None
                self.value_priv_extra_shop = None
                with torch.no_grad():
                    self.value_head_priv_combat.weight[:, : self.head_in_dim].copy_(
                        self.value_head_combat.weight
                    )
                    self.value_head_priv_combat.weight[:, self.head_in_dim :].zero_()
                    self.value_head_priv_combat.bias.copy_(self.value_head_combat.bias)
                    self.value_head_priv_shop.weight[:, : self.head_in_dim].copy_(
                        self.value_head_shop.weight
                    )
                    self.value_head_priv_shop.weight[:, self.head_in_dim :].zero_()
                    self.value_head_priv_shop.bias.copy_(self.value_head_shop.bias)
        else:
            self.value_head_priv_combat = None
            self.value_head_priv_shop = None
            self.value_priv_skip_combat = None
            self.value_priv_skip_shop = None
            self.value_priv_extra_combat = None
            self.value_priv_extra_shop = None

        if self.use_nonlinear_physics_skip:
            ctx_dim = d_model if self.use_context_conditioned_physics_skip else 0
            self.pointer_type_skip_mlp_combat: PhysicsSkipResidualMLP | None = (
                PhysicsSkipResidualMLP(
                    self.physics_skip_dim,
                    POINTER_NUM_ACTION_TYPES,
                    128,
                    context_dim=ctx_dim,
                )
            )
            self.pointer_type_skip_mlp_shop: PhysicsSkipResidualMLP | None = (
                PhysicsSkipResidualMLP(
                    self.physics_skip_dim,
                    POINTER_NUM_ACTION_TYPES,
                    128,
                    context_dim=ctx_dim,
                )
            )
            self.value_skip_mlp_combat: PhysicsSkipResidualMLP | None = (
                PhysicsSkipResidualMLP(
                    self.physics_skip_dim, v_out_dim, 128, context_dim=ctx_dim
                )
            )
            self.value_skip_mlp_shop: PhysicsSkipResidualMLP | None = (
                PhysicsSkipResidualMLP(
                    self.physics_skip_dim, v_out_dim, 128, context_dim=ctx_dim
                )
            )
            if self.use_dual_privileged_critic:
                self.value_priv_skip_mlp_combat: PhysicsSkipResidualMLP | None = (
                    PhysicsSkipResidualMLP(
                        self.physics_skip_dim, v_out_dim, 128, context_dim=ctx_dim
                    )
                )
                self.value_priv_skip_mlp_shop: PhysicsSkipResidualMLP | None = (
                    PhysicsSkipResidualMLP(
                        self.physics_skip_dim, v_out_dim, 128, context_dim=ctx_dim
                    )
                )
            else:
                self.value_priv_skip_mlp_combat = None
                self.value_priv_skip_mlp_shop = None
        else:
            self.pointer_type_skip_mlp_combat = None
            self.pointer_type_skip_mlp_shop = None
            self.value_skip_mlp_combat = None
            self.value_skip_mlp_shop = None
            self.value_priv_skip_mlp_combat = None
            self.value_priv_skip_mlp_shop = None

        if self.use_aux_survival_head:
            self.aux_survival_head: nn.Linear | None = nn.Linear(d_model, 2)
            nn.init.normal_(self.aux_survival_head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.aux_survival_head.bias)
        else:
            self.aux_survival_head = None

        if self.use_mean_pool_readout_skip:
            self.mean_pool_ln: nn.LayerNorm | None = nn.LayerNorm(d_model)
            self.mean_pool_pol_skip: nn.Linear | None = nn.Linear(
                d_model, self.base_head_in_dim, bias=False
            )
            self.mean_pool_val_skip: nn.Linear | None = nn.Linear(
                d_model, self.base_head_in_dim, bias=False
            )
            nn.init.zeros_(self.mean_pool_pol_skip.weight)
            nn.init.zeros_(self.mean_pool_val_skip.weight)
        else:
            self.mean_pool_ln = None
            self.mean_pool_pol_skip = None
            self.mean_pool_val_skip = None

        if self.use_l2_readout_skip:
            self.l2_pool_ln: nn.LayerNorm | None = nn.LayerNorm(d_model)
            self.l2_pool_pol_skip: nn.Linear | None = nn.Linear(
                d_model, self.base_head_in_dim, bias=False
            )
            self.l2_pool_val_skip: nn.Linear | None = nn.Linear(
                d_model, self.base_head_in_dim, bias=False
            )
            nn.init.zeros_(self.l2_pool_pol_skip.weight)
            nn.init.zeros_(self.l2_pool_val_skip.weight)
        else:
            self.l2_pool_ln = None
            self.l2_pool_pol_skip = None
            self.l2_pool_val_skip = None

        if self.use_phase_readout_adapter:
            phase_in_dim = d_model * 2
            self.phase_readout_mp_ln: nn.LayerNorm | None = nn.LayerNorm(d_model)
            self.phase_readout_l2_ln: nn.LayerNorm | None = nn.LayerNorm(d_model)
            self.phase_readout_pol_combat: nn.Linear | None = nn.Linear(
                phase_in_dim, self.base_head_in_dim, bias=False
            )
            self.phase_readout_pol_shop: nn.Linear | None = nn.Linear(
                phase_in_dim, self.base_head_in_dim, bias=False
            )
            self.phase_readout_val_combat: nn.Linear | None = nn.Linear(
                phase_in_dim, self.base_head_in_dim, bias=False
            )
            self.phase_readout_val_shop: nn.Linear | None = nn.Linear(
                phase_in_dim, self.base_head_in_dim, bias=False
            )
            for _pa in (
                self.phase_readout_pol_combat,
                self.phase_readout_pol_shop,
                self.phase_readout_val_combat,
                self.phase_readout_val_shop,
            ):
                nn.init.zeros_(_pa.weight)
        else:
            self.phase_readout_mp_ln = None
            self.phase_readout_l2_ln = None
            self.phase_readout_pol_combat = None
            self.phase_readout_pol_shop = None
            self.phase_readout_val_combat = None
            self.phase_readout_val_shop = None

        self.use_v41_new_feature_adapter = bool(use_v41_new_feature_adapter)
        self.v41_new_feature_init_std = float(v41_new_feature_init_std)
        if (
            not math.isfinite(self.v41_new_feature_init_std)
            or self.v41_new_feature_init_std < 0.0
        ):
            raise ValueError(
                "v41_new_feature_init_std must be finite and >= 0, got "
                f"{v41_new_feature_init_std!r}"
            )
        self.v41_new_feature_init_scale = float(v41_new_feature_init_scale)
        if (
            not math.isfinite(self.v41_new_feature_init_scale)
            or self.v41_new_feature_init_scale < 0.0
        ):
            raise ValueError(
                "v41_new_feature_init_scale must be finite and >= 0, got "
                f"{v41_new_feature_init_scale!r}"
            )
        self._v41_new_feature_blocks = v41_new_feature_block_specs(self)
        if self.use_v41_new_feature_adapter:
            if normalized_version not in (OBS_VERSION_V10, OBS_VERSION_V11):
                raise ValueError(
                    "use_v41_new_feature_adapter=True requires "
                    "obs_version v10_zero_drop or v11_zero_drop_p2"
                )
            if not self._v41_new_feature_blocks:
                raise ValueError(
                    "use_v41_new_feature_adapter=True found no v10/v11 appended "
                    "feature blocks in the model layout"
                )
            group_blocks = [
                b for b in self._v41_new_feature_blocks if b["kind"] == "group"
            ]
            global_blocks = [
                b for b in self._v41_new_feature_blocks if b["kind"] == "global"
            ]
            if group_blocks:
                self.new_feat_group_projs: nn.ModuleDict | None = nn.ModuleDict(
                    {
                        str(b["group"]): nn.Linear(
                            int(b["width"]), d_model, bias=False
                        )
                        for b in group_blocks
                    }
                )
                for mod in self.new_feat_group_projs.values():
                    nn.init.normal_(
                        mod.weight, mean=0.0, std=self.v41_new_feature_init_std
                    )
            else:
                self.new_feat_group_projs = None
            if global_blocks:
                global_block = global_blocks[0]
                self.new_feat_global_proj: nn.Linear | None = nn.Linear(
                    int(global_block["width"]), d_model, bias=False
                )
                nn.init.normal_(
                    self.new_feat_global_proj.weight,
                    mean=0.0,
                    std=self.v41_new_feature_init_std,
                )
            else:
                self.new_feat_global_proj = None
        else:
            self.new_feat_group_projs = None
            self.new_feat_global_proj = None
        mode_v42 = normalize_v42_readout_mode(v42_readout_mode)
        gate_init_v42 = float(v42_readout_gate_init)
        if not math.isfinite(gate_init_v42):
            raise ValueError(
                f"v42_readout_gate_init must be finite, got {v42_readout_gate_init!r}"
            )
        self.v42_readout_mode = mode_v42
        self.v42_readout_gate_init = gate_init_v42
        self.use_v42_decoupled_readout = bool(use_v42_decoupled_readout)
        self.use_v42_layer_fused_pma = bool(use_v42_layer_fused_pma)
        self.v42_pma_pol_queries = int(v42_pma_pol_queries)
        self.v42_pma_val_queries = int(v42_pma_val_queries)
        val_l3_scale = float(v43_val_l3_grad_scale)
        if (
            isinstance(v43_val_l3_grad_scale, bool)
            or not math.isfinite(val_l3_scale)
            or val_l3_scale < 0.0
            or val_l3_scale > 1.0
        ):
            raise ValueError(
                "v43_val_l3_grad_scale must be finite and in [0.0, 1.0], got "
                f"{v43_val_l3_grad_scale!r}"
            )
        self.v43_val_l3_grad_scale = val_l3_scale
        self.use_v43_phase_routed_pma = bool(use_v43_phase_routed_pma)
        self.use_v43_combat_macro_gate = bool(use_v43_combat_macro_gate)
        self.use_deck_stake_film = bool(use_deck_stake_film)
        if self.use_deck_stake_film and self.global_token_dim < GLOBAL_TOKEN_DIM_V10:
            raise ValueError(
                "use_deck_stake_film=True requires global_token_dim >= "
                f"{GLOBAL_TOKEN_DIM_V10} "
                f"(v9_all_deck/v10_zero_drop/v11_zero_drop_p2), got {self.global_token_dim}"
            )
        if self.use_v43_phase_routed_pma and not self.use_v42_layer_fused_pma:
            raise ValueError(
                "use_v43_phase_routed_pma=True requires use_v42_layer_fused_pma=True"
            )
        if self.use_v43_combat_macro_gate:
            if self.policy_head_mode != "pointer_v1":
                raise ValueError(
                    "use_v43_combat_macro_gate=True requires policy_head_mode='pointer_v1'"
                )
            if not self.use_split_phase_heads:
                raise ValueError(
                    "use_v43_combat_macro_gate=True requires use_split_phase_heads=True"
                )
            if not self.use_physics_skip or self.physics_skip_dim <= 0:
                raise ValueError(
                    "use_v43_combat_macro_gate=True requires use_physics_skip=True "
                    "with physics_skip_dim > 0"
                )
        if self.use_v42_layer_fused_pma:
            if (
                isinstance(v42_pma_pol_queries, bool)
                or self.v42_pma_pol_queries < 1
            ):
                raise ValueError(
                    "v42_pma_pol_queries must be >= 1 when use_v42_layer_fused_pma=True, "
                    f"got {v42_pma_pol_queries!r}"
                )
            if (
                isinstance(v42_pma_val_queries, bool)
                or self.v42_pma_val_queries < 1
            ):
                raise ValueError(
                    "v42_pma_val_queries must be >= 1 when use_v42_layer_fused_pma=True, "
                    f"got {v42_pma_val_queries!r}"
                )
        # Decoupled readout reuses the V41 multi-layer pooled branch; auto-enable
        # the V41 readout taps when decoupled so the model never silently drops it.
        self.use_v41_cls_readout = (
            bool(use_v41_cls_readout)
            or (
                (self.v42_readout_mode != "legacy")
                and not self.use_v42_layer_fused_pma
            )
            or self.use_v42_decoupled_readout
        )
        self.v41_cls_readout_init_std = float(v41_cls_readout_init_std)
        if (
            not math.isfinite(self.v41_cls_readout_init_std)
            or self.v41_cls_readout_init_std < 0.0
        ):
            raise ValueError(
                "v41_cls_readout_init_std must be finite and >= 0, got "
                f"{v41_cls_readout_init_std!r}"
            )
        self.pol_readout_proj: nn.Linear | None = None
        self.val_readout_proj: nn.Linear | None = None
        if self.use_v41_cls_readout:
            self._v41_cls_readout_tap_indices = tuple(
                range(min(3, max(0, self.num_layers - 1)))
            )
            self._v41_cls_readout_levels = len(self._v41_cls_readout_tap_indices) + 1
            v41_cls_in_dim = self._v41_cls_readout_levels * 2 * d_model
            self.v41_cls_readout_ln: nn.LayerNorm | None = nn.LayerNorm(
                v41_cls_in_dim
            )

            def _init_v41_cls_proj(proj: nn.Linear) -> None:
                if (
                    self.v42_readout_mode == "replace"
                    and self.v41_cls_readout_init_std <= 0.0
                ):
                    nn.init.xavier_normal_(proj.weight, gain=0.5)
                elif (
                    self.v42_readout_mode == "balance_gate"
                    and self.v41_cls_readout_init_std <= 0.0
                ):
                    nn.init.normal_(proj.weight, mean=0.0, std=0.02)
                else:
                    nn.init.normal_(
                        proj.weight,
                        mean=0.0,
                        std=self.v41_cls_readout_init_std,
                    )
                nn.init.zeros_(proj.bias)

            if self.use_v42_decoupled_readout:
                # One shared 2048->LN, then independent Policy/Value 256d projections.
                self.v41_cls_readout_proj = None
                self.pol_readout_proj = nn.Linear(v41_cls_in_dim, d_model)
                self.val_readout_proj = nn.Linear(v41_cls_in_dim, d_model)
                _init_v41_cls_proj(self.pol_readout_proj)
                _init_v41_cls_proj(self.val_readout_proj)
            else:
                self.v41_cls_readout_proj = nn.Linear(v41_cls_in_dim, d_model)
                _init_v41_cls_proj(self.v41_cls_readout_proj)
        else:
            self._v41_cls_readout_tap_indices = ()
            self._v41_cls_readout_levels = 0
            self.v41_cls_readout_ln = None
            self.v41_cls_readout_proj = None
        self.v42_layer_mix_logits: nn.Parameter | None = None
        self.v42_pol_pma_queries: nn.Parameter | None = None
        self.v42_pol_pma_attn: nn.MultiheadAttention | None = None
        self.v42_pol_pma_norm: nn.LayerNorm | None = None
        self.v42_pol_pma_proj: nn.Linear | None = None
        self.v42_val_pma_queries: nn.Parameter | None = None
        self.v42_val_pma_attn: nn.MultiheadAttention | None = None
        self.v42_val_pma_norm: nn.LayerNorm | None = None
        self.v42_val_pma_proj: nn.Linear | None = None
        if self.use_v42_layer_fused_pma:
            k_pol = self.v42_pma_pol_queries
            k_val = self.v42_pma_val_queries
            self.v42_layer_mix_logits = nn.Parameter(
                torch.zeros(self.num_layers, dtype=torch.float32)
            )
            self.v42_pol_pma_queries = nn.Parameter(
                torch.randn(1, k_pol, d_model) * 0.02
            )
            self.v42_pol_pma_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=nhead,
                dropout=0.0,
                batch_first=True,
            )
            self.v42_pol_pma_norm = nn.LayerNorm(d_model)
            self.v42_pol_pma_proj = nn.Linear(k_pol * d_model, d_model)
            self.v42_val_pma_queries = nn.Parameter(
                torch.randn(1, k_val, d_model) * 0.02
            )
            self.v42_val_pma_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=nhead,
                dropout=0.0,
                batch_first=True,
            )
            self.v42_val_pma_norm = nn.LayerNorm(d_model)
            self.v42_val_pma_proj = nn.Linear(k_val * d_model, d_model)

            def _init_v42_pma_proj(proj: nn.Linear) -> None:
                if self.v42_readout_mode == "balance_gate":
                    nn.init.normal_(proj.weight, mean=0.0, std=0.02)
                else:
                    nn.init.xavier_normal_(proj.weight, gain=0.5)
                nn.init.zeros_(proj.bias)

            _init_v42_pma_proj(self.v42_pol_pma_proj)
            _init_v42_pma_proj(self.v42_val_pma_proj)

        self.v43_pol_pma_queries_shop: nn.Parameter | None = None
        if self.use_v43_phase_routed_pma:
            self.v43_pol_pma_queries_shop = nn.Parameter(
                torch.randn(1, self.v42_pma_pol_queries, d_model) * 0.02
            )

        self.v43_combat_macro_gate: nn.Sequential | None = None
        self.v43_combat_macro_gate_scale: nn.Parameter | None = None
        if self.use_v43_combat_macro_gate:
            self.v43_combat_macro_gate = nn.Sequential(
                nn.LayerNorm(self.physics_skip_dim),
                nn.Linear(self.physics_skip_dim, 64),
                nn.SiLU(),
                nn.Linear(64, POINTER_NUM_ACTION_TYPES),
            )
            final_lin = self.v43_combat_macro_gate[-1]
            nn.init.zeros_(final_lin.weight)
            nn.init.zeros_(final_lin.bias)
            self.v43_combat_macro_gate_scale = nn.Parameter(
                torch.ones(POINTER_NUM_ACTION_TYPES, dtype=torch.float32)
            )

        self.deck_stake_film: nn.Sequential | None = None
        if self.use_deck_stake_film:
            self.deck_stake_film = nn.Sequential(
                nn.Linear(27, 64),
                nn.SiLU(),
                nn.Linear(64, 4 * self.d_model),
            )
            nn.init.zeros_(self.deck_stake_film[2].weight)
            nn.init.zeros_(self.deck_stake_film[2].bias)

        self.v42_readout_gate: nn.Parameter | None = None
        self.v42_pol_readout_gate: nn.Parameter | None = None
        self.v42_val_readout_gate: nn.Parameter | None = None
        if self.v42_readout_mode == "balance_gate":
            if self.use_v42_decoupled_readout or self.use_v42_layer_fused_pma:
                self.v42_pol_readout_gate = nn.Parameter(
                    torch.full(
                        (int(d_model),),
                        self.v42_readout_gate_init,
                        dtype=torch.float32,
                    )
                )
                self.v42_val_readout_gate = nn.Parameter(
                    torch.full(
                        (int(d_model),),
                        self.v42_readout_gate_init,
                        dtype=torch.float32,
                    )
                )
            else:
                self.v42_readout_gate = nn.Parameter(
                    torch.full(
                        (int(d_model),),
                        self.v42_readout_gate_init,
                        dtype=torch.float32,
                    )
                )

        if self.use_p_win_head:
            self.p_win_calib_head: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(self.head_in_dim),
                nn.Linear(self.head_in_dim, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.p_win_calib_head[-1].weight)
            nn.init.zeros_(self.p_win_calib_head[-1].bias)
        else:
            self.p_win_calib_head = None

        self.enable_subset_scorer = bool(enable_subset_scorer)
        if "hand" in self.token_groups:
            self._hand_start = 1 + sum(
                self.group_max_slots[name]
                for name in self.token_groups[: self.token_groups.index("hand")]
            )
            self._hand_slots = int(self.group_max_slots["hand"])
        else:
            self._hand_start = 1
            self._hand_slots = 0
        if self.policy_head_mode == "pointer_v1":
            # Pointer metadata is defined over absolute token slots 1..43 in a 49-token
            # sequence (hand 1..16, jokers 17..26, consumables 27..30, shop 31..38,
            # pack 39..43). Require the canonical layout.
            offsets: dict[str, int] = {}
            cursor = 1
            for name in self.token_groups:
                offsets[name] = cursor
                cursor += self.group_max_slots[name]
            expected = {
                "hand": (1, 16),
                "jokers": (17, 10),
                "consumables": (27, 4),
                "shop": (31, 8),
                "pack": (39, 5),
            }
            for name, (start, slots) in expected.items():
                if (
                    name not in offsets
                    or offsets[name] != start
                    or self.group_max_slots[name] != slots
                ):
                    raise ValueError(
                        f"pointer_v1 requires canonical token group {name!r} at "
                        f"slots {start}..{start + slots - 1}"
                    )
            if self.token_seq_len < POINTER_ENTITY_SEQ_LEN:
                raise ValueError(
                    f"pointer_v1 requires at least {POINTER_ENTITY_SEQ_LEN} tokens, "
                    f"got {self.token_seq_len}"
                )
            if not self.enable_subset_scorer:
                raise ValueError("pointer_v1 requires enable_subset_scorer=True")
        if self.enable_subset_scorer:
            if self._hand_slots <= 0:
                raise ValueError("enable_subset_scorer requires a 'hand' token group")
            if self._hand_slots > 16:
                raise ValueError(
                    f"enable_subset_scorer supports at most 16 hand slots, got {self._hand_slots}"
                )
            self.play_score_prior_init = float(play_score_prior_init)
            if (
                not math.isfinite(self.play_score_prior_init)
                or self.play_score_prior_init < 0.0
            ):
                raise ValueError(
                    f"play_score_prior_init must be finite and >= 0, got {play_score_prior_init}"
                )
            self.play_scorer = SubsetScorerHead(
                d_model=d_model,
                is_play=True,
                play_score_prior_init=self.play_score_prior_init,
            )
            self.disc_scorer = SubsetScorerHead(d_model=d_model, is_play=False)
        else:
            self.play_scorer = None
            self.disc_scorer = None

        if self.pos_embeddings is not None:
            for name in self.token_groups:
                self.register_buffer(
                    f"_pos_idx_{name}",
                    torch.arange(self.group_max_slots[name], dtype=torch.long),
                    persistent=False,
                )
        # Non-persistent bit-position/weight buffers for pointer card-target masks.
        _card_bit_pos = torch.arange(16, dtype=torch.long)
        self.register_buffer("_card_bit_pos", _card_bit_pos, persistent=False)
        self.register_buffer(
            "_hand_bit_weights",
            torch.bitwise_left_shift(torch.ones(16, dtype=torch.long), _card_bit_pos),
            persistent=False,
        )
        _card_bit_masks = torch.bitwise_left_shift(
            torch.ones(16, dtype=torch.long), _card_bit_pos
        )
        self.register_buffer("_card_bit_masks", _card_bit_masks, persistent=False)
        self.register_buffer(
            "_card_neg_one",
            torch.full((1, 16), -1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_card_suffix_masks",
            torch.tensor(
                [0xFFFF ^ ((1 << i) - 1) for i in range(16)],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_card_above_masks",
            torch.tensor(
                [(0xFFFF ^ ((1 << i) - 1)) & ~(1 << i) for i in range(16)],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_card_popcount",
            torch.tensor([bin(i).count("1") for i in range(65536)], dtype=torch.int32),
            persistent=False,
        )
        _stop_only_row = torch.zeros(
            POINTER_CARD_STOP_INDEX + 1, dtype=torch.bool
        )
        _stop_only_row[POINTER_CARD_STOP_INDEX] = True
        self.register_buffer(
            "_card_stop_only_row", _stop_only_row, persistent=False
        )
        self.register_buffer(
            "_card_one_long", torch.ones((), dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_card_zero_long", torch.zeros((), dtype=torch.long), persistent=False
        )

    def _attribute_sum(self, cat_ids: torch.Tensor) -> torch.Tensor:
        # cat_ids: [B, entity_slots, NUM_CAT_FIELDS]
        assert self.cat_embeddings is not None
        dtype = self.global_proj[0].weight.dtype
        out = self.cat_embeddings[0](cat_ids[..., 0]).to(dtype=dtype)
        for i in range(1, len(self.cat_embeddings)):
            out = out + self.cat_embeddings[i](cat_ids[..., i])
        return out

    def _context_token_positions(self) -> list[int]:
        positions: list[int] = []
        offset = 1
        for name in self.token_groups:
            slots = self.group_max_slots[name]
            if name in self.context_groups:
                positions.extend(range(offset, offset + slots))
            offset += slots
        return positions

    def _context_key_mask(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Block context key columns so the trunk stays identical to the 44-token model.

        Context positions still act as queries (they attend over the old tokens) and their
        trunk outputs are injected into the CLS readout via the zero-initialized
        `context_fuse` projection.
        """
        seq_len = self.token_seq_len
        mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
        if self._context_positions_list:
            pos_t = torch.tensor(self._context_positions_list, dtype=torch.long, device=device)
            mask[:, pos_t] = -1.0e4
        return mask

    def encode_sequence(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        cls_out, _, _, _, _ = self._encode_sequence_impl(
            global_feats, group_feats, cat_ids, pad_mask
        )
        return cls_out

    def encode_hand_context(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return the encoder outputs needed by the card-selection heads.

        ``(cls_out, hand_out, hand_pad_mask, encoded, full_pad_mask)``. Used by the
        frozen-encoder BC warm-up so mini-batches can be replayed through only the
        2-layer card decoder.
        """
        return self._encode_sequence_impl(global_feats, group_feats, cat_ids, pad_mask)

    def _compute_post_readout_queries(
        self, encoded: torch.Tensor, full_pad_mask: torch.Tensor
    ) -> torch.Tensor:
        assert (
            self.readout_queries is not None
            and self.readout_attn is not None
            and self.readout_norm is not None
            and self.readout_proj is not None
        )
        kv = encoded[:, 1:, :].to(dtype=self.readout_queries.dtype)
        kpm = full_pad_mask[:, 1:]
        all_pad = kpm.all(dim=1)
        # Avoid host sync (.item()) on all devices by unconditionally protecting empty rows.
        kpm_safe = torch.where(
            all_pad.unsqueeze(1)
            & (torch.arange(kpm.shape[1], device=kpm.device).unsqueeze(0) == 0),
            torch.zeros_like(kpm),
            kpm,
        )
        q = self.readout_queries.expand(kv.shape[0], -1, -1)
        q_out, _ = self.readout_attn(
            q, kv, kv, key_padding_mask=kpm_safe, need_weights=False
        )
        q_out = torch.where(
            all_pad.view(-1, 1, 1), torch.zeros_like(q_out), q_out
        )
        q_flat = self.readout_norm(q_out).reshape(kv.shape[0], -1)
        return self.readout_proj(q_flat)

    def _compute_v41_cls_readout(
        self,
        tap_hidden: list[torch.Tensor],
        encoded: torch.Tensor,
        full_pad_mask: torch.Tensor,
        *,
        normalize_branches: bool = False,
    ) -> torch.Tensor:
        """Masked Mean+Max residual readout over L0..L2 taps + final L3 tokens."""
        assert (
            self.v41_cls_readout_ln is not None
            and self.v41_cls_readout_proj is not None
        )
        dtype = encoded.dtype
        token_valid = ~full_pad_mask[:, 1:].to(dtype=torch.bool)
        ln_norm_shape = tuple(int(d) for d in self.v41_cls_readout_ln.normalized_shape)
        ln_eps = float(self.v41_cls_readout_ln.eps)
        # Keep pooling, optional branch LayerNorm, readout LayerNorm, and projection
        # strictly in fp32 even under outer bf16 autocast (0-ULP identical in fp32).
        with torch.amp.autocast(device_type=encoded.device.type, enabled=False):
            if token_valid.shape[1] <= 0:
                pooled = torch.zeros(
                    encoded.shape[0],
                    int(self.v41_cls_readout_proj.in_features),
                    dtype=torch.float32,
                    device=encoded.device,
                )
            else:
                valid_f = token_valid.to(dtype=torch.float32).unsqueeze(-1)
                denom = valid_f.sum(dim=1).clamp(min=1.0)
                has_valid = token_valid.any(dim=1, keepdim=True)
                pool_parts: list[torch.Tensor] = []
                for hidden in [*tap_hidden, encoded]:
                    ent = hidden[:, 1:, :].float()
                    mean_pool = (ent * valid_f).sum(dim=1) / denom
                    max_pool = ent.masked_fill(~token_valid.unsqueeze(-1), -1.0e9).amax(
                        dim=1
                    )
                    max_pool = torch.where(has_valid, max_pool, torch.zeros_like(max_pool))
                    if normalize_branches:
                        mean_pool = F.layer_norm(mean_pool, (mean_pool.shape[-1],))
                        max_pool = F.layer_norm(max_pool, (max_pool.shape[-1],))
                    pool_parts.append(mean_pool)
                    pool_parts.append(max_pool)
                pooled = torch.cat(pool_parts, dim=-1)
            ln_w = (
                self.v41_cls_readout_ln.weight.float()
                if self.v41_cls_readout_ln.weight is not None
                else None
            )
            ln_b = (
                self.v41_cls_readout_ln.bias.float()
                if self.v41_cls_readout_ln.bias is not None
                else None
            )
            ln_out = F.layer_norm(pooled, ln_norm_shape, ln_w, ln_b, ln_eps)
            proj_b = (
                self.v41_cls_readout_proj.bias.float()
                if self.v41_cls_readout_proj.bias is not None
                else None
            )
            proj_out = F.linear(
                ln_out,
                self.v41_cls_readout_proj.weight.float(),
                proj_b,
            )
        return proj_out.to(dtype=dtype)

    def _compute_v41_decoupled_readouts(
        self,
        tap_hidden: list[torch.Tensor],
        encoded: torch.Tensor,
        full_pad_mask: torch.Tensor,
        *,
        normalize_branches: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared 2048d pooled LN -> independent Policy/Value 256d readouts."""
        assert (
            self.v41_cls_readout_ln is not None
            and self.pol_readout_proj is not None
            and self.val_readout_proj is not None
        )
        dtype = encoded.dtype
        token_valid = ~full_pad_mask[:, 1:].to(dtype=torch.bool)
        if token_valid.shape[1] <= 0:
            pooled = torch.zeros(
                encoded.shape[0],
                int(self.pol_readout_proj.in_features),
                dtype=torch.float32,
                device=encoded.device,
            )
        else:
            valid_f = token_valid.to(dtype=torch.float32).unsqueeze(-1)
            denom = valid_f.sum(dim=1).clamp(min=1.0)
            has_valid = token_valid.any(dim=1, keepdim=True)
            pool_parts: list[torch.Tensor] = []
            for hidden in [*tap_hidden, encoded]:
                ent = hidden[:, 1:, :].float()
                mean_pool = (ent * valid_f).sum(dim=1) / denom
                max_pool = ent.masked_fill(~token_valid.unsqueeze(-1), -1.0e9).amax(
                    dim=1
                )
                max_pool = torch.where(has_valid, max_pool, torch.zeros_like(max_pool))
                if normalize_branches:
                    mean_pool = F.layer_norm(mean_pool, (mean_pool.shape[-1],))
                    max_pool = F.layer_norm(max_pool, (max_pool.shape[-1],))
                pool_parts.append(mean_pool)
                pool_parts.append(max_pool)
            pooled = torch.cat(pool_parts, dim=-1)
        ln_norm_shape = tuple(int(d) for d in self.v41_cls_readout_ln.normalized_shape)
        ln_eps = float(self.v41_cls_readout_ln.eps)
        # Keep shared LayerNorm + both projections in fp32 even under bf16 autocast.
        with torch.amp.autocast(device_type=encoded.device.type, enabled=False):
            ln_w = (
                self.v41_cls_readout_ln.weight.float()
                if self.v41_cls_readout_ln.weight is not None
                else None
            )
            ln_b = (
                self.v41_cls_readout_ln.bias.float()
                if self.v41_cls_readout_ln.bias is not None
                else None
            )
            ln_out = F.layer_norm(pooled, ln_norm_shape, ln_w, ln_b, ln_eps)
            # Invoke the nn.Linear modules directly so forward hooks (telemetry:
            # v42_readout_branch_norms) observe the actual projected branch outputs.
            pol_out = self.pol_readout_proj(ln_out)
            val_out = self.val_readout_proj(ln_out)
        return pol_out.to(dtype=dtype), val_out.to(dtype=dtype)

    @staticmethod
    def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
        if scale >= 1.0:
            return x
        if scale <= 0.0:
            return x.detach()
        return x * scale + x.detach() * (1.0 - scale)

    def _compute_v42_layer_fused_pma(
        self,
        layer_outputs: list[torch.Tensor],
        full_pad_mask: torch.Tensor,
        *,
        out_dtype: torch.dtype,
        is_combat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer-fused entity tokens -> decoupled Policy & Value PMA readouts (fp32)."""
        assert (
            self.v42_layer_mix_logits is not None
            and self.v42_pol_pma_queries is not None
            and self.v42_pol_pma_attn is not None
            and self.v42_pol_pma_norm is not None
            and self.v42_pol_pma_proj is not None
            and self.v42_val_pma_queries is not None
            and self.v42_val_pma_attn is not None
            and self.v42_val_pma_norm is not None
            and self.v42_val_pma_proj is not None
        )
        if len(layer_outputs) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} layer outputs, got {len(layer_outputs)}"
            )
        bsz = int(full_pad_mask.shape[0])
        device = full_pad_mask.device
        kpm = full_pad_mask[:, 1:].to(dtype=torch.bool)
        if kpm.shape[1] <= 0:
            zeros = torch.zeros(bsz, self.d_model, dtype=out_dtype, device=device)
            return zeros, zeros.clone()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            weights = F.softmax(self.v42_layer_mix_logits.float(), dim=0)
            isolate_val_l3 = self.v43_val_l3_grad_scale < 1.0
            h_fused = torch.zeros(
                bsz,
                kpm.shape[1],
                self.d_model,
                dtype=torch.float32,
                device=device,
            )
            h_fused_val: torch.Tensor | None = (
                torch.zeros_like(h_fused) if isolate_val_l3 else None
            )
            last_li = len(layer_outputs) - 1
            for li, h_l in enumerate(layer_outputs):
                ent_norm = F.layer_norm(h_l[:, 1:, :].float(), (self.d_model,))
                term = weights[li] * ent_norm
                h_fused = h_fused + term
                if h_fused_val is not None:
                    if li == last_li:
                        val_ent = self._scale_grad(
                            ent_norm, self.v43_val_l3_grad_scale
                        )
                        h_fused_val = h_fused_val + weights[li] * val_ent
                    else:
                        h_fused_val = h_fused_val + term
            valid_f = (~kpm).to(dtype=torch.float32).unsqueeze(-1)
            h_fused = h_fused * valid_f
            val_keys = (h_fused_val * valid_f) if h_fused_val is not None else h_fused
            all_pad = kpm.all(dim=1)
            arange = torch.arange(kpm.shape[1], device=device).unsqueeze(0)
            kpm_safe = torch.where(
                all_pad.unsqueeze(1) & (arange == 0),
                torch.zeros_like(kpm),
                kpm,
            )
            q_pol_combat = self.v42_pol_pma_queries.float().expand(bsz, -1, -1)
            if self.v43_pol_pma_queries_shop is not None and is_combat is not None:
                q_pol_shop = self.v43_pol_pma_queries_shop.float().expand(bsz, -1, -1)
                q_pol = torch.where(
                    is_combat.to(dtype=torch.bool).view(bsz, 1, 1),
                    q_pol_combat,
                    q_pol_shop,
                )
            else:
                q_pol = q_pol_combat
            q_val = self.v42_val_pma_queries.float().expand(bsz, -1, -1)
            pol_attn_out, _ = self.v42_pol_pma_attn(
                q_pol, h_fused, h_fused, key_padding_mask=kpm_safe, need_weights=False
            )
            val_attn_out, _ = self.v42_val_pma_attn(
                q_val, val_keys, val_keys, key_padding_mask=kpm_safe, need_weights=False
            )
            zero_mask = all_pad.view(-1, 1, 1)
            pol_attn_out = torch.where(
                zero_mask, torch.zeros_like(pol_attn_out), pol_attn_out
            )
            val_attn_out = torch.where(
                zero_mask, torch.zeros_like(val_attn_out), val_attn_out
            )
            pol_flat = self.v42_pol_pma_norm(pol_attn_out).reshape(bsz, -1)
            val_flat = self.v42_val_pma_norm(val_attn_out).reshape(bsz, -1)
            pol_out = self.v42_pol_pma_proj(pol_flat)
            val_out = self.v42_val_pma_proj(val_flat)
        return pol_out.to(dtype=out_dtype), val_out.to(dtype=out_dtype)

    def _encode_sequence_with_readouts(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Return policy/value readouts plus shared encoded tensors.

        Tuple: ``(pol_cls, pol_head_in, val_cls, val_head_in, query_readout,
        hand_out, hand_pad_mask, encoded, full_pad_mask, l2_encoded)``.
        When decoupled readout is disabled, policy and value entries are identical
        tensors and the exact legacy operation order is preserved.
        """
        (
            pol_cls,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            l2_encoded,
            val_cls,
        ) = self._encode_sequence_raw_full(
            global_feats, group_feats, cat_ids, pad_mask
        )
        query_readout: torch.Tensor | None = None
        is_decoupled = self.use_v42_decoupled_readout or self.use_v42_layer_fused_pma
        if self.use_post_readout_queries:
            query_readout = self._compute_post_readout_queries(
                encoded, full_pad_mask
            ).to(dtype=pol_cls.dtype)
            if self.readout_fuse_mode == "concat":
                pol_head_in = torch.cat([pol_cls, query_readout], dim=-1)
                if is_decoupled:
                    val_head_in = torch.cat([val_cls, query_readout], dim=-1)
                else:
                    val_head_in = pol_head_in
            else:
                pol_cls = pol_cls + query_readout
                pol_head_in = pol_cls
                if is_decoupled:
                    val_cls = val_cls + query_readout
                    val_head_in = val_cls
                else:
                    val_cls = pol_cls
                    val_head_in = pol_cls
        else:
            pol_head_in = pol_cls
            if is_decoupled:
                val_head_in = val_cls
            else:
                val_cls = pol_cls
                val_head_in = pol_cls
        return (
            pol_cls,
            pol_head_in,
            val_cls,
            val_head_in,
            query_readout,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            l2_encoded,
        )

    def _encode_sequence_with_readout(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        (
            pol_cls,
            pol_head_in,
            _val_cls,
            _val_head_in,
            query_readout,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            l2_encoded,
        ) = self._encode_sequence_with_readouts(
            global_feats, group_feats, cat_ids, pad_mask
        )
        return (
            pol_cls,
            pol_head_in,
            query_readout,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            l2_encoded,
        )

    def _encode_sequence_impl(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        (
            cls_out,
            _head_in,
            _qro,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            _l2_enc,
        ) = self._encode_sequence_with_readout(
            global_feats, group_feats, cat_ids, pad_mask
        )
        return cls_out, hand_out, hand_pad_mask, encoded, full_pad_mask

    def _encode_sequence_raw_full(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        if len(group_feats) != len(self.token_groups):
            raise ValueError(
                f"Expected {len(self.token_groups)} group tensors, got {len(group_feats)}"
            )
        dtype = self.global_proj[0].weight.dtype
        global_tok = self.global_proj(global_feats.to(dtype=dtype))
        if self.use_v41_new_feature_adapter:
            for block in self._v41_new_feature_blocks:
                if block["kind"] != "global":
                    continue
                assert self.new_feat_global_proj is not None
                g_start = int(block["start"])
                g_end = int(block["end"])
                global_tok = global_tok + self.new_feat_global_proj(
                    global_feats[:, g_start:g_end].to(dtype=dtype)
                ).to(dtype=dtype)
        global_tok = global_tok + self.type_embedding.weight[0]

        cat_in = (
            cat_ids
            if cat_ids.dtype in (torch.int32, torch.int64)
            else cat_ids.long()
        )
        attr = self._attribute_sum(cat_in) if self.cat_embeddings is not None else None
        group_projs_out = []
        for gi, name in enumerate(self.token_groups):
            g_out = self.group_projs[gi](group_feats[gi].to(dtype=dtype)).to(dtype)
            if (
                self.use_v41_new_feature_adapter
                and self.new_feat_group_projs is not None
                and name in self.new_feat_group_projs
            ):
                for block in self._v41_new_feature_blocks:
                    if block["kind"] != "group" or block["group"] != name:
                        continue
                    g_start = int(block["start"])
                    g_end = int(block["end"])
                    g_out = g_out + self.new_feat_group_projs[name](
                        group_feats[gi][..., g_start:g_end].to(dtype=dtype)
                    ).to(dtype=dtype)
            group_projs_out.append(g_out)
        ent_seq = torch.cat(group_projs_out, dim=1)
        # Bulk-add concatenated [type_emb + pos_emb] and catalog attr in 2 ops.
        tp_parts = []
        for gi, name in enumerate(self.token_groups):
            t_emb = self.type_embedding.weight[gi + 1].unsqueeze(0).expand(
                self.group_max_slots[name], -1
            )
            if self.pos_embeddings is not None:
                t_emb = t_emb + self.pos_embeddings[gi].weight
            tp_parts.append(t_emb)
        ent_seq = ent_seq + torch.cat(tp_parts, dim=0).unsqueeze(0)
        if attr is not None:
            ent_seq = ent_seq + attr
        seq = torch.cat([global_tok.unsqueeze(1), ent_seq], dim=1)
        if seq.shape[1] != self.token_seq_len:
            raise ValueError(f"Expected sequence length {self.token_seq_len}, got {seq.shape[1]}")
        cls_unmasked = torch.zeros(
            (pad_mask.shape[0], 1), dtype=torch.bool, device=pad_mask.device
        )
        full_pad_mask = torch.cat([cls_unmasked, pad_mask[:, 1:].to(dtype=torch.bool)], dim=1)
        attn_mask = None
        if self._context_positions_list and not self.context_key_visible:
            attn_mask = self._context_key_mask(seq.dtype, seq.device)

        use_bf16 = self.use_bf16_autocast and (
            seq.device.type == "mps"
            or (seq.device.type == "cuda" and torch.cuda.is_bf16_supported())
        )
        l2_encoded: torch.Tensor | None = None
        v41_taps: list[torch.Tensor] = []
        layer_outputs: list[torch.Tensor] = []
        n_enc_layers = len(self.encoder.layers)
        if self.checkpoint_schema_version >= 2:
            tap_l2_idx = max(0, n_enc_layers - 2)
        else:
            tap_l2_idx = min(2, n_enc_layers - 1)
        need_layer_loop = (
            self.use_l2_readout_skip
            or self.use_phase_readout_adapter
            or self.use_v41_cls_readout
            or self.use_v42_layer_fused_pma
        )
        if use_bf16:
            with torch.autocast(device_type=seq.device.type, dtype=torch.bfloat16):
                if need_layer_loop:
                    h = seq
                    for li, layer in enumerate(self.encoder.layers):
                        h = layer(
                            h, src_mask=attn_mask, src_key_padding_mask=full_pad_mask
                        )
                        if self.use_v42_layer_fused_pma:
                            layer_outputs.append(h)
                        if li in self._v41_cls_readout_tap_indices:
                            v41_taps.append(h)
                        if li == tap_l2_idx:
                            l2_encoded = h
                    encoded = self.encoder.norm(h) if self.encoder.norm is not None else h
                else:
                    encoded = self.encoder(
                        seq, mask=attn_mask, src_key_padding_mask=full_pad_mask
                    )
            encoded = encoded.float()
            if l2_encoded is not None:
                l2_encoded = l2_encoded.float()
            v41_taps = [t.float() for t in v41_taps]
            if self.use_v42_layer_fused_pma:
                layer_outputs = [t.float() for t in layer_outputs]
        else:
            if need_layer_loop:
                h = seq
                for li, layer in enumerate(self.encoder.layers):
                    h = layer(
                        h, src_mask=attn_mask, src_key_padding_mask=full_pad_mask
                    )
                    if self.use_v42_layer_fused_pma:
                        layer_outputs.append(h)
                    if li in self._v41_cls_readout_tap_indices:
                        v41_taps.append(h)
                    if li == tap_l2_idx:
                        l2_encoded = h
                encoded = self.encoder.norm(h) if self.encoder.norm is not None else h
            else:
                encoded = self.encoder(
                    seq, mask=attn_mask, src_key_padding_mask=full_pad_mask
                )
        ctx_fuse_res: torch.Tensor | None = None
        if self.context_fuse is not None:
            assert self._ctx_idx is not None
            ctx_idx = self._ctx_idx
            ctx_out = encoded.index_select(1, ctx_idx)
            # All-zero context tokens (e.g. empty [VOUCHERS]/[TAGS]) are masked out of
            # both keys (attn mask) and the CLS fusion readout.
            ctx_valid = (
                (~full_pad_mask.index_select(1, ctx_idx))
                .to(dtype=encoded.dtype)
                .unsqueeze(-1)
            )
            ctx_out = (ctx_out * ctx_valid).reshape(encoded.shape[0], -1)
            ctx_fuse_res = self.context_fuse(ctx_out.to(dtype=encoded.dtype)).to(
                encoded.dtype
            )
        norm_branches = self.v42_readout_mode != "legacy"
        if self.use_v42_layer_fused_pma:
            is_combat_pma = (global_feats[:, 1] > 0.5) if self.use_v43_phase_routed_pma else None
            pol_pma_out, val_pma_out = self._compute_v42_layer_fused_pma(
                layer_outputs,
                full_pad_mask,
                out_dtype=encoded.dtype,
                is_combat=is_combat_pma,
            )
            val_l3_scale = self.v43_val_l3_grad_scale
            if self.v42_readout_mode == "replace":
                pol_cls = F.layer_norm(pol_pma_out, (self.d_model,))
                val_cls = F.layer_norm(val_pma_out, (self.d_model,))
                if ctx_fuse_res is not None:
                    ctx_norm = F.layer_norm(ctx_fuse_res, (self.d_model,))
                    pol_cls = pol_cls + ctx_norm
                    val_cls = val_cls + self._scale_grad(ctx_norm, val_l3_scale)
            elif self.v42_readout_mode == "balance_gate":
                assert (
                    self.v42_pol_readout_gate is not None
                    and self.v42_val_readout_gate is not None
                )
                base_cls = encoded[:, 0, :]
                if ctx_fuse_res is not None:
                    base_cls = base_cls + ctx_fuse_res
                cls_norm = F.layer_norm(base_cls, (self.d_model,))
                val_cls_norm = self._scale_grad(cls_norm, val_l3_scale)
                pol_pool_norm = F.layer_norm(pol_pma_out, (self.d_model,))
                val_pool_norm = F.layer_norm(val_pma_out, (self.d_model,))
                g_pol = torch.sigmoid(self.v42_pol_readout_gate).to(
                    dtype=encoded.dtype
                )
                g_val = torch.sigmoid(self.v42_val_readout_gate).to(
                    dtype=encoded.dtype
                )
                pol_cls = (1.0 - g_pol) * cls_norm + g_pol * pol_pool_norm
                val_cls = (1.0 - g_val) * val_cls_norm + g_val * val_pool_norm
            else:
                base_cls = encoded[:, 0, :]
                if ctx_fuse_res is not None:
                    base_cls = base_cls + ctx_fuse_res
                pol_cls = base_cls + pol_pma_out
                val_cls = self._scale_grad(base_cls, val_l3_scale) + val_pma_out
            cls_out = self.norm(pol_cls)
            val_cls_out = self.norm(val_cls)
        elif self.use_v42_decoupled_readout:
            pol_pooled, val_pooled = self._compute_v41_decoupled_readouts(
                v41_taps,
                encoded,
                full_pad_mask,
                normalize_branches=norm_branches,
            )
            if self.v42_readout_mode == "replace":
                pol_cls = F.layer_norm(pol_pooled, (self.d_model,))
                val_cls = F.layer_norm(val_pooled, (self.d_model,))
                if ctx_fuse_res is not None:
                    ctx_norm = F.layer_norm(ctx_fuse_res, (self.d_model,))
                    pol_cls = pol_cls + ctx_norm
                    val_cls = val_cls + ctx_norm
            elif self.v42_readout_mode == "balance_gate":
                assert (
                    self.v42_pol_readout_gate is not None
                    and self.v42_val_readout_gate is not None
                )
                base_cls = encoded[:, 0, :]
                if ctx_fuse_res is not None:
                    base_cls = base_cls + ctx_fuse_res
                cls_norm = F.layer_norm(base_cls, (self.d_model,))
                pol_pool_norm = F.layer_norm(pol_pooled, (self.d_model,))
                val_pool_norm = F.layer_norm(val_pooled, (self.d_model,))
                g_pol = torch.sigmoid(self.v42_pol_readout_gate).to(
                    dtype=encoded.dtype
                )
                g_val = torch.sigmoid(self.v42_val_readout_gate).to(
                    dtype=encoded.dtype
                )
                pol_cls = (1.0 - g_pol) * cls_norm + g_pol * pol_pool_norm
                val_cls = (1.0 - g_val) * cls_norm + g_val * val_pool_norm
            else:
                base_cls = encoded[:, 0, :]
                if ctx_fuse_res is not None:
                    base_cls = base_cls + ctx_fuse_res
                pol_cls = base_cls + pol_pooled
                val_cls = base_cls + val_pooled
            cls_out = self.norm(pol_cls)
            val_cls_out = self.norm(val_cls)
        else:
            if self.v42_readout_mode == "replace":
                pooled_out = self._compute_v41_cls_readout(
                    v41_taps,
                    encoded,
                    full_pad_mask,
                    normalize_branches=norm_branches,
                ).to(dtype=encoded.dtype)
                cls_out = F.layer_norm(pooled_out, (self.d_model,))
                if ctx_fuse_res is not None:
                    cls_out = cls_out + F.layer_norm(ctx_fuse_res, (self.d_model,))
            elif self.v42_readout_mode == "balance_gate":
                assert self.v42_readout_gate is not None
                cls_out = encoded[:, 0, :]
                if ctx_fuse_res is not None:
                    cls_out = cls_out + ctx_fuse_res
                pooled_out = self._compute_v41_cls_readout(
                    v41_taps,
                    encoded,
                    full_pad_mask,
                    normalize_branches=norm_branches,
                ).to(dtype=cls_out.dtype)
                cls_norm = F.layer_norm(cls_out, (self.d_model,))
                pool_norm = F.layer_norm(pooled_out, (self.d_model,))
                g = torch.sigmoid(self.v42_readout_gate).to(dtype=cls_out.dtype)
                cls_out = (1.0 - g) * cls_norm + g * pool_norm
            else:
                cls_out = encoded[:, 0, :]
                if ctx_fuse_res is not None:
                    cls_out = cls_out + ctx_fuse_res
                if self.use_v41_cls_readout:
                    cls_out = cls_out + self._compute_v41_cls_readout(
                        v41_taps,
                        encoded,
                        full_pad_mask,
                        normalize_branches=norm_branches,
                    ).to(dtype=cls_out.dtype)
            cls_out = self.norm(cls_out)
            val_cls_out = cls_out
        if self.deck_stake_film is not None:
            ds_cond = torch.cat(
                [
                    global_feats[:, 8:9],
                    global_feats[:, GLOBAL_TOKEN_DIM - 5 : GLOBAL_TOKEN_DIM],
                    global_feats[:, GLOBAL_TOKEN_DIM_V8:GLOBAL_TOKEN_DIM_V10],
                ],
                dim=-1,
            ).to(dtype=cls_out.dtype)
            film_out = self.deck_stake_film(ds_cond).to(dtype=cls_out.dtype)
            g_pol, b_pol, g_val, b_val = film_out.chunk(4, dim=-1)
            cls_out = cls_out * (1.0 + g_pol) + b_pol
            val_cls_out = val_cls_out * (1.0 + g_val) + b_val
        hand_out = None
        hand_pad_mask = None
        if self.enable_subset_scorer:
            hand_out = encoded[
                :, self._hand_start : self._hand_start + self._hand_slots, :
            ]
            hand_pad_mask = full_pad_mask[
                :, self._hand_start : self._hand_start + self._hand_slots
            ]
        return (
            cls_out,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            l2_encoded,
            val_cls_out,
        )

    def _encode_sequence_raw(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Return legacy raw encoder tuple (policy readout when decoupled)."""
        (
            cls_out,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            l2_encoded,
            _val_cls_out,
        ) = self._encode_sequence_raw_full(
            global_feats, group_feats, cat_ids, pad_mask
        )
        return cls_out, hand_out, hand_pad_mask, encoded, full_pad_mask, l2_encoded

    def _policy_logits(
        self,
        global_feats: torch.Tensor,
        cls_out: torch.Tensor,
        *,
        cls_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.policy_head_mode == "single":
            assert self.policy_head is not None
            return self.policy_head(cls_out)
        if self.policy_head_mode == "pointer_v1":
            if self.use_split_phase_heads:
                assert (
                    self.pointer_type_head_combat is not None
                    and self.pointer_type_head_shop is not None
                )
                is_combat = (global_feats[:, 1] > 0.5).unsqueeze(-1)
                if self.separate_physics_skip_heads:
                    assert (
                        self.pointer_type_skip_combat is not None
                        and self.pointer_type_skip_shop is not None
                    )
                    c_out = F.linear(
                        cls_out,
                        torch.cat(
                            [
                                self.pointer_type_head_combat.weight,
                                self.pointer_type_skip_combat.weight,
                            ],
                            dim=1,
                        ),
                        self.pointer_type_head_combat.bias,
                    )
                    s_out = F.linear(
                        cls_out,
                        torch.cat(
                            [
                                self.pointer_type_head_shop.weight,
                                self.pointer_type_skip_shop.weight,
                            ],
                            dim=1,
                        ),
                        self.pointer_type_head_shop.bias,
                    )
                else:
                    c_out = self.pointer_type_head_combat(cls_out)
                    s_out = self.pointer_type_head_shop(cls_out)
                if self.use_nonlinear_physics_skip:
                    assert (
                        self.pointer_type_skip_mlp_combat is not None
                        and self.pointer_type_skip_mlp_shop is not None
                    )
                    phys_in = cls_out[:, -self.physics_skip_dim :]
                    mlp_ctx = cls_ctx if self.use_context_conditioned_physics_skip else None
                    c_out = c_out + self.pointer_type_skip_mlp_combat(phys_in, ctx=mlp_ctx)
                    s_out = s_out + self.pointer_type_skip_mlp_shop(phys_in, ctx=mlp_ctx)
                if self.v43_combat_macro_gate is not None:
                    assert self.v43_combat_macro_gate_scale is not None
                    phys_in_gate = cls_out[:, -self.physics_skip_dim :].to(dtype=c_out.dtype)
                    gate_delta = self.v43_combat_macro_gate(
                        phys_in_gate
                    ) * self.v43_combat_macro_gate_scale.to(dtype=c_out.dtype)
                    c_out = c_out + gate_delta
                return torch.where(is_combat, c_out, s_out)
            assert self.pointer_type_head is not None
            return self.pointer_type_head(cls_out)
        phase_oh = global_feats[:, :6].to(dtype=cls_out.dtype)
        w_blind = (phase_oh[:, 0:1] + phase_oh[:, 2:3]).clamp(0.0, 1.0)
        w_combat = phase_oh[:, 1:2]
        w_shop = phase_oh[:, 3:4]
        w_pack = phase_oh[:, 4:5]
        w_other = (1.0 - (w_blind + w_combat + w_shop + w_pack)).clamp(0.0, 1.0)
        return (
            w_blind * self.blind_head(cls_out)
            + w_combat * self.combat_head(cls_out)
            + w_shop * self.shop_head(cls_out)
            + w_pack * self.pack_head(cls_out)
            + w_other * self.action_net(cls_out)
        )

    def _pointer_card_meta_only(
        self,
        device: torch.device,
        chosen_action_type: torch.Tensor,
        chosen_entity_slot: torch.Tensor,
        card_active: torch.Tensor,
        card_min: torch.Tensor,
        card_max: torch.Tensor,
        card_allowed: torch.Tensor,
        card_forced: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Resolve per-row card-target metadata flags/masks without running projections."""
        slot = chosen_entity_slot.to(device=device, dtype=torch.long).reshape(-1)
        atype = chosen_action_type.to(device=device, dtype=torch.long).reshape(-1)
        slot_c = slot.clamp(0, self.token_seq_len - 1)
        meta = torch.full_like(slot, -1)
        meta = torch.where((slot >= 27) & (slot <= 30), slot - 27, meta)
        meta = torch.where((slot >= 39) & (slot <= 43), (slot - 39) + 4, meta)
        type_ok = (atype == POINTER_ACT_PICK_PACK_ITEM) | (
            atype == POINTER_ACT_USE_CONSUMABLE
        )
        row_ok = type_ok & (meta >= 0) & (slot < POINTER_ENTITY_SEQ_LEN)
        meta_s = meta.clamp(0, POINTER_NUM_CARD_ENTITIES - 1)

        def _gather(arr: torch.Tensor) -> torch.Tensor:
            return (
                arr.to(device=device)
                .gather(1, meta_s.unsqueeze(1))
                .squeeze(1)
                .to(dtype=torch.long)
            )

        active = row_ok & (_gather(card_active) != 0)
        allowed = _gather(card_allowed) & 0xFFFF
        forced = _gather(card_forced) & 0xFFFF
        min_k = _gather(card_min)
        max_k = _gather(card_max)
        zero = torch.zeros_like(allowed)
        one = torch.ones_like(allowed)
        allowed = torch.where(active, allowed, zero)
        forced = torch.where(active, forced, zero)
        min_k = torch.where(active, min_k, zero)
        max_k = torch.where(active, max_k, one)
        return active, allowed, forced, min_k, max_k, atype, slot_c

    def _pointer_card_meta(
        self,
        encoded: torch.Tensor,
        hand_out: torch.Tensor,
        chosen_action_type: torch.Tensor,
        chosen_entity_slot: torch.Tensor,
        card_active: torch.Tensor,
        card_min: torch.Tensor,
        card_max: torch.Tensor,
        card_allowed: torch.Tensor,
        card_forced: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Resolve per-row card-target metadata/query for the chosen entity slot."""
        device = encoded.device
        bsz = encoded.shape[0]
        active, allowed, forced, min_k, max_k, atype, slot_c = (
            self._pointer_card_meta_only(
                device,
                chosen_action_type,
                chosen_entity_slot,
                card_active,
                card_min,
                card_max,
                card_allowed,
                card_forced,
            )
        )
        type_e = self.pointer_type_embed(atype)
        entity_out = encoded[torch.arange(bsz, device=device), slot_c]
        q_base = self.pointer_card_query(torch.cat([type_e, entity_out], dim=-1))
        hand_key = self.pointer_card_key(hand_out)
        hand_val = self.pointer_card_val(hand_out)
        return active, allowed, forced, min_k, max_k, q_base, hand_key, hand_val

    def _pointer_card_step_logits(
        self,
        q_base: torch.Tensor,
        prev_sum: torch.Tensor,
        hand_key: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        dtype = q_base.dtype
        step_emb = self.pointer_card_step_embed.weight[step_idx].to(dtype=dtype)
        q = q_base + step_emb + self.pointer_card_prev(prev_sum)
        scale = self.d_model ** -0.5
        hand_logits = torch.bmm(hand_key, q.unsqueeze(-1)).squeeze(-1) * scale
        stop_logit = (
            (q * self.pointer_card_stop_key.to(dtype=dtype)).sum(dim=-1, keepdim=True)
            * scale
        )
        return torch.cat([hand_logits, stop_logit], dim=-1)

    def _hand_valid_bits(self, pad_mask: torch.Tensor, start: int, slots: int) -> torch.Tensor:
        hand_valid = ~pad_mask[:, start : start + slots].to(dtype=torch.bool)
        if slots <= self._hand_bit_weights.numel():
            weights = self._hand_bit_weights[:slots]
        else:
            weights = torch.bitwise_left_shift(
                torch.ones(slots, dtype=torch.long, device=pad_mask.device),
                torch.arange(slots, dtype=torch.long, device=pad_mask.device),
            )
        return (hand_valid.long() * weights.unsqueeze(0)).sum(dim=1)

    def _pointer_card_choice_mask(
        self,
        selected_bits: torch.Tensor,
        chosen_count: torch.Tensor,
        allowed: torch.Tensor,
        forced: torch.Tensor,
        min_k: torch.Tensor,
        max_k: torch.Tensor,
        hand_valid_bits: torch.Tensor,
        step_active: torch.Tensor,
    ) -> torch.Tensor:
        bit_masks = self._card_bit_masks.unsqueeze(0)
        remaining = allowed & (~selected_bits) & hand_valid_bits
        forced_pending = (forced != 0) & ((selected_bits & forced) == 0)
        # Canonical ordering: forced card first (if any), then ascending hand slot.
        nonforced_selected = selected_bits & (~forced)
        suffix_selected = (
            nonforced_selected.unsqueeze(1) & self._card_suffix_masks.unsqueeze(0)
        ) != 0
        cand_bool = (remaining.unsqueeze(1) & bit_masks) != 0
        cand_bool = cand_bool & (~suffix_selected)
        forced_bool = (forced.unsqueeze(1) & bit_masks) != 0
        # Ascending non-forced order means a candidate at slot ``i`` leaves only
        # remaining slots with index ``> i``. Disallow a choice that makes reaching
        # ``min_k`` impossible (otherwise sampling could strand itself below min_k).
        remaining_higher = self._card_popcount[
            remaining.unsqueeze(1) & self._card_above_masks.unsqueeze(0)
        ]
        enough_after = (
            chosen_count.unsqueeze(1) + 1 + remaining_higher
        ) >= min_k.unsqueeze(1)
        remaining_count = self._card_popcount[remaining]
        enough_forced = (
            chosen_count.unsqueeze(1) + remaining_count.unsqueeze(1)
        ) >= min_k.unsqueeze(1)
        nonforced_cand = cand_bool & enough_after
        forced_cand = cand_bool & forced_bool & enough_forced
        cand_bool = torch.where(
            forced_pending.unsqueeze(1), forced_cand, nonforced_cand
        )
        stop_allowed = (
            (chosen_count >= min_k)
            & (chosen_count < max_k)
            & (~forced_pending)
        )
        choice_mask = torch.cat([cand_bool, stop_allowed.unsqueeze(1)], dim=1)
        # Keep log_softmax finite for inactive rows and pathological metadata.
        stop_only = self._card_stop_only_row.unsqueeze(0).expand(
            choice_mask.shape[0], -1
        )
        no_choice = step_active & ~choice_mask.any(dim=1)
        choice_mask = torch.where(
            (~step_active).unsqueeze(1) | no_choice.unsqueeze(1),
            stop_only,
            choice_mask,
        )
        return choice_mask

    def _pointer_card_target_terms(
        self,
        encoded: torch.Tensor,
        hand_out: torch.Tensor,
        pad_mask: torch.Tensor,
        chosen_action_type: torch.Tensor,
        chosen_entity_slot: torch.Tensor,
        target_hand_mask: torch.Tensor,
        card_active: torch.Tensor,
        card_min: torch.Tensor,
        card_max: torch.Tensor,
        card_allowed: torch.Tensor,
        card_forced: torch.Tensor,
        *,
        card_active_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced autoregressive card-target log-prob and entropy.

        Slices to active card-target rows before running the query/key/val projections
        and 5-step decoder loop, and uses vectorized scatter to avoid host syncs.
        When ``card_active_idx`` is precomputed on CPU, skips ``torch.nonzero``.
        """
        device = encoded.device
        bsz = encoded.shape[0]
        out_logp = torch.zeros(bsz, dtype=torch.float32, device=device)
        out_ent = torch.zeros(bsz, dtype=torch.float32, device=device)
        if card_active_idx is not None:
            active_idx = card_active_idx.to(device=device, dtype=torch.long).reshape(-1)
            if active_idx.numel() == 0:
                return out_logp, out_ent
            # Slice inputs to active rows BEFORE _pointer_card_meta_only
            # (avoids 4096-row gather/where).
            a_bsz = int(active_idx.numel())
            bucket = next_fixed_bucket(a_bsz)
            _active_s, allowed, forced, min_k, max_k, atype, slot_c = (
                self._pointer_card_meta_only(
                    device,
                    chosen_action_type.index_select(0, active_idx),
                    chosen_entity_slot.index_select(0, active_idx),
                    card_active.index_select(0, active_idx),
                    card_min.index_select(0, active_idx),
                    card_max.index_select(0, active_idx),
                    card_allowed.index_select(0, active_idx),
                    card_forced.index_select(0, active_idx),
                )
            )
            allowed_a = pad_first_dim(allowed, bucket, 0)
            forced_a = pad_first_dim(forced, bucket, 0)
            min_k_a = pad_first_dim(min_k, bucket, 0)
            max_k_a = pad_first_dim(max_k, bucket, 0)
            atype_a = pad_first_dim(atype, bucket, 0)
            slot_c_a = pad_first_dim(slot_c, bucket, 0)
        else:
            active, allowed, forced, min_k, max_k, atype, slot_c = (
                self._pointer_card_meta_only(
                    device,
                    chosen_action_type,
                    chosen_entity_slot,
                    card_active,
                    card_min,
                    card_max,
                    card_allowed,
                    card_forced,
                )
            )
            active_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
            if active_idx.numel() == 0:
                return out_logp, out_ent
            a_bsz = int(active_idx.numel())
            bucket = next_fixed_bucket(a_bsz)
            allowed_a = pad_first_dim(allowed.index_select(0, active_idx), bucket, 0)
            forced_a = pad_first_dim(forced.index_select(0, active_idx), bucket, 0)
            min_k_a = pad_first_dim(min_k.index_select(0, active_idx), bucket, 0)
            max_k_a = pad_first_dim(max_k.index_select(0, active_idx), bucket, 0)
            atype_a = pad_first_dim(atype.index_select(0, active_idx), bucket, 0)
            slot_c_a = pad_first_dim(slot_c.index_select(0, active_idx), bucket, 0)
        encoded_a = pad_first_dim(encoded.index_select(0, active_idx), bucket, 0.0)
        hand_out_a = pad_first_dim(hand_out.index_select(0, active_idx), bucket, 0.0)
        pad_mask_a = pad_first_dim(pad_mask.index_select(0, active_idx), bucket, True)
        row_index = torch.arange(bucket, device=device)

        type_e = self.pointer_type_embed(atype_a)
        entity_out = encoded_a[row_index, slot_c_a]
        q_base = self.pointer_card_query(torch.cat([type_e, entity_out], dim=-1))
        hand_key = self.pointer_card_key(hand_out_a)
        hand_val = self.pointer_card_val(hand_out_a)
        hand_valid_bits = self._hand_valid_bits(pad_mask_a, self._hand_start, 16)
        target_bits = pad_first_dim(
            (
                target_hand_mask.to(device=device, dtype=torch.long)
                .reshape(-1)
                .index_select(0, active_idx)
                & 0xFFFF
            ),
            bucket,
            0,
        )

        bit_pos = self._card_bit_pos
        selected_mat = ((target_bits.unsqueeze(1) >> bit_pos.unsqueeze(0)) & 1) == 1
        count_raw = selected_mat.long().sum(dim=1)
        # Preserve exact highest-set-bit semantics of the original 16-step loop.
        forced_bits = ((forced_a.unsqueeze(1) >> bit_pos.unsqueeze(0)) & 1) != 0
        neg_one = self._card_neg_one
        forced_slot = torch.where(forced_bits, bit_pos.unsqueeze(0), neg_one).amax(dim=1)
        forced_safe = forced_slot.clamp(0, 15)
        has_forced = (forced_slot >= 0) & (
            (
                target_bits
                & torch.bitwise_left_shift(self._card_one_long, forced_safe)
            )
            != 0
        )
        # Zero-sync scatter into [bucket, POINTER_CARD_MAX_STEPS + 1]; invalid entries
        # land in the trailing dummy column and are sliced away.
        slots_ext = torch.full(
            (bucket, POINTER_CARD_MAX_STEPS + 1),
            POINTER_CARD_STOP_INDEX,
            dtype=torch.long,
            device=device,
        )
        slots_ext[:, 0] = torch.where(has_forced, forced_slot, slots_ext[:, 0])
        first_mat = has_forced.unsqueeze(1) & (
            bit_pos.unsqueeze(0) == forced_safe.unsqueeze(1)
        )
        others = selected_mat & ~first_mat
        rank = others.long().cumsum(dim=1) - 1 + has_forced.long().unsqueeze(1)
        rank_valid = others & (rank >= 0) & (rank < POINTER_CARD_MAX_STEPS)
        dst_col = torch.where(
            rank_valid,
            rank.clamp(0, POINTER_CARD_MAX_STEPS - 1),
            torch.full_like(rank, POINTER_CARD_MAX_STEPS),
        )
        src_val = torch.where(
            rank_valid,
            bit_pos.unsqueeze(0).expand(bucket, 16),
            torch.full_like(rank, POINTER_CARD_STOP_INDEX),
        )
        slots_ext.scatter_(1, dst_col, src_val)
        slots = slots_ext[:, :POINTER_CARD_MAX_STEPS]

        active_all = torch.ones(bucket, dtype=torch.bool, device=device)
        selected_bits = torch.zeros(bucket, dtype=torch.long, device=device)
        chosen_count = torch.zeros(bucket, dtype=torch.long, device=device)
        prev_sum = torch.zeros(
            (bucket, self.d_model), dtype=q_base.dtype, device=device
        )
        total_logp = torch.zeros(bucket, dtype=torch.float32, device=device)
        total_ent = torch.zeros(bucket, dtype=torch.float32, device=device)
        for t in range(POINTER_CARD_MAX_STEPS):
            step_active = active_all & (t < max_k_a) & (
                (t < count_raw) | ((t == count_raw) & (count_raw < max_k_a))
            )
            choice_mask = self._pointer_card_choice_mask(
                selected_bits,
                chosen_count,
                allowed_a,
                forced_a,
                min_k_a,
                max_k_a,
                hand_valid_bits,
                step_active,
            )
            logits = self._pointer_card_step_logits(q_base, prev_sum, hand_key, t).float()
            logits = torch.where(choice_mask, logits, torch.full_like(logits, -1e9))
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            tgt = slots[:, t].clamp(0, POINTER_CARD_STOP_INDEX)
            lp_t = log_probs.gather(1, tgt.unsqueeze(1)).squeeze(1)
            ent_t = -(probs * log_probs).sum(dim=-1)
            total_logp = total_logp + torch.where(
                step_active, lp_t, torch.zeros_like(lp_t)
            )
            total_ent = total_ent + torch.where(
                step_active, ent_t, torch.zeros_like(ent_t)
            )
            take_slot = step_active & (tgt < 16)
            bit = torch.bitwise_left_shift(
                self._card_one_long, tgt.clamp(0, 15)
            )
            selected_bits = selected_bits | torch.where(
                take_slot, bit, self._card_zero_long
            )
            chosen_count = chosen_count + take_slot.long()
            gathered = hand_val[row_index, tgt.clamp(0, 15)]
            prev_sum = prev_sum + torch.where(
                take_slot.unsqueeze(1), gathered.to(dtype=prev_sum.dtype), 0.0
            )
        out_logp.index_copy_(0, active_idx, total_logp[:a_bsz])
        out_ent.index_copy_(0, active_idx, total_ent[:a_bsz])
        return out_logp, out_ent

    def sample_pointer_card_targets(
        self,
        encoded: torch.Tensor,
        hand_out: torch.Tensor,
        pad_mask: torch.Tensor,
        chosen_action_type: torch.Tensor,
        chosen_entity_slot: torch.Tensor,
        card_active: torch.Tensor | None,
        card_min: torch.Tensor | None,
        card_max: torch.Tensor | None,
        card_allowed: torch.Tensor | None,
        card_forced: torch.Tensor | None,
        *,
        action_mode: str = "sample",
        generator: torch.Generator | None = None,
        device_generator: torch.Generator | None = None,
        has_any_card_active: bool | None = None,
        card_active_idx: torch.Tensor | None = None,
        need_entropy: bool = True,
        precomputed_card_meta: tuple[torch.Tensor, ...] | None = None,
        max_card_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressively select hand cards (or stop) for active card-target rows only.

        When ``card_active_idx`` ([K]) is provided, ``card_*`` may be pre-sliced to
        shape ``[K, 9]`` (or full ``[B, 9]``) and ``torch.nonzero`` is skipped.
        ``precomputed_card_meta`` optionally supplies the six exact per-active-row
        integer metadata tensors computed on CPU, avoiding device metadata kernels.
        """
        device = encoded.device
        bsz = encoded.shape[0]
        out_target_bits = torch.zeros(bsz, dtype=torch.long, device=device)
        out_logp = torch.zeros(bsz, dtype=torch.float32, device=device)
        out_ent = torch.zeros(bsz, dtype=torch.float32, device=device)
        if has_any_card_active is False or (
            card_active is None and precomputed_card_meta is None
        ):
            return out_target_bits, out_logp, out_ent
        if precomputed_card_meta is None:
            assert card_min is not None and card_max is not None
            assert card_allowed is not None and card_forced is not None

        if card_active_idx is not None:
            active_idx = card_active_idx.to(device=device, dtype=torch.long).reshape(-1)
            if active_idx.numel() == 0:
                return out_target_bits, out_logp, out_ent
            a_bsz = int(active_idx.numel())
            bucket = next_fixed_bucket(a_bsz) if device.type != "cpu" else a_bsz
            if precomputed_card_meta is not None:
                if len(precomputed_card_meta) != 6:
                    raise ValueError("precomputed_card_meta must contain 6 tensors")
                meta_tensors = tuple(
                    t.to(device=device, dtype=torch.long).reshape(-1)
                    for t in precomputed_card_meta
                )
                if any(int(t.shape[0]) != a_bsz for t in meta_tensors):
                    raise ValueError("precomputed_card_meta length mismatch")
                allowed, forced, min_k, max_k, atype, slot_c = meta_tensors
            else:
                assert card_min is not None and card_max is not None
                assert card_allowed is not None and card_forced is not None
                presliced = int(card_active.shape[0]) == a_bsz and a_bsz != bsz
                ca_in = card_active if presliced else card_active.index_select(0, active_idx)
                cmin_in = card_min if presliced else card_min.index_select(0, active_idx)
                cmax_in = card_max if presliced else card_max.index_select(0, active_idx)
                call_in = (
                    card_allowed if presliced else card_allowed.index_select(0, active_idx)
                )
                cfor_in = card_forced if presliced else card_forced.index_select(0, active_idx)
                _active_s, allowed, forced, min_k, max_k, atype, slot_c = (
                    self._pointer_card_meta_only(
                        device,
                        chosen_action_type.index_select(0, active_idx),
                        chosen_entity_slot.index_select(0, active_idx),
                        ca_in,
                        cmin_in,
                        cmax_in,
                        call_in,
                        cfor_in,
                    )
                )
            allowed_a = pad_first_dim(allowed, bucket, 0)
            forced_a = pad_first_dim(forced, bucket, 0)
            min_k_a = pad_first_dim(min_k, bucket, 0)
            max_k_a = pad_first_dim(max_k, bucket, 0)
            atype_a = pad_first_dim(atype, bucket, 0)
            slot_c_a = pad_first_dim(slot_c, bucket, 0)
        else:
            assert card_min is not None and card_max is not None
            assert card_allowed is not None and card_forced is not None
            active, allowed, forced, min_k, max_k, atype, slot_c = (
                self._pointer_card_meta_only(
                    device,
                    chosen_action_type,
                    chosen_entity_slot,
                    card_active,
                    card_min,
                    card_max,
                    card_allowed,
                    card_forced,
                )
            )
            active_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
            if active_idx.numel() == 0:
                return out_target_bits, out_logp, out_ent

            a_bsz = int(active_idx.numel())
            bucket = next_fixed_bucket(a_bsz) if device.type != "cpu" else a_bsz
            allowed_a = pad_first_dim(allowed.index_select(0, active_idx), bucket, 0)
            forced_a = pad_first_dim(forced.index_select(0, active_idx), bucket, 0)
            min_k_a = pad_first_dim(min_k.index_select(0, active_idx), bucket, 0)
            max_k_a = pad_first_dim(max_k.index_select(0, active_idx), bucket, 0)
            atype_a = pad_first_dim(atype.index_select(0, active_idx), bucket, 0)
            slot_c_a = pad_first_dim(slot_c.index_select(0, active_idx), bucket, 0)
        encoded_a = pad_first_dim(encoded.index_select(0, active_idx), bucket, 0.0)
        hand_out_a = pad_first_dim(hand_out.index_select(0, active_idx), bucket, 0.0)
        pad_mask_a = pad_first_dim(pad_mask.index_select(0, active_idx), bucket, True)

        row_index = torch.arange(bucket, device=device)
        type_e = self.pointer_type_embed(atype_a)
        entity_out = encoded_a[row_index, slot_c_a]
        q_base = self.pointer_card_query(torch.cat([type_e, entity_out], dim=-1))
        hand_key = self.pointer_card_key(hand_out_a)
        hand_val = self.pointer_card_val(hand_out_a)
        hand_valid_bits = self._hand_valid_bits(pad_mask_a, self._hand_start, 16)

        selected_bits = torch.zeros(bucket, dtype=torch.long, device=device)
        chosen_count = torch.zeros(bucket, dtype=torch.long, device=device)
        target_bits = torch.zeros(bucket, dtype=torch.long, device=device)
        done = torch.zeros(bucket, dtype=torch.bool, device=device)
        if bucket != a_bsz:
            done[a_bsz:] = True
        prev_sum = torch.zeros(
            (bucket, self.d_model), dtype=q_base.dtype, device=device
        )
        total_logp = torch.zeros(bucket, dtype=torch.float32, device=device)
        total_ent = (
            torch.zeros(bucket, dtype=torch.float32, device=device)
            if need_entropy
            else None
        )
        step_active_all = torch.ones(bucket, dtype=torch.bool, device=device)
        gumbel_all: torch.Tensor | None = None
        if action_mode != "argmax" and device.type != "cpu":
            u_all = torch.empty(
                (POINTER_CARD_MAX_STEPS, bucket, POINTER_CARD_STOP_INDEX + 1),
                dtype=torch.float32,
                device=device,
            ).uniform_(1e-6, 1.0 - 1e-6, generator=device_generator)
            gumbel_all = -torch.log(-torch.log(u_all))
        need_probs = need_entropy or (device.type == "cpu" and action_mode != "argmax")
        loop_steps = POINTER_CARD_MAX_STEPS
        if max_card_steps is not None:
            loop_steps = max(1, min(POINTER_CARD_MAX_STEPS, int(max_card_steps)))
        for t in range(loop_steps):
            step_active = step_active_all & ~done
            choice_mask = self._pointer_card_choice_mask(
                selected_bits,
                chosen_count,
                allowed_a,
                forced_a,
                min_k_a,
                max_k_a,
                hand_valid_bits,
                step_active,
            )
            logits = self._pointer_card_step_logits(q_base, prev_sum, hand_key, t)
            logits_f = logits.float()
            logits_f = torch.where(choice_mask, logits_f, torch.full_like(logits_f, -1e9))
            log_probs = F.log_softmax(logits_f, dim=-1)
            probs = log_probs.exp() if need_probs else None
            if action_mode == "argmax":
                choice = logits_f.argmax(dim=-1)
            elif device.type == "cpu":
                assert probs is not None
                choice = torch.multinomial(
                    probs.detach(), num_samples=1, generator=generator
                ).squeeze(1)
            else:
                assert gumbel_all is not None
                choice = (
                    log_probs + gumbel_all[t]
                ).masked_fill(~choice_mask, -1e9).argmax(dim=-1)
            lp_t = log_probs.gather(1, choice.unsqueeze(1)).squeeze(1)
            total_logp = total_logp + torch.where(
                step_active, lp_t, torch.zeros_like(lp_t)
            )
            if need_entropy:
                assert probs is not None and total_ent is not None
                ent_t = -(probs * log_probs).sum(dim=-1)
                total_ent = total_ent + torch.where(
                    step_active, ent_t, torch.zeros_like(ent_t)
                )
            is_stop = choice == POINTER_CARD_STOP_INDEX
            take_slot = step_active & ~is_stop
            bit = torch.bitwise_left_shift(
                self._card_one_long, choice.clamp(0, 15)
            )
            target_bits = target_bits | torch.where(
                take_slot, bit, self._card_zero_long
            )
            selected_bits = selected_bits | torch.where(
                take_slot, bit, self._card_zero_long
            )
            chosen_count = chosen_count + take_slot.long()
            gathered = hand_val[row_index, choice.clamp(0, 15)]
            prev_sum = prev_sum + torch.where(
                take_slot.unsqueeze(1), gathered.to(dtype=prev_sum.dtype), 0.0
            )
            done = done | (step_active & is_stop) | (chosen_count >= max_k_a)
        if (
            loop_steps < POINTER_CARD_MAX_STEPS
            and device.type == "cpu"
            and action_mode != "argmax"
        ):
            # CPU sampling consumes one multinomial draw per step even for rows
            # already marked done. Fast-forward the generator with the exact
            # stop-only one-hot distribution so RNG state matches the full loop.
            stop_probs = torch.zeros(
                (bucket, POINTER_CARD_STOP_INDEX + 1),
                dtype=torch.float32,
                device=device,
            )
            stop_probs[:, POINTER_CARD_STOP_INDEX] = 1.0
            for _ in range(POINTER_CARD_MAX_STEPS - loop_steps):
                torch.multinomial(stop_probs, num_samples=1, generator=generator)
        out_target_bits.index_copy_(0, active_idx, target_bits[:a_bsz])
        out_logp.index_copy_(0, active_idx, total_logp[:a_bsz])
        if need_entropy:
            assert total_ent is not None
            out_ent.index_copy_(0, active_idx, total_ent[:a_bsz])
        return out_target_bits, out_logp, out_ent

    def forward(
        self,
        global_feats: torch.Tensor,
        group_feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        privileged: torch.Tensor | None = None,
        play_masks: torch.Tensor | None = None,
        play_feats: torch.Tensor | None = None,
        play_counts: torch.Tensor | None = None,
        disc_masks: torch.Tensor | None = None,
        disc_feats: torch.Tensor | None = None,
        disc_counts: torch.Tensor | None = None,
        action_type_mask: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        chosen_action_type: torch.Tensor | None = None,
        chosen_entity_slot: torch.Tensor | None = None,
        target_hand_mask: torch.Tensor | None = None,
        card_active: torch.Tensor | None = None,
        card_min: torch.Tensor | None = None,
        card_max: torch.Tensor | None = None,
        card_allowed: torch.Tensor | None = None,
        card_forced: torch.Tensor | None = None,
        compute_pointer_entity: bool = True,
        sparse_pointer_entity: bool = False,
        pointer_entity_active_idx: torch.Tensor | None = None,
        card_active_idx: torch.Tensor | None = None,
        compute_aux_heads: bool = True,
        physics_summary: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        (
            pol_cls_out,
            pol_head_in,
            val_cls_out,
            val_head_in,
            query_readout,
            hand_out,
            hand_pad_mask,
            encoded,
            full_pad_mask,
            l2_encoded,
        ) = self._encode_sequence_with_readouts(
            global_feats, group_feats, cat_ids, pad_mask
        )
        pol_base = pol_head_in
        val_base = val_head_in
        head_in = val_head_in
        valid_tok: torch.Tensor | None = None
        valid_denom: torch.Tensor | None = None
        if self.use_mean_pool_readout_skip:
            assert (
                self.mean_pool_ln is not None
                and self.mean_pool_pol_skip is not None
                and self.mean_pool_val_skip is not None
            )
            ent_tok = encoded[:, 1:, :]
            valid_tok = (~full_pad_mask[:, 1:]).to(dtype=ent_tok.dtype).unsqueeze(-1)
            valid_denom = valid_tok.sum(dim=1).clamp(min=1.0)
            mean_pool_tok = (ent_tok * valid_tok).sum(dim=1) / valid_denom
            mp_ln = self.mean_pool_ln(mean_pool_tok)
            pol_base = pol_base + self.mean_pool_pol_skip(mp_ln)
            val_base = val_base + self.mean_pool_val_skip(mp_ln)
        if self.use_l2_readout_skip and l2_encoded is not None:
            assert (
                self.l2_pool_ln is not None
                and self.l2_pool_pol_skip is not None
                and self.l2_pool_val_skip is not None
            )
            l2_ent = l2_encoded[:, 1:, :]
            if valid_tok is None or valid_denom is None or valid_tok.dtype != l2_ent.dtype:
                valid_tok = (~full_pad_mask[:, 1:]).to(dtype=l2_ent.dtype).unsqueeze(-1)
                valid_denom = valid_tok.sum(dim=1).clamp(min=1.0)
            l2_pool_tok = (l2_ent * valid_tok).sum(dim=1) / valid_denom
            l2_ln = self.l2_pool_ln(l2_pool_tok)
            pol_base = pol_base + self.l2_pool_pol_skip(l2_ln)
            val_base = val_base + self.l2_pool_val_skip(l2_ln)
        if self.use_phase_readout_adapter:
            assert (
                self.phase_readout_mp_ln is not None
                and self.phase_readout_l2_ln is not None
                and self.phase_readout_pol_combat is not None
                and self.phase_readout_pol_shop is not None
                and self.phase_readout_val_combat is not None
                and self.phase_readout_val_shop is not None
            )
            ent_tok_pa = encoded[:, 1:, :]
            if valid_tok is None or valid_denom is None or valid_tok.dtype != ent_tok_pa.dtype:
                valid_tok = (~full_pad_mask[:, 1:]).to(dtype=ent_tok_pa.dtype).unsqueeze(-1)
                valid_denom = valid_tok.sum(dim=1).clamp(min=1.0)
            pa_mp = (ent_tok_pa * valid_tok).sum(dim=1) / valid_denom
            if l2_encoded is not None:
                l2_ent_pa = l2_encoded[:, 1:, :]
                pa_l2 = (l2_ent_pa * valid_tok).sum(dim=1) / valid_denom
            else:
                pa_l2 = pa_mp
            pa_in = torch.cat(
                [self.phase_readout_mp_ln(pa_mp), self.phase_readout_l2_ln(pa_l2)],
                dim=-1,
            )
            is_combat_pa = (global_feats[:, 1] > 0.5).unsqueeze(-1)
            pol_delta = torch.where(
                is_combat_pa,
                self.phase_readout_pol_combat(pa_in),
                self.phase_readout_pol_shop(pa_in),
            )
            val_delta = torch.where(
                is_combat_pa,
                self.phase_readout_val_combat(pa_in),
                self.phase_readout_val_shop(pa_in),
            )
            pol_base = pol_base + pol_delta
            val_base = val_base + val_delta
        if self.use_physics_skip:
            if physics_summary is None:
                raise ValueError("use_physics_skip=True requires physics_summary")
            if physics_summary.ndim != 2 or int(physics_summary.shape[-1]) != self.physics_skip_dim:
                raise ValueError(
                    f"physics_summary must be [B, {self.physics_skip_dim}], "
                    f"got {tuple(physics_summary.shape)}"
                )
            ps = torch.nan_to_num(
                physics_summary.to(device=head_in.device, dtype=torch.float32),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            ).clamp(-10.0, 10.0).to(dtype=head_in.dtype)
            if (
                self.physics_summary_version == PHYSICS_SUMMARY_VERSION_LEGACY
                and self.physics_skip_dim > PHYSICS_SUMMARY_H3_START
            ):
                # v1 runtime compatibility: H3 columns 50..63 are masked to exact 0.0
                # before every skip/head read (new native fills them, old checkpoints
                # must remain bit-identical).
                ps = torch.cat(
                    [
                        ps[:, :PHYSICS_SUMMARY_H3_START],
                        torch.zeros_like(ps[:, PHYSICS_SUMMARY_H3_START:]),
                    ],
                    dim=-1,
                )
            pol_head_in = torch.cat([pol_base, ps], dim=-1)
            val_head_in = torch.cat([val_base, ps], dim=-1)
            head_in = val_head_in
        else:
            pol_head_in = pol_base
            val_head_in = val_base
            head_in = val_head_in
        # Actor/policy logits depend solely on public tokens; `privileged` is never read here.
        policy_logits = self._policy_logits(
            global_feats, pol_head_in, cls_ctx=pol_cls_out
        )
        ent_logits: torch.Tensor | None = None
        ent_selected_logits: torch.Tensor | None = None
        if self.policy_head_mode == "pointer_v1" and compute_pointer_entity:
            entity_mask_in = entity_mask
            bsz = pol_cls_out.shape[0]
            if sparse_pointer_entity and chosen_action_type is not None:
                at_all = chosen_action_type.to(
                    device=pol_cls_out.device, dtype=torch.long
                ).reshape(-1)
                if pointer_entity_active_idx is not None:
                    act_rows = pointer_entity_active_idx.to(
                        device=pol_cls_out.device, dtype=torch.long
                    ).reshape(-1)
                else:
                    use_ent = torch.zeros(
                        bsz, dtype=torch.bool, device=pol_cls_out.device
                    )
                    for t_id in (5, 6, 7, 8, 11, 13, 14, 15):
                        use_ent = use_ent | (at_all == t_id)
                    act_rows = torch.nonzero(use_ent, as_tuple=False).squeeze(1)
                ent_selected_logits = torch.full(
                    (bsz, POINTER_ENTITY_SEQ_LEN),
                    -1.0e9,
                    dtype=pol_cls_out.dtype,
                    device=pol_cls_out.device,
                )
                if act_rows.numel() > 0:
                    k_ent = int(act_rows.numel())
                    ent_bucket = next_fixed_bucket(k_ent)
                    at_a = at_all.index_select(0, act_rows)
                    at_pad = pad_first_dim(at_a, ent_bucket, 0)
                    cls_pad = pad_first_dim(
                        pol_cls_out.index_select(0, act_rows), ent_bucket, 0.0
                    )
                    enc_pad = pad_first_dim(
                        encoded.index_select(0, act_rows)[:, :POINTER_ENTITY_SEQ_LEN, :],
                        ent_bucket,
                        0.0,
                    )
                    type_a = self.pointer_type_embed(at_pad).to(dtype=pol_cls_out.dtype)
                    q_a = self.pointer_entity_query(torch.cat([cls_pad, type_a], dim=-1))
                    k_a = self.pointer_entity_key(enc_pad)
                    sel_pad = torch.bmm(k_a, q_a.unsqueeze(-1)).squeeze(-1) * (
                        self.d_model ** -0.5
                    )
                    sel_a = sel_pad[:k_ent]
                    if entity_mask_in is not None:
                        em_a = (
                            entity_mask_in.to(device=sel_a.device, dtype=torch.bool)
                            .index_select(0, act_rows)
                        )
                        if em_a.ndim == 2:
                            em_sel = em_a[:, :POINTER_ENTITY_SEQ_LEN]
                        else:
                            em_sel = em_a[
                                torch.arange(k_ent, device=sel_a.device),
                                at_a,
                                :POINTER_ENTITY_SEQ_LEN,
                            ]
                        sel_a = sel_a.masked_fill(~em_sel, -1.0e9)
                    ent_selected_logits.index_copy_(
                        0, act_rows, sel_a.to(dtype=ent_selected_logits.dtype)
                    )
            else:
                entity_keys = self.pointer_entity_key(
                    encoded[:, :POINTER_ENTITY_SEQ_LEN, :]
                )
                cls_exp = pol_cls_out.unsqueeze(1).expand(
                    -1, POINTER_NUM_ACTION_TYPES, -1
                )
                type_exp = (
                    self.pointer_type_embed.weight.unsqueeze(0)
                    .expand(bsz, -1, -1)
                    .to(dtype=pol_cls_out.dtype)
                )
                q_ent = self.pointer_entity_query(
                    torch.cat([cls_exp, type_exp], dim=-1)
                )
                ent_logits = torch.bmm(q_ent, entity_keys.transpose(1, 2)) * (
                    self.d_model ** -0.5
                )
                if entity_mask_in is not None:
                    em = entity_mask_in.to(device=ent_logits.device, dtype=torch.bool)
                    em = em[..., :POINTER_ENTITY_SEQ_LEN]
                    ent_logits = ent_logits.masked_fill(~em, -1e9)
            # `action_type_mask` is applied by callers after casting logits to fp32.
            del action_type_mask
        value_logits_out: torch.Tensor | None = None
        value_pub_out: torch.Tensor | None = None
        value_logits_pub_out: torch.Tensor | None = None
        value_priv_out: torch.Tensor | None = None
        value_logits_priv_out: torch.Tensor | None = None
        if self.use_privileged_critic:
            critic_in = val_cls_out.detach()
            aux_in = val_cls_out.detach()
            if privileged is not None and self.critic_mlp is not None:
                priv = privileged.to(device=critic_in.device, dtype=critic_in.dtype)
                if priv.shape[-1] != self.priv_dim:
                    raise ValueError(
                        f"Expected privileged width {self.priv_dim}, got {priv.shape[-1]}"
                    )
                value = self.critic_mlp(torch.cat([critic_in, priv], dim=-1))
            else:
                # Backward-compatible public value path when no privileged features are passed.
                value = self.value_head(critic_in).squeeze(-1)
        else:
            value_in = head_in.detach() if self.detach_value_trunk else head_in
            aux_in = val_cls_out
            if self.use_split_phase_heads:
                assert (
                    self.value_head_combat is not None
                    and self.value_head_shop is not None
                )
                is_combat = (global_feats[:, 1] > 0.5).unsqueeze(-1)
                if self.separate_physics_skip_heads:
                    assert (
                        self.value_skip_combat is not None
                        and self.value_skip_shop is not None
                    )
                    vc = F.linear(
                        value_in,
                        torch.cat(
                            [self.value_head_combat.weight, self.value_skip_combat.weight],
                            dim=1,
                        ),
                        self.value_head_combat.bias,
                    )
                    vs = F.linear(
                        value_in,
                        torch.cat(
                            [self.value_head_shop.weight, self.value_skip_shop.weight],
                            dim=1,
                        ),
                        self.value_head_shop.bias,
                    )
                else:
                    vc = self.value_head_combat(value_in)
                    vs = self.value_head_shop(value_in)
                if self.use_nonlinear_physics_skip:
                    assert (
                        self.value_skip_mlp_combat is not None
                        and self.value_skip_mlp_shop is not None
                    )
                    phys_val_in = value_in[:, -self.physics_skip_dim :]
                    val_ctx = (
                        val_cls_out
                        if self.use_context_conditioned_physics_skip
                        else None
                    )
                    vc = vc + self.value_skip_mlp_combat(phys_val_in, ctx=val_ctx)
                    vs = vs + self.value_skip_mlp_shop(phys_val_in, ctx=val_ctx)
                raw_v = torch.where(is_combat, vc, vs)
                if self.critic_mode == "hl_gauss":
                    value_logits_pub_out = raw_v
                    centers = self._hl_bin_centers.to(
                        device=value_logits_pub_out.device, dtype=torch.float32
                    )
                    value_pub_out = (
                        F.softmax(value_logits_pub_out.float(), dim=-1) * centers
                    ).sum(dim=-1)
                else:
                    value_pub_out = raw_v.squeeze(-1)
                value = value_pub_out
                value_logits_out = value_logits_pub_out

                if self.use_dual_privileged_critic and privileged is not None:
                    assert (
                        self.value_head_priv_combat is not None
                        and self.value_head_priv_shop is not None
                    )
                    priv = torch.nan_to_num(
                        privileged.to(device=value_in.device, dtype=value_in.dtype),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    if priv.shape[-1] != self.priv_dim:
                        raise ValueError(
                            f"Expected privileged width {self.priv_dim}, got {priv.shape[-1]}"
                        )
                    # Detach public trunk features so zero privileged gradient leaks
                    # into the shared encoder or actor policy.
                    priv_in = torch.cat([value_in.detach(), priv], dim=-1)
                    if self.separate_physics_skip_heads:
                        assert (
                            self.value_priv_skip_combat is not None
                            and self.value_priv_skip_shop is not None
                            and self.value_priv_extra_combat is not None
                            and self.value_priv_extra_shop is not None
                        )
                        vpc = F.linear(
                            priv_in,
                            torch.cat(
                                [
                                    self.value_head_priv_combat.weight,
                                    self.value_priv_skip_combat.weight,
                                    self.value_priv_extra_combat.weight,
                                ],
                                dim=1,
                            ),
                            self.value_head_priv_combat.bias,
                        )
                        vps = F.linear(
                            priv_in,
                            torch.cat(
                                [
                                    self.value_head_priv_shop.weight,
                                    self.value_priv_skip_shop.weight,
                                    self.value_priv_extra_shop.weight,
                                ],
                                dim=1,
                            ),
                            self.value_head_priv_shop.bias,
                        )
                    else:
                        vpc = self.value_head_priv_combat(priv_in)
                        vps = self.value_head_priv_shop(priv_in)
                    if self.use_nonlinear_physics_skip:
                        assert (
                            self.value_priv_skip_mlp_combat is not None
                            and self.value_priv_skip_mlp_shop is not None
                        )
                        phys_priv_in = value_in[:, -self.physics_skip_dim :].detach()
                        priv_ctx = (
                            val_cls_out.detach()
                            if self.use_context_conditioned_physics_skip
                            else None
                        )
                        vpc = vpc + self.value_priv_skip_mlp_combat(
                            phys_priv_in, ctx=priv_ctx
                        )
                        vps = vps + self.value_priv_skip_mlp_shop(
                            phys_priv_in, ctx=priv_ctx
                        )
                    raw_v_priv = torch.where(is_combat, vpc, vps)
                    if self.critic_mode == "hl_gauss":
                        value_logits_priv_out = raw_v_priv
                        centers = self._hl_bin_centers.to(
                            device=value_logits_priv_out.device, dtype=torch.float32
                        )
                        value_priv_out = (
                            F.softmax(value_logits_priv_out.float(), dim=-1) * centers
                        ).sum(dim=-1)
                    else:
                        value_priv_out = raw_v_priv.squeeze(-1)
                    value = value_priv_out
                    value_logits_out = value_logits_priv_out
            elif self.critic_mode == "hl_gauss":
                assert self.value_head is not None
                value_logits_out = self.value_head(value_in)
                centers = self._hl_bin_centers.to(
                    device=value_logits_out.device, dtype=torch.float32
                )
                value = (F.softmax(value_logits_out.float(), dim=-1) * centers).sum(dim=-1)
            else:
                assert self.value_head is not None
                value = self.value_head(value_in).squeeze(-1)
        out = {
            "policy_logits": policy_logits,
            "value": value,
            # ``features`` is the policy readout CLS (documented decoupled contract
            # when use_v42_decoupled_readout=True; value readout is ``val_head_in``).
            "features": pol_cls_out,
            "val_features": val_cls_out,
            "head_in": head_in,
            "pol_head_in": pol_head_in,
            "val_head_in": val_head_in,
        }
        if self.p_win_calib_head is not None:
            g_scale = float(self.p_win_trunk_grad_scale)
            if g_scale <= 0.0:
                pw_in = val_head_in.detach()
            elif g_scale < 1.0:
                pw_in = val_head_in.detach() + (val_head_in - val_head_in.detach()) * g_scale
            else:
                pw_in = val_head_in
            pw_logit = self.p_win_calib_head(pw_in).squeeze(-1)
            out["p_win_calib_logit"] = pw_logit
            out["p_win_prob"] = torch.sigmoid(pw_logit.float())
        if value_pub_out is not None:
            out["value_pub"] = value_pub_out
        if value_logits_pub_out is not None:
            out["value_logits_pub"] = value_logits_pub_out
        if value_priv_out is not None:
            out["value_priv"] = value_priv_out
        if value_logits_priv_out is not None:
            out["value_logits_priv"] = value_logits_priv_out
        if query_readout is not None:
            out["query_readout"] = query_readout
        if compute_aux_heads:
            out["p_win_logit"] = self.p_win_head(aux_in).squeeze(-1)
            out["ante_pred"] = self.ante_head(aux_in).squeeze(-1)
            if self.aux_survival_head is not None:
                out["aux_survival_logits"] = self.aux_survival_head(val_cls_out)
            if getattr(self, "aux_econ_head", None) is not None:
                out["aux_econ_logits"] = self.aux_econ_head(pol_cls_out)
        if value_logits_out is not None:
            out["value_logits"] = value_logits_out
        if self.policy_head_mode == "pointer_v1":
            if ent_logits is not None:
                out["pointer_entity_logits"] = ent_logits
            if ent_selected_logits is not None:
                out["pointer_entity_selected_logits"] = ent_selected_logits
            out["pointer_encoded"] = encoded
            assert hand_out is not None
            out["pointer_hand_out"] = hand_out
            card_args = (
                card_active,
                card_min,
                card_max,
                card_allowed,
                card_forced,
            )
            if (
                chosen_action_type is not None
                and chosen_entity_slot is not None
                and target_hand_mask is not None
                and all(a is not None for a in card_args)
            ):
                assert card_active is not None
                assert card_min is not None
                assert card_max is not None
                assert card_allowed is not None
                assert card_forced is not None
                card_logp, card_ent = self._pointer_card_target_terms(
                    encoded,
                    hand_out,
                    pad_mask,
                    chosen_action_type,
                    chosen_entity_slot,
                    target_hand_mask,
                    card_active,
                    card_min,
                    card_max,
                    card_allowed,
                    card_forced,
                    card_active_idx=card_active_idx,
                )
                out["card_target_log_prob"] = card_logp
                out["card_target_entropy"] = card_ent
        if self.enable_subset_scorer:
            assert hand_out is not None and hand_pad_mask is not None
            assert self.play_scorer is not None and self.disc_scorer is not None
            out["hand_out"] = hand_out
            out["hand_pad_mask"] = hand_pad_mask
            subset_args = (
                play_masks,
                play_feats,
                play_counts,
                disc_masks,
                disc_feats,
                disc_counts,
            )
            if all(a is not None for a in subset_args):
                hand_valid = (~hand_pad_mask).to(device=pol_cls_out.device)
                out["play_subset_logits"] = self.play_scorer(
                    pol_cls_out,
                    hand_out,
                    hand_valid,
                    play_masks,
                    play_feats,
                    play_counts,
                )
                out["disc_subset_logits"] = self.disc_scorer(
                    pol_cls_out,
                    hand_out,
                    hand_valid,
                    disc_masks,
                    disc_feats,
                    disc_counts,
                )
            elif any(a is not None for a in subset_args):
                raise ValueError(
                    "play_masks, play_feats, play_counts, disc_masks, disc_feats and "
                    "disc_counts must all be provided together for subset scoring"
                )
        return out


def model_kwargs_from_config(
    cfg: dict,
    *,
    dropout: float = 0.0,
    use_bf16_autocast: bool | None = None,
) -> dict:
    """Build constructor kwargs for a checkpoint config (legacy 44/47-token or 49-token)."""
    obs_version = normalize_obs_version(cfg.get("obs_version", DEFAULT_OBS_VERSION))
    layout = obs_layout_for_version(obs_version)
    is_v8 = obs_version != OBS_VERSION_V7
    if "global_token_dim" in cfg:
        global_token_dim = int(cfg["global_token_dim"])
    elif obs_version in (
        OBS_VERSION_V8,
        OBS_VERSION_V9,
        OBS_VERSION_V10,
        OBS_VERSION_V11,
    ):
        global_token_dim = layout.global_token_dim
    elif "group_dims" in cfg or "token_groups" in cfg:
        # v1-v6 checkpoints had no `global_token_dim`; they all used the legacy
        # `GLOBAL_DIM + 4` (177 + 4 = 181) global token width.
        global_token_dim = GLOBAL_DIM + 4
    else:
        global_token_dim = layout.global_token_dim
    kwargs: dict = {
        "d_model": int(cfg.get("d_model", 256)),
        "nhead": int(cfg.get("nhead", 4)),
        "num_layers": int(cfg.get("num_layers", 2)),
        "dim_feedforward": int(cfg.get("dim_feedforward", 1024)),
        "dropout": float(dropout),
        "num_actions": int(cfg.get("num_actions", NUM_MACRO_ACTIONS)),
        "use_pos_embedding": bool(cfg.get("use_pos_embedding", True)),
        "use_catalog_embeddings": bool(cfg.get("use_catalog_embeddings", True)),
        "policy_head_mode": str(cfg.get("policy_head_mode", "single")),
        "detach_value_trunk": bool(cfg.get("detach_value_trunk", False)),
        "use_privileged_critic": bool(cfg.get("use_privileged_critic", False)),
        "priv_dim": int(cfg.get("priv_dim", PRIV_DIM)),
        "critic_hidden_dim": int(cfg.get("critic_hidden_dim", 256)),
        "enable_subset_scorer": bool(cfg.get("enable_subset_scorer", False)),
        "obs_version": obs_version,
        "context_key_visible": bool(cfg.get("context_key_visible", is_v8)),
        "global_token_dim": global_token_dim,
        "play_score_prior_init": float(cfg.get("play_score_prior_init", 0.0)),
        "critic_mode": str(cfg.get("critic_mode", "scalar")),
        "critic_num_bins": int(cfg.get("critic_num_bins", 51)),
        "critic_vmin": float(
            cfg.get("value_v_min", cfg.get("critic_vmin", 0.0))
        ),
        "critic_vmax": float(
            cfg.get("value_v_max", cfg.get("critic_vmax", 1.0))
        ),
        "critic_sigma_ratio": float(cfg.get("critic_sigma_ratio", 0.75)),
        "use_post_readout_queries": bool(cfg.get("use_post_readout_queries", False)),
        "num_readout_queries": int(cfg.get("num_readout_queries", 4)),
        "use_split_phase_heads": bool(cfg.get("use_split_phase_heads", False)),
        "readout_fuse_mode": str(cfg.get("readout_fuse_mode", "add")),
        "use_physics_skip": bool(cfg.get("use_physics_skip", False)),
        "physics_skip_dim": int(cfg.get("physics_skip_dim", PHYSICS_SUMMARY_DIM)),
        "physics_summary_version": int(
            cfg.get(
                "physics_summary_version",
                PHYSICS_SUMMARY_VERSION_LEGACY,
            )
        ),
        "separate_physics_skip_heads": bool(
            cfg.get("separate_physics_skip_heads", False)
        ),
        "use_nonlinear_physics_skip": bool(
            cfg.get("use_nonlinear_physics_skip", False)
        ),
        "use_context_conditioned_physics_skip": bool(
            cfg.get("use_context_conditioned_physics_skip", False)
        ),
        "use_aux_survival_head": bool(
            cfg.get("use_aux_survival_head", False)
        ),
        "use_p_win_head": bool(cfg.get("use_p_win_head", False)),
        "p_win_trunk_grad_scale": float(cfg.get("p_win_trunk_grad_scale", 1.0)),
        "use_mean_pool_readout_skip": bool(
            cfg.get("use_mean_pool_readout_skip", False)
        ),
        "use_l2_readout_skip": bool(cfg.get("use_l2_readout_skip", False)),
        "use_phase_readout_adapter": bool(
            cfg.get("use_phase_readout_adapter", False)
        ),
        "use_dual_privileged_critic": bool(
            cfg.get("use_dual_privileged_critic", False)
        ),
        "use_v41_new_feature_adapter": bool(
            cfg.get("use_v41_new_feature_adapter", False)
        ),
        "v41_new_feature_init_std": float(
            cfg.get("v41_new_feature_init_std", V41_DEFAULT_NEW_FEATURE_INIT_STD)
        ),
        "v41_new_feature_init_scale": float(
            cfg.get("v41_new_feature_init_scale", V41_DEFAULT_NEW_FEATURE_INIT_SCALE)
        ),
        "use_v41_cls_readout": bool(cfg.get("use_v41_cls_readout", False)),
        "v41_cls_readout_init_std": float(
            cfg.get("v41_cls_readout_init_std", V41_DEFAULT_CLS_READOUT_INIT_STD)
        ),
        "v42_readout_mode": normalize_v42_readout_mode(
            cfg.get("v42_readout_mode", V42_DEFAULT_READOUT_MODE)
        ),
        "v42_readout_gate_init": float(
            cfg.get("v42_readout_gate_init", V42_DEFAULT_READOUT_GATE_INIT)
        ),
        "use_v42_decoupled_readout": bool(
            cfg.get("use_v42_decoupled_readout", False)
        ),
        "use_v42_layer_fused_pma": bool(
            cfg.get("use_v42_layer_fused_pma", False)
        ),
        "v42_pma_pol_queries": int(cfg.get("v42_pma_pol_queries", 4)),
        "v42_pma_val_queries": int(cfg.get("v42_pma_val_queries", 4)),
        "v43_val_l3_grad_scale": float(cfg.get("v43_val_l3_grad_scale", 1.0)),
        "use_v43_phase_routed_pma": bool(cfg.get("use_v43_phase_routed_pma", False)),
        "use_v43_combat_macro_gate": bool(cfg.get("use_v43_combat_macro_gate", False)),
        "use_deck_stake_film": bool(cfg.get("use_deck_stake_film", False)),
        "checkpoint_schema_version": int(cfg.get("checkpoint_schema_version", 1)),
    }
    if use_bf16_autocast is None:
        kwargs["use_bf16_autocast"] = bool(cfg.get("use_bf16_autocast", False))
    else:
        kwargs["use_bf16_autocast"] = bool(use_bf16_autocast)
    if "group_max_slots" in cfg or "group_dims" in cfg:
        group_max_slots = cfg.get("group_max_slots")
        group_dims = cfg.get("group_dims")
        if group_max_slots is None or group_dims is None:
            raise ValueError("checkpoint config must provide both group_dims and group_max_slots")
        kwargs["group_max_slots"] = {str(k): int(v) for k, v in group_max_slots.items()}
        kwargs["group_dims"] = {str(k): int(v) for k, v in group_dims.items()}
        if "token_groups" in cfg:
            kwargs["token_groups"] = [str(g) for g in cfg["token_groups"]]
        if "cat_fields" in cfg:
            kwargs["cat_fields"] = [str(f) for f in cfg["cat_fields"]]
        if "context_groups" in cfg:
            kwargs["context_groups"] = [str(g) for g in cfg["context_groups"]]
        else:
            # Legacy configs had no context tokens beyond the five entity groups.
            kwargs["context_groups"] = [
                str(g) for g in kwargs.get("token_groups", list(kwargs["group_max_slots"].keys()))
                if str(g) in CONTEXT_GROUPS
            ]
    return kwargs


PHYSICS_SKIP_PARAM_PREFIXES: tuple[str, ...] = (
    "pointer_type_skip_combat.",
    "pointer_type_skip_shop.",
    "value_skip_combat.",
    "value_skip_shop.",
    "value_priv_skip_combat.",
    "value_priv_skip_shop.",
    "value_priv_extra_combat.",
    "value_priv_extra_shop.",
    "pointer_type_skip_mlp_combat.",
    "pointer_type_skip_mlp_shop.",
    "v43_combat_macro_gate.",
    "v43_combat_macro_gate_scale",
    "deck_stake_film.",
    "value_skip_mlp_combat.",
    "value_skip_mlp_shop.",
    "value_priv_skip_mlp_combat.",
    "value_priv_skip_mlp_shop.",
    "mean_pool_ln.",
    "mean_pool_pol_skip.",
    "mean_pool_val_skip.",
    "l2_pool_ln.",
    "l2_pool_pol_skip.",
    "l2_pool_val_skip.",
    "p_win_calib_head.",
)


def compute_l2_readout_skip_l2_ratios(model: object) -> dict[str, float]:
    """Return L2 norm of zero-init pre-collapse L2 readout-skip projections."""
    if not bool(getattr(model, "use_l2_readout_skip", False)):
        return {}
    out: dict[str, float] = {}
    with torch.no_grad():
        for label, attr in (
            ("pol", "l2_pool_pol_skip"),
            ("val", "l2_pool_val_skip"),
        ):
            mod = getattr(model, attr, None)
            if mod is None:
                continue
            out[label] = round(float(mod.weight.detach().float().norm().item()), 6)
    return out


def compute_phase_readout_adapter_l2_ratios(model: object) -> dict[str, float]:
    """Return L2 norm of zero-init phase-separated readout adapter projections."""
    if not bool(getattr(model, "use_phase_readout_adapter", False)):
        return {}
    out: dict[str, float] = {}
    with torch.no_grad():
        for label, attr in (
            ("pol_combat", "phase_readout_pol_combat"),
            ("pol_shop", "phase_readout_pol_shop"),
            ("val_combat", "phase_readout_val_combat"),
            ("val_shop", "phase_readout_val_shop"),
        ):
            mod = getattr(model, attr, None)
            if mod is None:
                continue
            out[label] = round(float(mod.weight.detach().float().norm().item()), 6)
    return out


def compute_readout_skip_l2_ratios(model: object) -> dict[str, float]:
    """Return L2 norm of zero-init `mean_pool` readout-skip projections."""
    if not bool(getattr(model, "use_mean_pool_readout_skip", False)):
        return {}
    out: dict[str, float] = {}
    with torch.no_grad():
        for label, attr in (
            ("pol", "mean_pool_pol_skip"),
            ("val", "mean_pool_val_skip"),
        ):
            mod = getattr(model, attr, None)
            if mod is None:
                continue
            out[label] = round(float(mod.weight.detach().float().norm().item()), 6)
    return out


def compute_mlp_l2_ratios(model: object) -> dict[str, float]:
    """Return `mlp_fc2_l2 / max(base_l2, 1e-12)` for nonlinear physics-skip MLPs."""
    if not bool(getattr(model, "use_nonlinear_physics_skip", False)):
        return {}
    pairs = (
        ("pol_combat", "pointer_type_head_combat", "pointer_type_skip_mlp_combat"),
        ("pol_shop", "pointer_type_head_shop", "pointer_type_skip_mlp_shop"),
        ("val_combat", "value_head_combat", "value_skip_mlp_combat"),
        ("val_shop", "value_head_shop", "value_skip_mlp_shop"),
    )
    out: dict[str, float] = {}
    with torch.no_grad():
        for label, head_name, mlp_name in pairs:
            head = getattr(model, head_name, None)
            mlp = getattr(model, mlp_name, None)
            if head is None or mlp is None:
                continue
            base_l2 = float(head.weight.detach().float().norm().item())
            mlp_l2 = float(mlp.fc2.weight.detach().float().norm().item())
            out[label] = round(mlp_l2 / max(base_l2, 1e-12), 6)
    return out


def model_uses_privileged_inputs(model: object) -> bool:
    """True when the model consumes training-only privileged 32d features."""
    return bool(
        getattr(model, "use_privileged_critic", False)
        or getattr(model, "use_dual_privileged_critic", False)
    )


def compute_skip_l2_ratios(model: object) -> dict[str, float]:
    """Return `skip_l2 / max(base_l2, 1e-12)` for split policy & value heads."""
    if not bool(getattr(model, "use_physics_skip", False)):
        return {}
    skip_dim = int(getattr(model, "physics_skip_dim", 0) or 0)
    if skip_dim <= 0:
        return {}
    sep = bool(getattr(model, "separate_physics_skip_heads", False))
    pairs = (
        ("pol_combat", "pointer_type_head_combat", "pointer_type_skip_combat"),
        ("pol_shop", "pointer_type_head_shop", "pointer_type_skip_shop"),
        ("val_combat", "value_head_combat", "value_skip_combat"),
        ("val_shop", "value_head_shop", "value_skip_shop"),
    )
    out: dict[str, float] = {}
    with torch.no_grad():
        for label, head_name, skip_name in pairs:
            head = getattr(model, head_name, None)
            if head is None:
                continue
            if sep:
                sk = getattr(model, skip_name, None)
                if sk is None:
                    continue
                base_l2 = float(head.weight.detach().float().norm().item())
                skip_l2 = float(sk.weight.detach().float().norm().item())
            else:
                w = head.weight.detach().float()
                if w.shape[1] <= skip_dim:
                    continue
                base_dim = w.shape[1] - skip_dim
                base_l2 = float(w[:, :base_dim].norm().item())
                skip_l2 = float(w[:, base_dim:].norm().item())
            out[label] = round(skip_l2 / max(base_l2, 1e-12), 6)
    return out
