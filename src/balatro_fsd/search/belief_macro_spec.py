"""Contract scaffold for Belief-Aware Macro Value Search & Self-Distillation.

Defines:
- High-leverage macro branch eligibility filters (offline teacher compute
  routing only; zero inference heuristics or action overrides).
- Validated ``BeliefMacroRecord`` teacher targets produced from public-state
  belief resampling (``K >= 16``, mirroring ``crates/balatro-core/src/public_reseed.rs``).
- Strict seed isolation blocking ``GOLD_HOLDOUT*`` / ``SEALED_HOLDOUT*`` and
  restricting teacher search to ``EXIT_TRAIN_`` by default.
- Entry calibration gate (``val_ece_pwin < 0.03`` across all 15 decks) and
  paired statistical significance checker.
- Strictly ``fp32`` masked ``KL(pi_search || pi_theta)`` distillation loss.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

# Minimum independent public-state belief resamples per macro branch.
MIN_BELIEF_SAMPLES: int = 16

# Mandatory entry gate across all 15 decks before enabling the macro teacher.
MAX_ENTRY_VAL_ECE_PWIN: float = 0.03

# Seed isolation policy aligned with review/postmortem.py and seed_registry.py.
DEFAULT_ALLOWED_SEARCH_SEED_PREFIXES: tuple[str, ...] = ("EXIT_TRAIN_",)
FORBIDDEN_SEARCH_SEED_PREFIXES: tuple[str, ...] = ("GOLD_HOLDOUT", "SEALED_HOLDOUT")

# Pointer action type constants matching crates/balatro-core/src/pointer.rs.
POINTER_ACT_SELECT_BLIND: int = 0
POINTER_ACT_SKIP_BLIND: int = 1
POINTER_ACT_CASH_OUT: int = 2
POINTER_ACT_PLAY_SUBSET: int = 3
POINTER_ACT_DISCARD_SUBSET: int = 4
POINTER_ACT_BUY_SHOP_ITEM: int = 5
POINTER_ACT_BUY_AND_USE_SHOP_ITEM: int = 6
POINTER_ACT_BUY_VOUCHER: int = 7
POINTER_ACT_BUY_PACK: int = 8
POINTER_ACT_REROLL_SHOP: int = 9
POINTER_ACT_NEXT_ROUND: int = 10
POINTER_ACT_PICK_PACK_ITEM: int = 11
POINTER_ACT_SKIP_PACK: int = 12
POINTER_ACT_SELL_JOKER: int = 13
POINTER_ACT_SELL_CONSUMABLE: int = 14
POINTER_ACT_USE_CONSUMABLE: int = 15
POINTER_ACT_REROLL_BOSS: int = 16

MACRO_BRANCH_CATEGORIES: tuple[str, ...] = (
    "shop_buy_sell_reroll",
    "booster_pack",
    "blind_skip",
    "interest_preservation",
    "joker_swap",
    "boss_counterplay",
)

_SUBSET_ONLY_ACTION_TYPES: frozenset[int] = frozenset(
    {POINTER_ACT_PLAY_SUBSET, POINTER_ACT_DISCARD_SUBSET}
)

_SIMPLEX_SUM_TOL: float = 1.0e-5
_ILLEGAL_PROB_TOL: float = 1.0e-8


@dataclass(frozen=True)
class MacroBranchSpec:
    """Specification of a high-leverage offline teacher search branch point."""

    name: str
    category: str
    phases: tuple[str, ...]
    action_types: tuple[int, ...]
    horizon_antes: tuple[int, int] = (1, 3)
    requires_public_reseed: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if self.category not in MACRO_BRANCH_CATEGORIES:
            raise ValueError(
                f"Unknown macro branch category {self.category!r}; "
                f"expected one of {MACRO_BRANCH_CATEGORIES}"
            )
        if not self.requires_public_reseed:
            raise ValueError("MacroBranchSpec must keep requires_public_reseed=True")
        lo, hi = self.horizon_antes
        if lo < 1 or hi < lo:
            raise ValueError(f"Invalid horizon_antes {self.horizon_antes!r}")


DEFAULT_MACRO_BRANCH_SPECS: tuple[MacroBranchSpec, ...] = (
    MacroBranchSpec(
        name="shop_buy_sell_reroll",
        category="shop_buy_sell_reroll",
        phases=("shop",),
        action_types=(
            POINTER_ACT_BUY_SHOP_ITEM,
            POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
            POINTER_ACT_BUY_VOUCHER,
            POINTER_ACT_BUY_PACK,
            POINTER_ACT_REROLL_SHOP,
            POINTER_ACT_SELL_JOKER,
            POINTER_ACT_SELL_CONSUMABLE,
            POINTER_ACT_USE_CONSUMABLE,
        ),
        horizon_antes=(1, 3),
        description="Shop purchases, sales, vouchers, pack opens, and rerolls.",
    ),
    MacroBranchSpec(
        name="booster_pack",
        category="booster_pack",
        phases=("pack_opening",),
        action_types=(POINTER_ACT_PICK_PACK_ITEM, POINTER_ACT_SKIP_PACK),
        horizon_antes=(1, 3),
        description="Booster pack card selection or skip decisions.",
    ),
    MacroBranchSpec(
        name="blind_skip",
        category="blind_skip",
        phases=("blind_select",),
        action_types=(POINTER_ACT_SELECT_BLIND, POINTER_ACT_SKIP_BLIND),
        horizon_antes=(1, 2),
        description="Blind play vs. skip tag tradeoff.",
    ),
    MacroBranchSpec(
        name="interest_preservation",
        category="interest_preservation",
        phases=("shop",),
        action_types=(
            POINTER_ACT_BUY_SHOP_ITEM,
            POINTER_ACT_BUY_VOUCHER,
            POINTER_ACT_BUY_PACK,
            POINTER_ACT_REROLL_SHOP,
            POINTER_ACT_NEXT_ROUND,
            POINTER_ACT_SELL_JOKER,
            POINTER_ACT_SELL_CONSUMABLE,
        ),
        horizon_antes=(1, 3),
        description="Shop decisions sensitive to $5 interest thresholds.",
    ),
    MacroBranchSpec(
        name="joker_swap",
        category="joker_swap",
        phases=("shop", "selecting_hand"),
        action_types=(POINTER_ACT_BUY_SHOP_ITEM, POINTER_ACT_SELL_JOKER),
        horizon_antes=(1, 3),
        description="Slot-constrained Joker swap or build pivot.",
    ),
    MacroBranchSpec(
        name="boss_counterplay",
        category="boss_counterplay",
        phases=("blind_select", "shop", "selecting_hand"),
        action_types=(
            POINTER_ACT_SKIP_BLIND,
            POINTER_ACT_SELL_JOKER,
            POINTER_ACT_USE_CONSUMABLE,
            POINTER_ACT_REROLL_BOSS,
        ),
        horizon_antes=(1, 2),
        description="Boss blind reroll, counter-sell, or consumable counterplay.",
    ),
)


def _normalize_phase(phase: str) -> str:
    return str(phase or "").strip().lower()


def _is_near_interest_threshold(dollars: float | None, interest_step: int = 5) -> bool:
    if dollars is None or isinstance(dollars, bool):
        return False
    val = float(dollars)
    if not math.isfinite(val) or val < 0.0 or interest_step <= 0:
        return False
    # Flag shop states within one purchase band above an interest multiple
    # (capped at the standard $25..$35 decision band where $5 interest matters).
    return val <= 35.0 and (val >= float(interest_step))


def classify_macro_branch(
    phase: str,
    *,
    legal_action_types: Sequence[int] | None = None,
    action_type: int | None = None,
    is_boss_blind: bool = False,
    dollars: float | None = None,
    interest_step: int = 5,
    has_joker_slot_pressure: bool = False,
    is_subset_only_combat: bool = False,
) -> str | None:
    """Classify whether a decision point is an eligible macro search branch.

    Returns the macro branch category name from ``MACRO_BRANCH_CATEGORIES`` or
    ``None`` for unsearched routine decisions (such as pure combat card subset
    selection). This only routes offline teacher search compute; it never
    selects or overrides actions.
    """
    p = _normalize_phase(phase)
    actions: set[int] = set()
    if legal_action_types is not None:
        actions.update(int(a) for a in legal_action_types)
    if action_type is not None:
        actions.add(int(action_type))

    # Leave solved tactical SubsetScorer combat decisions unsearched.
    if is_subset_only_combat:
        return None
    if p == "selecting_hand":
        if actions and actions.issubset(_SUBSET_ONLY_ACTION_TYPES):
            return None
        if POINTER_ACT_REROLL_BOSS in actions or (
            is_boss_blind
            and bool(actions & {POINTER_ACT_SELL_JOKER, POINTER_ACT_USE_CONSUMABLE})
        ):
            return "boss_counterplay"
        if has_joker_slot_pressure and POINTER_ACT_SELL_JOKER in actions:
            return "joker_swap"
        return None

    # Boss reroll or boss blind counterplay in blind_select / shop.
    if POINTER_ACT_REROLL_BOSS in actions or (
        is_boss_blind and p == "blind_select" and POINTER_ACT_SKIP_BLIND in actions
    ):
        return "boss_counterplay"

    if p == "blind_select":
        if POINTER_ACT_SKIP_BLIND in actions or (
            not actions and action_type is None
        ):
            return "blind_skip"
        return None

    if p == "pack_opening":
        if not actions or bool(
            actions & {POINTER_ACT_PICK_PACK_ITEM, POINTER_ACT_SKIP_PACK}
        ):
            return "booster_pack"
        return None

    if p == "shop":
        if has_joker_slot_pressure and (
            not actions
            or bool(actions & {POINTER_ACT_BUY_SHOP_ITEM, POINTER_ACT_SELL_JOKER})
        ):
            return "joker_swap"
        if _is_near_interest_threshold(dollars, interest_step=interest_step):
            return "interest_preservation"
        if not actions or bool(
            actions
            & {
                POINTER_ACT_BUY_SHOP_ITEM,
                POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
                POINTER_ACT_BUY_VOUCHER,
                POINTER_ACT_BUY_PACK,
                POINTER_ACT_REROLL_SHOP,
                POINTER_ACT_SELL_JOKER,
                POINTER_ACT_SELL_CONSUMABLE,
                POINTER_ACT_USE_CONSUMABLE,
            }
        ):
            return "shop_buy_sell_reroll"
        return None

    return None


def is_macro_branch(
    phase: str,
    *,
    legal_action_types: Sequence[int] | None = None,
    action_type: int | None = None,
    is_boss_blind: bool = False,
    dollars: float | None = None,
    interest_step: int = 5,
    has_joker_slot_pressure: bool = False,
    is_subset_only_combat: bool = False,
) -> bool:
    """Return True when the state is eligible for offline macro value search."""
    return (
        classify_macro_branch(
            phase,
            legal_action_types=legal_action_types,
            action_type=action_type,
            is_boss_blind=is_boss_blind,
            dollars=dollars,
            interest_step=interest_step,
            has_joker_slot_pressure=has_joker_slot_pressure,
            is_subset_only_combat=is_subset_only_combat,
        )
        is not None
    )


def validate_search_seed_prefix(
    seed: str,
    *,
    allowed_prefixes: Sequence[str] = DEFAULT_ALLOWED_SEARCH_SEED_PREFIXES,
    forbidden_prefixes: Sequence[str] = FORBIDDEN_SEARCH_SEED_PREFIXES,
) -> str:
    """Validate that a seed belongs to an allowed teacher search namespace.

    Strictly rejects ``GOLD_HOLDOUT*`` and ``SEALED_HOLDOUT*`` prefixes first,
    even if a caller customizes ``allowed_prefixes``.
    """
    seed_s = str(seed or "").strip()
    if not seed_s:
        raise ValueError("Search seed must be a non-empty string")
    normalized = seed_s.upper()
    for prefix in forbidden_prefixes:
        if normalized.startswith(str(prefix).upper()):
            raise ValueError(
                f"Refusing macro search on sealed holdout seed {seed_s!r} "
                f"(forbidden prefixes: {tuple(forbidden_prefixes)})"
            )
    if not any(normalized.startswith(str(p).upper()) for p in allowed_prefixes):
        raise ValueError(
            f"Refusing macro search on seed {seed_s!r}; "
            f"allowed prefixes: {tuple(allowed_prefixes)}"
        )
    return seed_s


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class BeliefMacroRecord:
    """Validated teacher target record produced by Belief-Aware Macro Search."""

    seed: str
    deck: str
    stake: int
    ante: int
    phase: str
    branch_category: str
    pi_search: tuple[float, ...]
    v_search: float
    belief_k: int
    public_state_only: bool = True
    legal_mask: tuple[bool, ...] | None = None
    round_num: int = 1
    horizon_antes: int = 1
    snapshot_digest: str = ""
    teacher_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "pi_search", tuple(float(p) for p in self.pi_search))
        object.__setattr__(self, "v_search", float(self.v_search))
        if self.legal_mask is not None:
            object.__setattr__(
                self, "legal_mask", tuple(bool(m) for m in self.legal_mask)
            )
        self.validate()

    def validate(self) -> None:
        """Validate schema invariants, belief budget, probability simplex, and seed."""
        validate_search_seed_prefix(self.seed)
        if not self.public_state_only:
            raise ValueError("BeliefMacroRecord requires public_state_only=True")
        if not str(self.deck or "").strip():
            raise ValueError("deck must be a non-empty string")
        if not _is_exact_int(self.stake) or not (1 <= self.stake <= 8):
            raise ValueError(f"stake must be an int in 1..=8, got {self.stake!r}")
        if not _is_exact_int(self.ante) or self.ante < 1:
            raise ValueError(f"ante must be an int >= 1, got {self.ante!r}")
        if not _is_exact_int(self.round_num) or self.round_num < 1:
            raise ValueError(f"round_num must be an int >= 1, got {self.round_num!r}")
        if not _is_exact_int(self.horizon_antes) or self.horizon_antes < 1:
            raise ValueError(
                f"horizon_antes must be an int >= 1, got {self.horizon_antes!r}"
            )
        if not _is_exact_int(self.belief_k) or self.belief_k < MIN_BELIEF_SAMPLES:
            raise ValueError(
                f"belief_k must be an int >= {MIN_BELIEF_SAMPLES}, got {self.belief_k!r}"
            )
        if not str(self.phase or "").strip():
            raise ValueError("phase must be a non-empty string")
        if self.branch_category not in MACRO_BRANCH_CATEGORIES:
            raise ValueError(
                f"Unknown branch_category {self.branch_category!r}; "
                f"expected one of {MACRO_BRANCH_CATEGORIES}"
            )
        if not math.isfinite(self.v_search) or not (0.0 <= self.v_search <= 1.0):
            raise ValueError(
                f"v_search must be a finite probability in [0, 1], got {self.v_search!r}"
            )
        if not self.pi_search:
            raise ValueError("pi_search must be non-empty")
        total = 0.0
        for idx, p in enumerate(self.pi_search):
            if not math.isfinite(p) or p < 0.0:
                raise ValueError(
                    f"pi_search[{idx}] must be finite and >= 0.0, got {p!r}"
                )
            total += p
        if abs(total - 1.0) > _SIMPLEX_SUM_TOL:
            raise ValueError(
                f"pi_search must sum to 1.0 (tol={_SIMPLEX_SUM_TOL}), got {total:.8f}"
            )
        if self.legal_mask is not None:
            if len(self.legal_mask) != len(self.pi_search):
                raise ValueError(
                    f"legal_mask length {len(self.legal_mask)} does not match "
                    f"pi_search length {len(self.pi_search)}"
                )
            if not any(self.legal_mask):
                raise ValueError("legal_mask must have at least one legal action")
            for idx, (is_legal, p) in enumerate(
                zip(self.legal_mask, self.pi_search, strict=True)
            ):
                if not is_legal and p > _ILLEGAL_PROB_TOL:
                    raise ValueError(
                        f"pi_search[{idx}]={p!r} places mass on an illegal action"
                    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        return {
            "seed": self.seed,
            "deck": self.deck,
            "stake": self.stake,
            "ante": self.ante,
            "round_num": self.round_num,
            "phase": self.phase,
            "branch_category": self.branch_category,
            "horizon_antes": self.horizon_antes,
            "belief_k": self.belief_k,
            "public_state_only": self.public_state_only,
            "pi_search": list(self.pi_search),
            "v_search": self.v_search,
            "legal_mask": list(self.legal_mask) if self.legal_mask is not None else None,
            "snapshot_digest": self.snapshot_digest,
            "teacher_id": self.teacher_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BeliefMacroRecord:
        """Deserialize and validate a record from a mapping."""
        return cls(
            seed=str(data["seed"]),
            deck=str(data["deck"]),
            stake=int(data["stake"]),
            ante=int(data["ante"]),
            round_num=int(data.get("round_num", 1)),
            phase=str(data["phase"]),
            branch_category=str(data["branch_category"]),
            horizon_antes=int(data.get("horizon_antes", 1)),
            belief_k=int(data["belief_k"]),
            public_state_only=bool(data.get("public_state_only", True)),
            pi_search=tuple(float(p) for p in data["pi_search"]),
            v_search=float(data["v_search"]),
            legal_mask=(
                tuple(bool(m) for m in data["legal_mask"])
                if data.get("legal_mask") is not None
                else None
            ),
            snapshot_digest=str(data.get("snapshot_digest", "")),
            teacher_id=str(data.get("teacher_id", "")),
        )


def check_entry_calibration_gate(
    val_ece_by_deck: Mapping[str, float],
    *,
    mean_pred_by_deck: Mapping[str, float] | None = None,
    target_rate_by_deck: Mapping[str, float] | None = None,
    max_ece: float = MAX_ENTRY_VAL_ECE_PWIN,
    max_abs_bias: float = 0.05,
) -> tuple[bool, list[str]]:
    """Verify the mandatory ``val_ece_pwin < 0.03`` entry gate across decks.

    Optionally checks signed calibration bias (``mean_pred - target_rate``) to
    ensure deck-specific pessimistic bias (such as ``b_plasma``) is resolved.
    """
    reasons: list[str] = []
    if not val_ece_by_deck:
        return False, ["val_ece_by_deck is empty"]
    for deck, ece in sorted(val_ece_by_deck.items()):
        ece_f = float(ece)
        if not math.isfinite(ece_f):
            reasons.append(f"{deck}: non-finite val_ece_pwin={ece!r}")
        elif ece_f >= max_ece:
            reasons.append(
                f"{deck}: val_ece_pwin={ece_f:.4f} >= threshold {max_ece:.4f}"
            )
    if mean_pred_by_deck is not None and target_rate_by_deck is not None:
        for deck in sorted(set(mean_pred_by_deck) | set(target_rate_by_deck)):
            if deck not in mean_pred_by_deck or deck not in target_rate_by_deck:
                reasons.append(f"{deck}: missing bias stats")
                continue
            pred = float(mean_pred_by_deck[deck])
            targ = float(target_rate_by_deck[deck])
            if not (math.isfinite(pred) and math.isfinite(targ)):
                reasons.append(f"{deck}: non-finite bias stats")
                continue
            bias = pred - targ
            if abs(bias) > max_abs_bias:
                reasons.append(
                    f"{deck}: calibration bias={bias:+.4f} exceeds +/-{max_abs_bias:.4f}"
                )
    return len(reasons) == 0, reasons


@dataclass(frozen=True)
class PairedSignificanceResult:
    """Result of a paired binary win-rate comparison (candidate vs. baseline)."""

    n_games: int
    win_rate_baseline: float
    win_rate_candidate: float
    delta: float
    se: float
    z_score: float
    wins_only_candidate: int
    wins_only_baseline: int
    passed: bool


def evaluate_paired_significance(
    wins_baseline: Sequence[int | bool],
    wins_candidate: Sequence[int | bool],
    *,
    min_delta: float = 0.05,
    z_threshold: float = 1.645,
) -> PairedSignificanceResult:
    """Evaluate paired win-rate gain and one-sided z-score over matched seeds."""
    n = len(wins_baseline)
    if n == 0 or len(wins_candidate) != n:
        raise ValueError(
            "wins_baseline and wins_candidate must be non-empty and equal length"
        )
    b_vals: list[int] = []
    c_vals: list[int] = []
    for i, (b, c) in enumerate(zip(wins_baseline, wins_candidate, strict=True)):
        bi = int(b)
        ci = int(c)
        if bi not in (0, 1) or ci not in (0, 1):
            raise ValueError(f"Binary outcomes required at index {i}, got ({b!r}, {c!r})")
        b_vals.append(bi)
        c_vals.append(ci)

    rate_b = sum(b_vals) / n
    rate_c = sum(c_vals) / n
    delta = rate_c - rate_b
    only_c = sum(
        1 for b, c in zip(b_vals, c_vals, strict=True) if c == 1 and b == 0
    )
    only_b = sum(
        1 for b, c in zip(b_vals, c_vals, strict=True) if b == 1 and c == 0
    )

    # Exact paired difference sample standard error (SE of mean(c_i - b_i)).
    mean_d = delta
    var_d = sum(
        ((c - b) - mean_d) ** 2 for b, c in zip(b_vals, c_vals, strict=True)
    ) / max(1, n - 1)
    se = math.sqrt(var_d / n) if n > 1 else 0.0
    if se > 0.0:
        z_score = delta / se
    elif delta > 0.0:
        z_score = float("inf")
    elif delta < 0.0:
        z_score = float("-inf")
    else:
        z_score = 0.0

    passed = delta >= min_delta and z_score >= z_threshold
    return PairedSignificanceResult(
        n_games=n,
        win_rate_baseline=rate_b,
        win_rate_candidate=rate_c,
        delta=delta,
        se=se,
        z_score=z_score,
        wins_only_candidate=only_c,
        wins_only_baseline=only_b,
        passed=passed,
    )


def belief_macro_kl_loss(
    student_logits: torch.Tensor,
    pi_search: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
    *,
    temperature: float = 1.0,
    reduction: str = "mean",
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Strictly ``fp32`` masked ``KL(pi_search || pi_theta)`` distillation loss.

    - Forces ``fp32`` arithmetic internally even when ``student_logits`` or
      ``pi_search`` are ``bf16`` / ``fp16``.
    - Accepts 1D ``[A]`` or 2D ``[B, A]`` tensors with matching shapes.
    - Uses ``torch.where`` on valid finite support so masked ``NaN`` / ``Inf``
      entries in illegal logits contribute exact ``0.0`` in forward and backward.
    - Returns exact ``0.0`` (with safe graph connection for ``.backward()``) on
      empty masks or rows with no valid finite support.
    """
    import torch
    import torch.nn.functional as F

    if reduction not in ("mean", "sum", "none"):
        raise ValueError(
            f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'"
        )
    if student_logits.shape != pi_search.shape:
        raise ValueError(
            f"Shape mismatch: student_logits {tuple(student_logits.shape)} vs "
            f"pi_search {tuple(pi_search.shape)}"
        )
    if student_logits.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D or 2D tensors, got shape {tuple(student_logits.shape)}"
        )

    squeezed = student_logits.ndim == 1
    s_raw = student_logits.to(dtype=torch.float32)
    t_raw = pi_search.to(dtype=torch.float32)
    if squeezed:
        s_raw = s_raw.unsqueeze(0)
        t_raw = t_raw.unsqueeze(0)

    if s_raw.shape[0] == 0:
        zero_vec = s_raw.new_zeros((0,), dtype=torch.float32)
        if reduction == "none":
            return zero_vec
        return (s_raw * 0.0).sum()

    if legal_mask is None:
        mask = torch.ones_like(s_raw, dtype=torch.bool)
    else:
        mask = legal_mask.to(device=s_raw.device, dtype=torch.bool)
        if squeezed and mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != s_raw.shape:
            raise ValueError(
                f"legal_mask shape {tuple(mask.shape)} does not match "
                f"student_logits shape {tuple(s_raw.shape)}"
            )

    temp = max(float(temperature), 1.0e-6)
    inv_t = 1.0 / temp

    valid = mask & torch.isfinite(s_raw) & torch.isfinite(t_raw)
    zeros = torch.zeros_like(s_raw)

    # Normalize teacher distribution over valid finite non-negative support.
    t_nonneg = torch.where(valid, t_raw.clamp_min(0.0), zeros)
    t_sum = t_nonneg.sum(dim=-1, keepdim=True)
    has_support = (t_sum > eps).squeeze(-1) & valid.any(dim=-1)
    safe_sum = torch.where(t_sum > eps, t_sum, torch.ones_like(t_sum))
    p_t = torch.where(valid, t_nonneg / safe_sum, zeros)

    # Numerically stable masked log_softmax for student logits in fp32.
    s_safe = torch.where(valid, s_raw * inv_t, zeros)
    valid = valid & torch.isfinite(s_safe)
    neg_inf = -float("inf")
    s_max = s_safe.masked_fill(~valid, neg_inf).amax(dim=-1, keepdim=True)
    s_max = torch.where(has_support.unsqueeze(-1), s_max, torch.zeros_like(s_max))
    s_shift = torch.where(valid, s_safe - s_max, zeros)
    s_masked = torch.where(valid, s_shift, torch.full_like(s_shift, -1.0e9))
    log_s = F.log_softmax(s_masked, dim=-1)

    # KL(p_t || p_s) = sum p_t * (log(p_t) - log(p_s)) on support where p_t > 0.
    pos_t = valid & (p_t > 0.0)
    log_t = torch.where(pos_t, torch.log(p_t.clamp_min(eps)), zeros)
    kl_terms = torch.where(pos_t, p_t * (log_t - log_s), zeros)
    kl = kl_terms.sum(dim=-1) * (temp * temp)
    # Keep zero gradient path attached when all entries are masked out,
    # without letting NaN/Inf in illegal logits poison zero_anchor.
    zero_anchor = torch.where(valid, s_raw, zeros).mul(0.0).sum(dim=-1)
    kl = torch.where(
        has_support & torch.isfinite(kl),
        kl.clamp_min(0.0),
        zero_anchor,
    ).to(dtype=torch.float32)

    if reduction == "none":
        return kl.squeeze(0) if squeezed else kl
    if reduction == "sum":
        return kl.sum().to(dtype=torch.float32)
    return kl.mean().to(dtype=torch.float32)
