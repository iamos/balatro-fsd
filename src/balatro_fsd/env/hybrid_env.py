"""Phase 3B/3C Hybrid-Env: Rust combat solver inside `step()`, Public-State-Only `macro_v2` + `obs_v2`."""  # noqa: E501

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from balatro_fsd.training.encoder import (
    HYBRID_OBS_DIM,
    NUM_JOKER_IDS,
    NUM_MACRO_ACTIONS,
    encode_hybrid_obs_and_mask,
    macro_id_to_action,
)

_LOG = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INFER_BIN = REPO_ROOT / "target" / "release" / "balatro-infer"

DEFAULT_REWARD_CONFIG: dict[str, float] = {
    "consumable_use_bonus": 0.35,
    "unused_consumable_penalty": 0.25,
    "interest_cap_bonus": 0.35,
    "reroll_rich_bonus": 0.12,
    "early_joker_bonus": 0.05,
    "sell_upgrade_bonus": 0.20,
    "joker_upgrade_bonus": 0.35,
    "skip_good_tag_bonus": 0.50,
    "voucher_buy_bonus": 0.15,
    "planet_levelup_bonus": 0.15,
    "boss_clear_bonus": 4.0,
    "win_bonus": 100.0,
    "zero_discard_penalty": 0.0,
}


def _total_planet_levels(snap: dict[str, Any] | None) -> int:
    if not snap:
        return 0
    return sum(max(0, int(h.get("level", 1)) - 1) for h in (snap.get("poker_hands") or []))


_HIGH_VALUE_TAGS: frozenset[str] = frozenset(
    {
        "tag_investment",
        "tag_negative",
        "tag_polychrome",
        "tag_rare",
        "tag_double",
        "tag_coupon",
        "tag_voucher",
    }
)


def _joker_power_score(card: dict[str, Any]) -> float:
    xm = max(1.0, float(card.get("x_mult_val", 1.0)))
    xm_bonus = (xm - 1.0) * 60.0 if xm > 1.0 else 0.0
    return (
        xm_bonus
        + float(card.get("mult_val", 0.0))
        + float(card.get("chips_val", 0.0)) * 0.25
        + (25.0 if card.get("is_scaling") else 0.0)
    )


class BalatroHybridEnv(gym.Env[np.ndarray, int]):
    """Gymnasium environment compressing Balatro combat via `balatro-solver` into 33 `macro_v2` actions."""  # noqa: E501

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        infer_bin: Path | str = DEFAULT_INFER_BIN,
        stake: int = 1,
        seed_prefix: str = "HYBRID_PPO_",
        max_steps: int = 1500,
        reward_mode: str = "v1",
        reward_config: dict[str, float] | None = None,
        hard_seeds: list[str] | None = None,
        num_macro_actions: int = NUM_MACRO_ACTIONS,
    ) -> None:
        super().__init__()
        self._infer_bin = Path(infer_bin)
        if not self._infer_bin.exists():
            raise FileNotFoundError(f"Missing release binary: {self._infer_bin}")
        self._stake = int(stake)
        self._seed_prefix = seed_prefix
        self._max_steps = int(max_steps)
        self._reward_mode = reward_mode
        self._reward_config = dict(DEFAULT_REWARD_CONFIG)
        if reward_config:
            for k, v in reward_config.items():
                self._reward_config[k] = float(v)
        self._hard_seeds = [s.strip() for s in (hard_seeds or []) if s.strip()]
        self._num_macro_actions = int(num_macro_actions)

        self.observation_space = spaces.Box(
            low=-10.0,
            high=float(max(10, NUM_JOKER_IDS)),
            shape=(HYBRID_OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self._num_macro_actions)

        self._proc = subprocess.Popen(
            [str(self._infer_bin), "--env-stdio"],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._episode_counter = 0
        self._steps = 0
        self._state: dict[str, Any] = {}
        self._action_mask = np.zeros((self._num_macro_actions,), dtype=bool)
        self._prev_blinds = 0
        self._prev_ante = 1
        self._prev_planet_levels = 0
        self._prev_chip_ratio = 0.0
        self._sells_this_shop = 0
        self._last_sold_joker_score: float | None = None
        self._last_phase: str | None = None

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("HybridEnv subprocess pipes are closed")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            err_tail = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"balatro-infer --env-stdio exited unexpectedly: {err_tail}")
        return json.loads(raw)

    def _build_obs_and_mask(self, state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        snap = state["snapshot"]
        mask = state["mask"]
        combat = state.get("combat")
        obs_vec, amask = encode_hybrid_obs_and_mask(
            snap, mask, combat, num_macro_actions=self._num_macro_actions
        )
        obs = np.asarray(obs_vec, dtype=np.float32)
        mask_arr = np.asarray(amask, dtype=bool)
        return obs, mask_arr

    def action_masks(self) -> np.ndarray:
        return self._action_mask.copy()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            run_seed = f"{self._seed_prefix}{seed}"
        elif self._hard_seeds and (self._episode_counter % 4 == 0):
            run_seed = self._hard_seeds[(self._episode_counter // 4) % len(self._hard_seeds)]
        else:
            run_seed = f"{self._seed_prefix}{self._episode_counter}"
        self._episode_counter += 1
        self._steps = 0
        self._sells_this_shop = 0
        self._last_sold_joker_score = None

        self._state = self._rpc({"cmd": "reset", "seed": run_seed, "stake": self._stake})
        self._prev_blinds = int(self._state.get("blinds_beaten", 0))
        self._prev_ante = int(self._state.get("ante", 1))
        self._prev_planet_levels = _total_planet_levels(self._state.get("snapshot"))
        blind_chips = max(1.0, float(self._state.get("blind_chips", 0.0)))
        self._prev_chip_ratio = min(1.0, float(self._state.get("chips", 0.0)) / blind_chips)
        self._last_phase = self._state.get("snapshot", {}).get("phase")

        obs, self._action_mask = self._build_obs_and_mask(self._state)
        return obs, {
            "seed": run_seed,
            "ante": self._prev_ante,
            "blinds_beaten": self._prev_blinds,
            "won": bool(self._state.get("won")),
            "refused": False,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        macro_id = int(action)
        snap = self._state["snapshot"]
        mask = self._state["mask"]
        prev_phase = snap.get("phase")
        if prev_phase != self._last_phase:
            if prev_phase != "shop":
                self._sells_this_shop = 0
                self._last_sold_joker_score = None
            self._last_phase = prev_phase
        canonical_act, _ = macro_id_to_action(macro_id, snap, mask)
        prev_combat_score = float((self._state.get("combat") or {}).get("expected_score", 0.0))

        next_state = self._rpc({"cmd": "step", "action": canonical_act})
        self._steps += 1
        refused = bool(next_state.get("refused", False))

        new_blinds = int(next_state.get("blinds_beaten", self._prev_blinds))
        new_ante = int(next_state.get("ante", self._prev_ante))
        new_planet_levels = _total_planet_levels(next_state.get("snapshot"))
        won = bool(next_state.get("won", False))
        done = bool(next_state.get("done", False))
        truncated = (not done) and (self._steps >= self._max_steps)

        blind_chips = max(1.0, float(next_state.get("blind_chips", 0.0)))
        chip_ratio = (
            min(1.0, float(next_state.get("chips", 0.0)) / blind_chips)
            if blind_chips > 1.0
            else 0.0
        )

        reward = 0.0
        cfg = self._reward_config
        if refused:
            reward -= 1.0
        else:
            if new_blinds > self._prev_blinds:
                reward += 1.5 * float(new_blinds - self._prev_blinds)
                if self._reward_mode == "v2" and (snap.get("blind") or {}).get("is_boss"):
                    reward += cfg["boss_clear_bonus"]
            if new_ante > self._prev_ante:
                ante_mult = 2.5 * float(new_ante) if self._reward_mode == "v2" else 3.0
                reward += ante_mult * float(new_ante - self._prev_ante)
            if won and not bool(self._state.get("won", False)):
                reward += cfg.get("win_bonus", 100.0)
            if chip_ratio > self._prev_chip_ratio:
                reward += 0.25 * (chip_ratio - self._prev_chip_ratio)
            if prev_phase == "shop" and canonical_act[0] == "NextRound":
                if self._reward_mode == "v2":
                    cap = max(25, int(snap.get("interest_cap", 25)))
                    brackets = max(0, min(int(snap.get("dollars", 0)), cap)) // 5
                    if brackets > 0:
                        reward += min(1.5, brackets / 5.0) * cfg["interest_cap_bonus"]
                elif int(snap.get("dollars", 0)) >= 25:
                    reward += 0.10

            if self._reward_mode == "v2":
                op = canonical_act[0]
                if op == "UseConsumable":
                    reward += cfg["consumable_use_bonus"]
                elif op == "BuyAndUse":
                    reward += 0.10
                elif op == "PickPackCard":
                    reward += 0.08
                elif prev_phase == "shop" and op == "RedeemVoucher":
                    v_idx = int(canonical_act[1]) if len(canonical_act) >= 2 else -1
                    vouchers = snap.get("shop_vouchers") or []
                    v_cost = (
                        int(vouchers[v_idx].get("cost", 10)) if 0 <= v_idx < len(vouchers) else 10
                    )
                    if int(snap.get("dollars", 0)) - v_cost >= 15:
                        reward += cfg.get("voucher_buy_bonus", 0.15)
                elif op == "SkipBlind":
                    slot_name = str((snap.get("blind") or {}).get("slot") or "")
                    blind_tags = snap.get("blind_tags") or []
                    tag_idx = 0 if slot_name == "Small" else (1 if slot_name == "Big" else -1)
                    if 0 <= tag_idx < len(blind_tags) and blind_tags[tag_idx] in _HIGH_VALUE_TAGS:
                        reward += cfg.get("skip_good_tag_bonus", 0.50)
                elif op == "SellCard":
                    is_joker_sell = len(canonical_act) >= 2 and str(canonical_act[1]) == "jokers"
                    if is_joker_sell:
                        self._sells_this_shop += 1
                        blind = snap.get("blind") or {}
                        verdant_active = (
                            prev_phase == "selecting_hand"
                            and blind.get("name") == "Verdant Leaf"
                            and not bool(blind.get("disabled"))
                        )
                        joker_idx = int(canonical_act[2]) if len(canonical_act) >= 3 else -1
                        held_jokers = snap.get("jokers") or []
                        if 0 <= joker_idx < len(held_jokers):
                            self._last_sold_joker_score = _joker_power_score(held_jokers[joker_idx])
                        if verdant_active:
                            reward += cfg["sell_upgrade_bonus"]
                        elif prev_phase == "shop":
                            if self._sells_this_shop == 1 and len(held_jokers) >= int(
                                snap.get("joker_limit", 5)
                            ):
                                reward += cfg["sell_upgrade_bonus"]
                            elif self._sells_this_shop > 2:
                                reward -= 0.10
                elif prev_phase == "shop" and op == "BuyCard":
                    item_idx = int(canonical_act[1]) if len(canonical_act) >= 2 else -1
                    shop_items = snap.get("shop_items") or []
                    bought_item = shop_items[item_idx] if 0 <= item_idx < len(shop_items) else None
                    if bought_item is not None and bought_item.get("set") == "Joker":
                        if self._last_sold_joker_score is not None:
                            if _joker_power_score(bought_item) > self._last_sold_joker_score + 10.0:
                                reward += cfg.get("joker_upgrade_bonus", 0.35)
                            self._last_sold_joker_score = None
                        if int(snap.get("ante", 1)) <= 3 and len(snap.get("jokers", [])) < int(
                            snap.get("joker_limit", 5)
                        ):
                            reward += cfg["early_joker_bonus"]
                elif (
                    prev_phase == "shop"
                    and op == "Reroll"
                    and (int(snap.get("dollars", 0)) - int(snap.get("reroll_cost", 5))) >= 20
                ):
                    reward += cfg["reroll_rich_bonus"]
                elif (
                    prev_phase == "selecting_hand"
                    and op == "Discard"
                    and bool((self._state.get("combat") or {}).get("clears_blind"))
                ):
                    reward -= 0.10
                if (
                    prev_phase == "selecting_hand"
                    and op == "Discard"
                    and next_state.get("snapshot", {}).get("phase") == "selecting_hand"
                ):
                    post_score = float((next_state.get("combat") or {}).get("expected_score", 0.0))
                    if post_score <= prev_combat_score:
                        reward -= cfg.get("zero_discard_penalty", 0.0)
                if new_planet_levels > self._prev_planet_levels:
                    reward += cfg.get("planet_levelup_bonus", 0.15) * float(
                        new_planet_levels - self._prev_planet_levels
                    )
                if done and not won:
                    reward -= cfg["unused_consumable_penalty"] * float(
                        len(next_state["snapshot"].get("consumables", []))
                    )

        self._prev_blinds = new_blinds
        self._prev_ante = new_ante
        self._prev_planet_levels = new_planet_levels
        self._prev_chip_ratio = (
            chip_ratio if new_blinds == int(self._state.get("blinds_beaten", 0)) else 0.0
        )
        self._state = next_state
        next_phase = next_state.get("snapshot", {}).get("phase")
        if next_phase != "shop":
            self._sells_this_shop = 0
            self._last_sold_joker_score = None
        self._last_phase = next_phase

        obs, self._action_mask = self._build_obs_and_mask(self._state)
        info = {
            "ante": new_ante,
            "blinds_beaten": new_blinds,
            "won": won,
            "refused": refused,
            "refused_error": next_state.get("refused_error"),
            "steps": self._steps,
        }
        return obs, float(reward), done, truncated, info

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                    proc.stdin.flush()
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L367: %s", _exc)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception as _exc:
                        _LOG.debug("suppressed non-fatal error at L378: %s", _exc)
        super().close()
