# Phase 4 — Lua Companion Exporter, NDJSON Stream, and Sim2Sim Diff

This document covers the lightweight public-state data path added for Phase 4:

- **Lua companion exporter**: `mods/BalatroFSD_Exporter/`
  (`BalatroFSD_Exporter.json`, `BalatroFSD_Exporter.lua`)
- **Python receiver/client + atomic fallback reader**:
  `src/balatro_fsd/bridge/companion_stream.py`
- **PlayerView adapter**:
  `src/balatro_fsd/bridge/player_view_adapter.py` and
  `src/balatro_fsd/bridge/player_view_centers.py` (public vanilla center
  display-name/set table generated from the pinned vendored jackdaw data)
- **Receiver CLI**: `scripts/run_companion_receiver.py`
- **Live agent state-source integration**:
  `src/balatro_fsd/bridge/live_state_source.py`,
  `scripts/run_balatrobot_agent.py --state-source exporter|balatrobot`
- **Windows 11 preflight**: `scripts/win11/preflight_win11.py`
- **Sim2Sim/Real diff**: `scripts/verify_sim2sim_diff.py`
- **Fixtures/tests**: `tests/fixtures/player_view/player_view_shop.json`,
  `tests/fixtures/player_view/sim_state_shop.json`,
  `tests/unit/test_lua_companion_exporter.py`,
  `tests/unit/test_sim2sim_diff.py`,
  `tests/unit/test_live_state_source.py`,
  `tests/unit/test_win11_preflight.py`

`coder/balatrobot` v1.5.2 is kept pinned and unmodified: it remains the RPC/UI
control path. The companion exporter only reads the public `G` table and pushes
data; it never controls the game or touches BalatroBot.

## Public-State-Only Contract

The exporter builds the same public document as jackdaw's
`vendor/jackdaw-balatro/crates/jackdaw-core/src/player_view.rs`
(`format: "jackdaw.player_view/1"`) from the live Lua `G` table:

- no seed, `G.GAME.pseudorandom` / RNG state, draw-pile order, or `sort_id`
  values are read or emitted;
- card `id` values are opaque per-session integers below `2^53` derived from
  Lua object identity (never `card.sort_id`);
- face-down cards (boss-dealt hand cards, Amber Acorn jokers) emit all identity
  fields (`key`, `front`, `suit`, `rank`, `edition`, `seal`, `debuff`, `cost`,
  `sell_cost`, `stickers`, `ability`) as `null`; only public back-of-card
  fields (`id`, `face_down`, `shape`, `sellable`, `shaking`, `forced`) remain;
- a face-down hand card the player has seen (`ability.wheel_flipped` false)
  shows its face while keeping `face_down: true`, matching PlayerView;
- The Idol / Mail-In Rebate / Ancient Joker / Castle round-card values are only
  emitted while the matching joker card is face-up in jokers, shop jokers, or
  pack cards; otherwise the key is omitted (mirrors F1 sealing);
- shop/pack sections only expose currently visible areas; unrevealed future
  shop/pack contents are never read;
- `boss_rerolled` and sorted redeemed `vouchers` are exported; the Python adapter
  derives canonical `ActionMask.can_reroll_boss` from public fields only.

Exported sections cover all phases (`blind_select`, `selecting_hand`,
`round_eval`, `shop`, `pack_opening`, `game_over`): `run`, `game`,
`current_round` (including `cash_out`), `blind` (`eye_hands`, `mouth_hand`,
counters), `blinds` (keys, states, chips, skip tags, `orbital_hand`), `hands`
(all 12 with level/chips/mult/played/played_this_round/visible), `vouchers`,
`tags`, `consumable_usage`, card areas, shop/pack, sorted deck view,
`deck_size`/`discard_size`, `last_score`/`last_play`, and the filtered
`ability`/`stickers` payload (joker internal counters such as `mult`, `t_chips`,
`x_mult`, `extra`, `caino_xmult`, `to_do_poker_hand`, etc.).

## Lua Exporter API & Transport

Global `BalatroFSD_Exporter` (also returned by the module):

```lua
E = BalatroFSD_Exporter
E.configure({ host = "127.0.0.1", port = 47830, fallback_path = "...",
              min_push_interval_s = 0.25, tcp_timeout_s = 0.0,
              reconnect_backoff_s = 1.0, enabled = true,
              fallback_write_interval_s = 0.5,
              fallback_retry_backoff_s = 0.25,
              connect_timeout_s = 2.0,
              always_write_file = false })
E.serialize_player_view(g)  -- PlayerView Lua table (g defaults to global G;
                            -- includes top-level round_eval_ready/win_verified side-channels)
E.export_json(g)            -- compact JSON string
E.push_once(g, now)         -- build + encode + push or atomic file fallback
E.tick(g, now)              -- event-driven change detector (throttled)
E.install_hooks()           -- chains love.update safely (called at load)
E.encode_json(value)        -- deterministic encoder with explicit JSON null
```

- **Primary transport**: persistent loopback TCP (`127.0.0.1:47830` by default).
  Each public-state change sends one compact JSON line terminated by `\n`
  (NDJSON). Identical consecutive payloads are suppressed; `min_push_interval_s`
  (default 0.25s) throttles polling of `G`, and a cheap dirty fingerprint skips
  the full serialize/JSON encode when public state is unchanged. Phase/state
  transitions bypass the regular throttle but still honor a >=0.1s urgent-cap.
  Socket connect/send calls are non-blocking (`settimeout(0)`), pending connects
  have a wall-clock timeout (`connect_timeout_s`, default 2.0s), and the send
  queue keeps only the latest complete NDJSON line with a 256KB hard byte cap.
- **Loopback-only host policy**: `E.configure({host=...})` accepts only
  `127.0.0.1` and `localhost` (case-insensitive). Any other host (for example
  `0.0.0.0`, LAN IPs, hostnames, or `::1`) is rejected with `E.last_error` and
  leaves the previous loopback host unchanged; the socket layer also blocks
  connecting to a non-loopback `E.config.host` if mutated directly.
- **Round-eval / true-win probes**: top-level `round_eval_ready` is a read-only
  `pcall` probe (phase `round_eval`, `G.round_eval ~= nil`, event base queue
  settled, `cash_out_button` present; never mutates `G`). `run.won` and
  top-level `win_verified` are normalized: raw `G.GAME.won=true` on an Ante-8
  boss loss becomes `false`/`false`, while a genuine win observed before
  `game_over` or Endless `ante >= win_ante + 1` is latched as `true`.
- **Public readiness side-channel (`fsd_meta`)**: top-level `fsd_meta` carries
  `phase_ready`, `anim_idle`, `state_fingerprint`, `pacing_mode_override`
  (from throttled `fsd_hud_control.json` `pacing`, null/omitted when absent or
  malformed), `state_complete`, `controller_locked`, queue/card counts, and
  `round_eval_ready`. `state_fingerprint` hashes public state only (face-down
  cards contribute only a public back marker). Legacy `round_eval_ready` and
  `win_verified` remain top-level, and `fsd_meta` is never required by older
  consumers. Readiness false->true edges (`phase_ready`/`anim_idle`) trigger a
  bounded 0.1s urgent push.
- **Diagnostic log**: `fsd_exporter_diag.log` (same mod dir / fallback dir) is
  appended only on phase transitions or a 10s heartbeat (never per frame), with
  `timestamp`, `phase`, `ante`, `round`, `fps`, `lua_kb`, and
  `round_eval_ready`. It caps at 512KB with Windows-safe `.1` rotation (max 2
  files), all `pcall`-protected and warning-only; a separate `pcall` tick in
  `love.update` runs even if the main exporter tick errors.
- **Delivery retry**: `_last_payload` is recorded only after delivery succeeds.
  If both TCP and the atomic JSON fallback fail, the unchanged payload is
  retried on the next `tick()` once the throttle interval allows.
- **Fallback transport**: when LuaSocket is unavailable, connect fails, or send
  fails, the exporter writes `fsd_player_view.json` (or configured
  `fallback_path`) via a temp file `<path>.tmp` and a Windows-safe atomic
  replace that never unlinks the destination first: try direct `os.rename`;
  on non-overwriting/Windows failure swap via `destination -> <path>.bak`,
  `temp -> destination`, then remove `<path>.bak` best-effort; if install fails
  restore `<path>.bak -> destination` and keep destination/temp safe for retry.
  Failed writes/renames use exponential backoff; writes are throttled to
  >=0.5s and only occur when the state-key/payload changes. The JSON file
  contains the same PlayerView object with no trailing newline. Once the
  fallback file exists it is also refreshed on subsequent changed state even
  while TCP is healthy, so it cannot remain stuck on an older phase such as
  `blind_select`.
- **Reconnect/backoff**: after a failed connect/send the socket is closed and
  reconnect is suppressed for `reconnect_backoff_s` (default 1.0s); state
  changes during the backoff still use the atomic file fallback.
- **Config file location**: `SMODS.current_mod.path` when available; otherwise
  `%APPDATA%\Balatro\Mods\BalatroFSD_Exporter\` on Windows. On non-Windows test
  environments configure `fallback_path` explicitly.

## Python Stream Receiver / Client

`src/balatro_fsd/bridge/companion_stream.py` provides stdlib-only APIs:

- `CompanionStreamConfig`: loopback-only by default (`host` must be
  `127.0.0.1`/`localhost`/`::1` unless `allow_non_loopback=True`), `port=0`
  selects an ephemeral port, `fallback_path`, poll/backoff/line-size limits.
- `PlayerViewStreamReceiver`: binds loopback TCP, accepts multiple/reconnecting
  clients, frames newline-delimited JSON across arbitrary TCP chunk splits
  (rejects invalid/oversized/non-PlayerView lines), tracks `latest()`,
  `last_source` (`"tcp"`/`"file"`), `stats`, and provides
  `receive(timeout)`/`iter_views(...)`. Pending frames coalesce to the latest
  view (`deque(maxlen=1)`) so a slow consumer cannot build an unbounded backlog.
  When no TCP client is connected it polls the atomic JSON fallback file
  (`fallback_poll_interval_s`, default 0.25s); a fallback file older than the
  last TCP snapshot is ignored so stale fallback data cannot resurrect.
- `AtomicJsonFallbackReader`: validates complete UTF-8 JSON, byte limits, and
  `jackdaw.player_view/1` format; returns `None` on missing/partial/invalid
  files; skips file reads/parsing when `(mtime_ns, size)` is unchanged;
  `read_with_retry(timeout_s, poll_interval_s)` performs bounded polling.
- `write_atomic_json(path, payload)`: temp file in same directory + `fsync` +
  `os.replace`; used by tests/CLI.
- `PlayerViewTcpClient`: consuming client for a TCP NDJSON stream with
  exponential reconnect/backoff, line framing, and optional fallback file.
- `decode_player_view_line(...)`: strict single-line decoder (rejects NaN/Inf
  JSON constants and non-PlayerView payloads).

CLI receiver:

```bash
PYTHONPATH=src python scripts/run_companion_receiver.py \
  --host 127.0.0.1 --port 47830 \
  --fallback artifacts/fsd_player_view.json \
  --once --timeout-s 5 --save-latest artifacts/latest_player_view.json
```

Options also include `--print-json`, `--print-snapshot` (adapter-converted
canonical `{snapshot, mask}`), `--max-views`, `--poll-timeout-s`.
Exit codes: `0` clean stop, `1` runtime error, `2` invalid CLI.

## Live Agent Integration & Safe Fallback

`scripts/run_balatrobot_agent.py` accepts `--state-source exporter|balatrobot`
(default `balatrobot`). BalatroBot v1.5.2 remains the only action/control RPC
layer in both modes.

```powershell
# Primary public-state path: listen for the Lua exporter on loopback TCP
# 127.0.0.1:47830 (and read the atomic JSON fallback if TCP is unavailable).
python scripts\run_balatrobot_agent.py `
  --checkpoint artifacts\entity_token_v36a_seg6.pt `
  --state-source exporter --exporter-port 47830 `
  --exporter-fallback-balatrobot
```

- The agent binds the loopback receiver itself and translates each
  `jackdaw.player_view/1` document through `PlayerViewAdapter` before policy
  inference; the translated snapshot/mask follows the same canonical schema as
  the BalatroBot gamestate path.
- If the exporter is missing, cannot bind/receive, sends invalid frames, or
  fails translation, the default `--exporter-fallback-balatrobot` path logs a
  warning once and safely reads `gamestate` from BalatroBot RPC instead. When
  exporter frames resume, the agent returns to the exporter source.
- Atomic JSON fallback samples are freshness-validated against the latest
  BalatroBot `gamestate` (phase/ante/round); a stale global fallback file can
  never overwrite a newer BalatroBot phase (for example `SELECTING_HAND`). On
  mismatch/stale the agent logs a diagnostic and safely uses BalatroBot state
  (or exits with `state source unavailable` when fallback is disabled). Live
  TCP frames are not rejected by an older cached RPC reference.
- When `--state-source exporter --live-pimc` are both enabled without an
  explicit `--live-pimc-player-view-path`, the latest `PlayerView` received by
  the exporter state source is passed directly to `LivePimcController` without
  a duplicate file/network read. An explicit `--live-pimc-player-view-path`
  keeps precedence, and `--live-pimc` remains default OFF.
- On Windows, omitting `--exporter-fallback-path` auto-resolves to
  `%APPDATA%\Balatro\Mods\BalatroFSD_Exporter\fsd_player_view.json`; an
  explicit value overrides it.
- `--no-exporter-fallback-balatrobot` disables that safety net and exits with
  code 1 (`state source unavailable`) instead of silently switching sources.
- Other options: `--exporter-host` (loopback only), `--exporter-port`,
  `--exporter-fallback-path`, `--exporter-receive-timeout-s`.
- Windows wrappers expose `-StateSource exporter` (`start_balatrobot_agent.ps1`)
  and `-StateSource` (`sync_and_launch_live.ps1`); default remains
  `balatrobot` for HUD auto-launch compatibility.
- Before live launch, run `scripts/win11/preflight_win11.py --json-out
  artifacts/preflight.json` to verify the exporter mod manifest/version,
  native/checkpoint SHA-256, checkpoint `obs_version`, torch/numpy/CUDA
  versions, BalatroBot/Steamodded/Lovely pins, and loopback ports
  (`tcp_balatrobot_port` listening, `tcp_exporter_port` available/in-use).
  Blocking failures exit 1 (or 0 only with documented
  `--allow-blocking-failures` diagnostic flag); JSON and table summaries are
  both produced without secrets.

## PlayerView Adapter

`src/balatro_fsd/bridge/player_view_adapter.py`:

- `validate_player_view(view) -> issues[]` and `PlayerViewTranslationError`
  (`issues` / `missing_fields`) strictly validate the public
  `jackdaw.player_view/1` contract.
- `PlayerViewAdapter.translate(view) -> (StateSnapshot, ActionMask)` mirrors
  `crates/balatro-core/src/extract.rs` + `schema.rs` (`SCHEMA_VERSION 1.0.0`):
  - card/enhancement/stone/hidden/face-down masking, `base_chips`, joker
    functional stats (`chips_val`, `mult_val`, `x_mult_val`, `is_scaling`,
    `scaling_counter` from `ability` + edition bonuses), deck summary counts,
    poker hands, blind/tag/voucher/round-card fields;
  - mask fields match canonical legal-action semantics: `can_reroll_boss`
    derived from `blind_select` + spendable $10 + `v_directors_cut` (once per
    ante via `boss_rerolled`) / `v_retcon`; free rerolls, Negative joker slot
    fit, consumable usability, forced hand indices, pack pick/skip rules, and
    `legal_action_count`;
  - `PlayerView` has no display names/sort ids: display names come from the
    public vanilla center metadata table, and synthetic `sort_id` values are
    folded opaque card ids (`0` for hidden cards). Hidden identity `sort_id`
    values are ignored by the Sim2Sim diff by default.
- `normalize_snapshot_dict`/`normalize_mask_dict` fill serde-default fields so
  older canonical fixtures (e.g. `tests/fixtures/shop.json`) can be compared
  through the same schema path.

## Sim2Sim/Real Diff Script

```bash
PYTHONPATH=src python scripts/verify_sim2sim_diff.py \
  --player-view tests/fixtures/player_view/player_view_shop.json \
  --sim-state tests/fixtures/player_view/sim_state_shop.json
```

- `--sim-state` accepts a canonical fixture wrapper `{"snapshot","mask"}`, a
  plain `StateSnapshot` JSON, or a simulator `jackdaw.player_view/1` document
  (converted through the adapter).
- `--player-view` accepts a single JSON document or the last non-empty line of
  an NDJSON capture.
- Recursive field-by-field diff reports `MISSING` (in simulator, absent in
  captured), `EXTRA` (present in captured, absent in simulator), and `MISMATCH`
  with JSON paths (`snapshot.hand[0].rank`, `mask.buyable_shop_indices[0]`, ...).
- Options: `--json`, `--float-tol <abs>` (default `1e-6`), `--no-mask`,
  `--compare-sort-id` (opt-in to compare internal hidden card ids),
  `--save-adapted <path>`.
- Exit codes: `0` match, `1` field diff or invalid PlayerView contract,
  `2` unreadable/invalid input or CLI error.

`tests/fixtures/player_view/player_view_shop.json` is a captured-format PlayerView fixture
(current F1-gated contract with no visible round-card jokers) and
`tests/fixtures/player_view/sim_state_shop.json` is its canonical expected
`{snapshot, mask}`. Comparing the captured view against the older
`tests/fixtures/shop.json` deliberately reports the five F1 round-card fields
as mismatches because PlayerView now hides them unless a joker is visible.

## Verification

CPU-only commands (from repository root):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES="" \
  <TORCH_PY> -B -m unittest \
  tests.unit.test_lua_companion_exporter tests.unit.test_sim2sim_diff \
  tests.unit.test_live_state_source tests.unit.test_win11_preflight -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES="" \
  <TORCH_PY> -B -m unittest discover -s tests/unit -p "test_*.py" -v
CARGO_BUILD_JOBS=4 CARGO_NET_OFFLINE=true \
  <TORCH_PY> scripts/verify_luajit_oracles.py --mode fast
```

No Rust source or vendored files are modified by this data path; the Lua
exporter is tested with Lupa mock `G` tables and mock LuaSocket, while the
Python receiver/client tests bind real `127.0.0.1` ephemeral ports and use
approved OS temp directories for atomic fallback/reconnect tests.

## Residual Risks / Live Field Notes

- Live `G` field availability/names for a few presentation-adjacent values
  (pack `kind` inference, `current_round.dollars` cash-out amount,
  Eye/Mouth `triggered_hands`/`only_hand`, `last_score`/`last_play`) are
  best-effort/public-rule fallbacks; first live Windows capture should be
  saved and checked with `verify_sim2sim_diff.py`, then adjusted if the Steam
  version differs.
- Lua `os.rename` cannot atomically overwrite an existing destination on some
  Windows Lua builds; the exporter (and HUD control writer) use a bounded
  backup/swap/restore protocol (`destination -> <path>.bak`, `temp ->
  destination`, restore on failure, best-effort backup cleanup) without
  unlinking the destination first. A very brief destination-absent window can
  still exist between the two renames; the Python reader treats a
  missing/partial file as `None` and retries, and the backup is restored on
  failure so the existing destination is never lost.
- BalatroBot v1.5.2 remains the control/RPC layer; the companion exporter does
  not execute actions. Phase 4 Tier-2 live PIMC selection remains future work.
