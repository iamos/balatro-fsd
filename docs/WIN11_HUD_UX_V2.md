# Win11 HUD UX v2 (`mods/BalatroFSD_HUD/`)

In-game HUD presentation, input, and state-cache improvements for the Steamodded
companion overlay. Launch/config forwarding logic and `fsd_hud_control.json`
contract are unchanged.

## Stale `Now:` / `Top:` clearing

`Now:` and `Top:` never display a previous turn's action/candidates when:

- `status` is `DISCONNECTED`, `PAUSED`, or `WAITING` (also `LAUNCHING...`,
  `AUTO:OFF`, and `IDLE` without an active Auto:ON run).
- The live Balatro game state (`G`) mismatches the last action target snapshot
  (`ante`, `round`, `phase`, `hands_left`, `discards_left`, or hand card
  composition; optional `action_state_key`/`state_key`).
- No fresh state/action has been received for `HUD.ACTION_STALE_S = 2.5s`
  (low-level `updated_at` heartbeat timeout remains 10s for `DISCONNECTED`).

On `DISCONNECTED`, prior-run values (`W/L`, `Ante/Round`, `Win%`, inference ms)
are reset to `--`/`W--/L--`/`A-- R--` instead of showing stale numbers.
`PAUSED`/`WAITING` clear `Now:`/`Top:` with concise guidance while preserving
the last run summary. No historical action log/ghost feed is rendered.

### Optional nil-safe state fields

`fsd_hud_state.json` may add any of the following; missing fields fall back
cleanly to wall-clock/heartbeat staleness and `phase`/`ante`/`round` mismatch:

- `hands_left`, `discards_left`
- `hand_cards` (array) / `hand_signature` (string or array)
- `action_state_key` / `state_key`
- `action_updated_at` / `received_at`
- `busy` / `thinking`
- `pacing_mode`, `overlap_pimc_active`, `dwell_active`/`phase_dwell`/`dwell`, `dwell_pad_ms`
- `state_source`

## Status badge

Distinct labels and colors are resolved by `HUD._resolve_status_badge(...)`:

| Badge | Meaning | RGB |
| --- | --- | --- |
| `PLAYING` | Active run, Turbo pacing / not dwelling | `(0.24, 0.84, 0.48)` |
| `THINKING` | `busy`/`thinking` or inference/action executing | `(0.34, 0.74, 0.98)` |
| `DWELL` | Explicit dwell-wait state (`dwell_active`/`dwell_pad_ms`/raw `DWELL`) | `(0.72, 0.55, 0.98)` |
| `PAUSED` | Paused via control/state/status | `(0.96, 0.76, 0.22)` |
| `WAITING` | Menu / waiting for run / auto-off / launch | `(0.62, 0.72, 0.84)` |
| `DISCONNECTED` | Agent not connected / stale heartbeat | `(0.92, 0.32, 0.32)` |

When `Auto:ON` and a run is active, legacy `IDLE` is mapped to the active
`PLAYING`/`THINKING`/`DWELL` badge instead of showing `IDLE`.

## Controls and click-through blocking

- Keys `F6` pacing Normal/Turbo, `F7` Full/Mini, `F8` Pause/Resume,
  `F9` Auto:ON/OFF, `F10` manual agent launch.
- Every `[F6]`..`[F10]` button is clickable with the left mouse button and
  highlights its current mode/ON-OFF state (`[F6] Pace:Normal|Turbo`,
  `[F8] Pause|Resume`, `[F9] Auto:ON|OFF`).
- Full-mode footer contains `[F6] Pace` plus `[F7] Mini`,
  `[F8] Pause|Resume`, `[F9] Auto:ON|OFF`, `[F10] Run`.
- Mini mode is a 2-line compact panel: status badge + Win% + pacing
  (+ review_status) on line 1, clickable `[F6]`, `[F7] Full`, `[F8]`, `[F9]`,
  `[F10]` buttons on line 2. Hitboxes match rendered button rects.
- Left click inside HUD bounds is consumed (never falls through to Balatro
  cards/UI); header drag-to-reposition persists `hud_x`/`hud_y` in
  `fsd_hud_control.json`.
- `review_status` labels remain `검토 중` (reviewing) / `확정` (confirmed).

## Validation

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  "$TORCH_PY" -m unittest tests.unit.test_win11_hud_ux_v2 -v
```

Test coverage: `tests/unit/test_win11_hud_ux_v2.py`.
