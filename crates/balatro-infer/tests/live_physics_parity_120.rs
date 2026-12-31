//! Rust-only mirror of the Python 120-snapshot live-frame parity gate
//! (`tests/unit/test_rust_native_live_physics_parity.py::test_1_...`).
//! Verifies cached `encode_live_frame_from_player_view_json` output matches the arena's
//! token/physics_summary/pointer rows bit-for-bit across 120 captured PlayerView snapshots.

use balatro_core::pointer::NUM_POINTER_ACTION_TYPES;
use balatro_core::token_encoder::{ENTITY_SLOTS, NUM_CAT_FIELDS, TOKEN_SEQ_LEN, TokenVersion};
use balatro_infer::eval_arena::NativeEvalArenaCore;
use balatro_infer::live_frame::encode_live_frame_from_player_view_json;
use serde_json::Value;

fn parse_f32_array(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("f32 array")
        .iter()
        .map(|x| x.as_f64().expect("finite number") as f32)
        .collect()
}

fn parse_i64_array(v: &Value) -> Vec<i64> {
    v.as_array()
        .expect("i64 array")
        .iter()
        .map(|x| x.as_i64().expect("integer"))
        .collect()
}

#[test]
fn live_frame_player_view_120_snapshot_parity() {
    let obs_version = "v11_zero_drop_p2";
    let version = TokenVersion::V11ZeroDropP2;
    let g_dim = version.global_dim();
    let grp_dim = version.group_flat_dim();
    let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
    let max_slots = 32usize;
    let mut arena = NativeEvalArenaCore::new_with_order(
        64,
        0,
        "PARITY_LIVE_".to_string(),
        8,
        max_slots,
        4,
        2000,
        36,
        false,
        false,
        version,
    )
    .expect("arena init");

    let mut global_f = vec![0.0f32; max_slots * g_dim];
    let mut group_f = vec![0.0f32; max_slots * grp_dim];
    let mut cat_f = vec![0i64; max_slots * cat_stride];
    let mut pad_f = vec![0u8; max_slots * TOKEN_SEQ_LEN];
    let mut ps_f = vec![0.0f32; max_slots * 64];
    let mut at_mask_f = vec![0u32; max_slots];
    let mut ent_mask_f = vec![0u64; max_slots * NUM_POINTER_ACTION_TYPES];
    let mut card_active_f = vec![0u8; max_slots * 9];
    let mut card_min_f = vec![0u8; max_slots * 9];
    let mut card_max_f = vec![0u8; max_slots * 9];
    let mut card_allowed_f = vec![0u32; max_slots * 9];
    let mut card_forced_f = vec![0u32; max_slots * 9];

    let mut checked = 0usize;
    let mut max_global_diff = 0.0f32;
    let mut max_group_diff = 0.0f32;
    let mut max_ps_diff = 0.0f32;
    let mut max_cat_diff = 0i64;

    for _step in 0..16 {
        if arena.is_done() {
            break;
        }
        let n_active = arena.active_count();
        if n_active == 0 {
            break;
        }
        arena
            .write_token_batch_into(&mut global_f, &mut group_f, &mut cat_f, &mut pad_f)
            .expect("write tokens");
        arena
            .write_physics_summary_into(&mut ps_f)
            .expect("write physics summary");
        arena
            .write_pointer_mask_batch_into(
                &mut at_mask_f,
                &mut ent_mask_f,
                &mut card_active_f,
                &mut card_min_f,
                &mut card_max_f,
                &mut card_allowed_f,
                &mut card_forced_f,
            )
            .expect("write pointer masks");
        for row in 0..n_active {
            if checked >= 120 {
                break;
            }
            let pv_json = arena
                .capture_public_snapshot_json(row, None)
                .expect("capture view");
            let raw = encode_live_frame_from_player_view_json(&pv_json, obs_version, false, true)
                .expect("encode live frame");
            let got: Value = serde_json::from_str(&raw).expect("parse frame");

            let g_ref = &global_f[row * g_dim..(row + 1) * g_dim];
            let g_got = parse_f32_array(&got["global"]);
            assert_eq!(g_ref.len(), g_got.len());
            for (&a, &b) in g_ref.iter().zip(&g_got) {
                max_global_diff = max_global_diff.max((a - b).abs());
            }

            let grp_ref = &group_f[row * grp_dim..(row + 1) * grp_dim];
            let grp_got = parse_f32_array(&got["group_feats"]);
            assert_eq!(grp_ref.len(), grp_got.len());
            for (&a, &b) in grp_ref.iter().zip(&grp_got) {
                max_group_diff = max_group_diff.max((a - b).abs());
            }

            let ps_ref = &ps_f[row * 64..(row + 1) * 64];
            let ps_got = parse_f32_array(&got["physics_summary"]);
            assert_eq!(ps_ref.len(), ps_got.len());
            for (&a, &b) in ps_ref.iter().zip(&ps_got) {
                max_ps_diff = max_ps_diff.max((a - b).abs());
            }

            let cat_ref = &cat_f[row * cat_stride..(row + 1) * cat_stride];
            let cat_got = parse_i64_array(&got["cat_ids"]);
            assert_eq!(cat_ref.len(), cat_got.len());
            for (&a, &b) in cat_ref.iter().zip(&cat_got) {
                max_cat_diff = max_cat_diff.max((a - b).abs());
            }

            let pad_ref = &pad_f[row * TOKEN_SEQ_LEN..(row + 1) * TOKEN_SEQ_LEN];
            let pad_got: Vec<u8> = got["pad_mask"]
                .as_array()
                .expect("pad_mask")
                .iter()
                .map(|x| u8::from(x.as_bool().expect("bool")))
                .collect();
            assert_eq!(pad_ref, pad_got.as_slice());

            checked += 1;
        }
        if checked >= 120 {
            break;
        }
        let mut act_types = vec![0u8; n_active];
        let mut ent_slots = vec![0u8; n_active];
        let card_masks = vec![0u32; n_active];
        let tgt_masks = vec![0u32; n_active];
        for row in 0..n_active {
            let m = at_mask_f[row];
            let at = if m == 0 {
                0
            } else {
                (m.trailing_zeros()) as usize
            };
            act_types[row] = at as u8;
            let em = if at < NUM_POINTER_ACTION_TYPES {
                ent_mask_f[row * NUM_POINTER_ACTION_TYPES + at]
            } else {
                0
            };
            let es = if em == 0 { 0 } else { em.trailing_zeros() };
            ent_slots[row] = es as u8;
        }
        arena
            .step_batch_pointer(&act_types, &ent_slots, &card_masks, &tgt_masks, 0.0)
            .expect("step batch pointer");
    }

    println!(
        "[live_physics_parity_rust] checked={checked} max_global_diff={max_global_diff} \
         max_group_diff={max_group_diff} max_ps_diff={max_ps_diff} max_cat_diff={max_cat_diff}"
    );
    assert!(
        checked >= 100,
        "expected >=100 snapshots, checked {checked}"
    );
    assert_eq!(max_global_diff, 0.0);
    assert_eq!(max_group_diff, 0.0);
    assert_eq!(max_ps_diff, 0.0);
    assert_eq!(max_cat_diff, 0);
}
