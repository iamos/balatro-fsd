//! Frozen LuaJIT oracle verification (offline, CPU-only).
//!
//! `scripts/verify_luajit_oracles.py --mode fast|full` runs `frozen_luajit_oracle_gate` with
//! `LUAIJIT_ORACLE_MODE` set. The gate reads the vendored frozen fixtures directly and uses
//! the real jackdaw engine:
//! - fast: all `hand_eval_luajit.json` cases + all core `rng_luajit.json` cases + a parity tape
//!   sample from `parity_specs.json`/`golden_v2.json` + an `rng_luajit_bulk.json` run sample;
//! - full: same plus every `golden_v2` parity spec and every `rng_luajit_bulk.json` run.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use jackdaw_core::action::Action;
use jackdaw_core::canon;
use jackdaw_core::card::{Base, Rank, Suit, nominal};
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::{EvalCard, EvalFlags, FLUSH_SUITS, HandType, get_poker_hand_info};
use jackdaw_core::lua;
use jackdaw_core::rng::{self, Rng, Tw223};
use jackdaw_core::run::RunSpec;
use jackdaw_data::{CenterSet, center_by_key};
use serde_json::{Value, json};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/jackdaw-balatro/tests/fixtures")
        .join(name)
}

fn load_fixture(name: &str) -> Value {
    let path = fixture_path(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: invalid JSON: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// hand_eval_luajit.json
// ---------------------------------------------------------------------------

fn suit_bit(suit: &str) -> u8 {
    1 << FLUSH_SUITS
        .iter()
        .position(|s| *s == suit)
        .expect("valid suit in hand_eval_luajit.json")
}

fn is_red(suit: &str) -> bool {
    suit == "Hearts" || suit == "Diamonds"
}

fn flush_suits(card: &Value, smeared: bool) -> u8 {
    let suit = card["suit"].as_str().expect("card suit");
    match card["enh"].as_str().expect("card enhancement") {
        "stone" => 0,
        "wild" if !card["debuff"].as_bool().expect("card debuff") => 0b1111,
        _ if smeared => FLUSH_SUITS
            .iter()
            .filter(|s| is_red(s) == is_red(suit))
            .fold(0, |acc, s| acc | suit_bit(s)),
        _ => suit_bit(suit),
    }
}

fn groups_1based(groups: &[jackdaw_core::hand_eval::Group]) -> Vec<Vec<u64>> {
    groups
        .iter()
        .map(|group| group.as_slice().iter().map(|&i| u64::from(i) + 1).collect())
        .collect()
}

fn verify_hand_eval(data: &Value) -> Result<usize, String> {
    let order: Vec<&str> = data["hand_order"]
        .as_array()
        .ok_or("hand_order missing")?
        .iter()
        .map(|v| v.as_str().unwrap_or_default())
        .collect();
    let names: Vec<&str> = HandType::ALL.iter().map(|h| h.name()).collect();
    if order != names {
        return Err(format!(
            "hand_order differs: expected {names:?}, got {order:?}"
        ));
    }
    let cases = data["cases"].as_array().ok_or("cases missing")?;
    for (n, case) in cases.iter().enumerate() {
        let flags: Vec<&str> = case["flags"]
            .as_array()
            .ok_or_else(|| format!("case {n}: flags missing"))?
            .iter()
            .map(|v| v.as_str().unwrap_or_default())
            .collect();
        let smeared = flags.contains(&"Smeared Joker");
        let eval_flags = EvalFlags {
            four_fingers: flags.contains(&"Four Fingers"),
            shortcut: flags.contains(&"Shortcut"),
        };
        let cards = case["cards"]
            .as_array()
            .ok_or_else(|| format!("case {n}: cards missing"))?;
        let hand: Vec<EvalCard> = cards
            .iter()
            .map(|card| EvalCard {
                id: (card["enh"] != "stone").then(|| card["rank"].as_u64().expect("rank") as u8),
                flush_suits: flush_suits(card, smeared),
                nominal: card["nominal"].as_f64().expect("nominal"),
            })
            .collect();
        let info = get_poker_hand_info(&hand, eval_flags);
        let text = info.hand.map_or("NULL", HandType::name);
        let want_text = case["text"].as_str().unwrap_or("<missing>");
        if text != want_text {
            return Err(format!(
                "case {n}: text expected {want_text:?}, got {text:?}; case={case}"
            ));
        }
        let scoring: Vec<u64> = info
            .scoring
            .as_slice()
            .iter()
            .map(|&i| u64::from(i) + 1)
            .collect();
        let want_scoring: Vec<u64> = case["scoring"]
            .as_array()
            .ok_or_else(|| format!("case {n}: scoring missing"))?
            .iter()
            .map(|v| v.as_u64().expect("scoring index"))
            .collect();
        if scoring != want_scoring {
            return Err(format!(
                "case {n}: scoring expected {want_scoring:?}, got {scoring:?}; case={case}"
            ));
        }
        for (t, hand_type) in HandType::ALL.iter().enumerate() {
            let want: Vec<Vec<u64>> = case["hands"][t]
                .as_array()
                .ok_or_else(|| format!("case {n}: hands[{t}] missing"))?
                .iter()
                .map(|group| {
                    group
                        .as_array()
                        .expect("group array")
                        .iter()
                        .map(|v| v.as_u64().expect("group index"))
                        .collect()
                })
                .collect();
            let got = groups_1based(info.poker_hands.get(*hand_type).as_slice());
            if got != want {
                return Err(format!(
                    "case {n} {}: groups expected {want:?}, got {got:?}; case={case}",
                    hand_type.name()
                ));
            }
        }
    }
    // `get_nominal` across every card in every case.
    for (n, case) in cases.iter().enumerate() {
        for (c_idx, card) in case["cards"]
            .as_array()
            .ok_or_else(|| format!("case {n}: cards missing"))?
            .iter()
            .enumerate()
        {
            let suit = Suit::from_name(card["suit"].as_str().expect("suit"))
                .ok_or_else(|| format!("case {n} card {c_idx}: unknown suit"))?;
            let rank = Rank::from_id(card["rank"].as_u64().expect("rank") as u8)
                .ok_or_else(|| format!("case {n} card {c_idx}: unknown rank"))?;
            let original = Suit::from_name(card["original_suit"].as_str().expect("original suit"))
                .ok_or_else(|| format!("case {n} card {c_idx}: unknown original suit"))?;
            let base = Base {
                front: Base::front_for(suit, rank),
                suit,
                value: rank,
                suit_nominal_original: original.nominal_original(),
                original_value: Some(rank),
                times_played: 0.0,
            };
            let stone = card["enh"] == "stone";
            let got = nominal(
                &base,
                stone,
                card["unique_val"].as_f64().expect("unique_val"),
                false,
            );
            let want = card["nominal"].as_f64().expect("nominal");
            if got.to_bits() != want.to_bits() {
                return Err(format!(
                    "case {n} card {c_idx}: get_nominal expected {want:e} (bits {:016x}), \
                     got {got:e} (bits {:016x}); card={card}",
                    want.to_bits(),
                    got.to_bits()
                ));
            }
        }
    }
    Ok(cases.len())
}

// ---------------------------------------------------------------------------
// rng_luajit.json
// ---------------------------------------------------------------------------

fn bits(v: &Value) -> u64 {
    u64::from_str_radix(v.as_str().expect("hex string"), 16).expect("hex")
}

fn num(v: &Value) -> f64 {
    f64::from_bits(bits(v))
}

fn arr(v: &Value) -> &Vec<Value> {
    v.as_array().expect("array")
}

fn verify_rng_core(data: &Value) -> Result<String, String> {
    let pseudohash = arr(&data["pseudohash"]);
    for (i, case) in pseudohash.iter().enumerate() {
        let bytes: Vec<u8> = arr(&case["bytes"])
            .iter()
            .map(|b| b.as_u64().expect("byte") as u8)
            .collect();
        let got = rng::pseudohash(&bytes);
        let want = bits(&case["hash"]);
        if got.to_bits() != want {
            return Err(format!(
                "pseudohash[{i}]: expected {want:016x}, got {:016x}, bytes={bytes:?}",
                got.to_bits()
            ));
        }
    }

    let truncate13 = arr(&data["truncate13"]);
    for (i, case) in truncate13.iter().enumerate() {
        let pair = arr(case);
        let x = num(&pair[0]);
        let got = lua::truncate13(x);
        let want = bits(&pair[1]);
        if got.to_bits() != want {
            return Err(format!(
                "truncate13[{i}]: x={x:e}, expected {want:016x}, got {:016x}",
                got.to_bits()
            ));
        }
    }

    let tostring = arr(&data["tostring"]);
    for (i, case) in tostring.iter().enumerate() {
        let pair = arr(case);
        let x = num(&pair[0]);
        let got = lua::tostring_number(x);
        let want = pair[1].as_str().expect("string");
        if got != want {
            return Err(format!(
                "tostring[{i}]: x={x:e}, expected {want:?}, got {got:?}"
            ));
        }
    }

    let seeded = arr(&data["seeded"]);
    for (i, case) in seeded.iter().enumerate() {
        let d = num(&case["d"]);
        let mut tw = Tw223::seeded(d);
        for (j, want) in arr(&case["floats"]).iter().enumerate() {
            let got = tw.random();
            let want = bits(want);
            if got.to_bits() != want {
                return Err(format!(
                    "seeded[{i}]: seed={d:e} float {j} expected {want:016x}, got {:016x}",
                    got.to_bits()
                ));
            }
        }
        let ints: Vec<i64> = arr(&case["ints"])
            .iter()
            .map(|v| v.as_i64().expect("int"))
            .collect();
        if tw.random_range(1, 52) != ints[0] {
            return Err(format!(
                "seeded[{i}]: seed={d:e} random(1, 52) expected {}",
                ints[0]
            ));
        }
        if tw.random_n(7) != ints[1] {
            return Err(format!(
                "seeded[{i}]: seed={d:e} random(7) expected {}",
                ints[1]
            ));
        }
        if tw.random_range(0, 1 << 30) != ints[2] {
            return Err(format!(
                "seeded[{i}]: seed={d:e} random(0, 2^30) expected {}",
                ints[2]
            ));
        }
    }

    let streams = arr(&data["streams"]);
    for (run_idx, run) in streams.iter().enumerate() {
        let seed = run["seed"].as_str().expect("seed");
        let mut hashed = rng::pseudohash(seed.as_bytes());
        let mut preset = HashMap::new();
        for inj in arr(&run["inject"]) {
            let pair = arr(inj);
            match pair[0].as_str().expect("inject kind") {
                "hashed_seed" => hashed = num(&pair[1]),
                stream => {
                    preset.insert(stream.to_owned(), num(&pair[1]));
                }
            }
        }
        let want_hashed = bits(&run["hashed_seed"]);
        if hashed.to_bits() != want_hashed {
            return Err(format!(
                "streams[{run_idx}] {seed:?}: hashed_seed expected {want_hashed:016x}, got {:016x}",
                hashed.to_bits()
            ));
        }
        let mut r = Rng::from_parts(seed.to_owned(), hashed, preset);
        for (op_idx, op) in arr(&run["ops"]).iter().enumerate() {
            let op = arr(op);
            let key = op[1].as_str().expect("stream key");
            match op[0].as_str().expect("op") {
                "seed" => {
                    let got = r.seed(key);
                    let want = bits(&op[2]);
                    if got.to_bits() != want {
                        return Err(format!(
                            "streams[{run_idx}] {seed:?} op {op_idx}: pseudoseed({key}) expected \
                             {want:016x}, got {:016x}",
                            got.to_bits()
                        ));
                    }
                }
                "random" => {
                    let got = r.random(key);
                    let want = bits(&op[2]);
                    if got.to_bits() != want {
                        return Err(format!(
                            "streams[{run_idx}] {seed:?} op {op_idx}: pseudorandom({key}) expected \
                             {want:016x}, got {:016x}",
                            got.to_bits()
                        ));
                    }
                }
                "range" => {
                    let (lo, hi) = (op[2].as_i64().expect("lo"), op[3].as_i64().expect("hi"));
                    let got = r.random_range(key, lo, hi);
                    let want = op[4].as_i64().expect("expected range");
                    if got != want {
                        return Err(format!(
                            "streams[{run_idx}] {seed:?} op {op_idx}: pseudorandom({key}, {lo}, \
                             {hi}) expected {want}, got {got}"
                        ));
                    }
                }
                other => {
                    return Err(format!(
                        "streams[{run_idx}] op {op_idx}: unknown op {other:?}"
                    ));
                }
            }
        }
    }

    let predict = arr(&data["predict"]);
    for (i, case) in predict.iter().enumerate() {
        let c = arr(case);
        let (key, p) = (c[0].as_str().expect("key"), c[1].as_str().expect("seed"));
        let got = rng::predict_seed(key, p);
        let want = bits(&c[2]);
        if got.to_bits() != want {
            return Err(format!(
                "predict[{i}]: pseudoseed({key}, {p}) expected {want:016x}, got {:016x}",
                got.to_bits()
            ));
        }
    }

    let element = arr(&data["element"]);
    for (i, case) in element.iter().enumerate() {
        let c = arr(case);
        let (seed, n, key) = (
            num(&c[0]),
            c[1].as_u64().expect("n") as usize,
            c[2].as_u64().expect("key") as usize,
        );
        let got = rng::element_index(n, seed) + 1;
        if got != key {
            return Err(format!(
                "element[{i}]: element over {n} with seed {seed:e} expected {key}, got {got}"
            ));
        }
    }

    let shuffle = arr(&data["shuffle"]);
    for (i, case) in shuffle.iter().enumerate() {
        let c = arr(case);
        let seed = num(&c[0]);
        let want: Vec<u64> = arr(&c[1])
            .iter()
            .map(|v| v.as_u64().expect("shuffle item"))
            .collect();
        let mut got: Vec<u64> = (1..=want.len() as u64).collect();
        rng::shuffle(&mut got, seed);
        if got != want {
            return Err(format!(
                "shuffle[{i}]: shuffle of {} with seed {seed:e} expected {want:?}, got {got:?}",
                want.len()
            ));
        }
    }

    let random_string = arr(&data["random_string"]);
    for (i, case) in random_string.iter().enumerate() {
        let c = arr(case);
        let seed = num(&c[0]);
        let got = rng::random_string(8, seed);
        let want = c[1].as_str().expect("string");
        if got != want {
            return Err(format!(
                "random_string[{i}]: random_string(8, {seed:e}) expected {want:?}, got {got:?}"
            ));
        }
    }

    Ok(format!(
        "pseudohash={} truncate13={} tostring={} seeded={} streams={} predict={} element={} \
         shuffle={} random_string={}",
        pseudohash.len(),
        truncate13.len(),
        tostring.len(),
        seeded.len(),
        streams.len(),
        predict.len(),
        element.len(),
        shuffle.len(),
        random_string.len(),
    ))
}

// ---------------------------------------------------------------------------
// rng_luajit_bulk.json
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn sort_id(i: usize) -> f64 {
    (i * 7919 % 10007) as f64
}

struct BulkSchedule {
    rounds: usize,
    ops: Vec<String>,
    keys: Vec<String>,
    ranges: Vec<(i64, i64)>,
    element_sizes: Vec<usize>,
    shuffle_sizes: Vec<usize>,
    keyed_ids: Vec<f64>,
}

impl BulkSchedule {
    fn new(fixture: &Value) -> Self {
        let mut names: Vec<(Vec<u8>, f64)> = fixture["names"]
            .as_array()
            .expect("names")
            .iter()
            .map(|s| s.as_str().expect("name").to_owned())
            .zip(1..)
            .map(|(name, id)| (name.into_bytes(), f64::from(id)))
            .collect();
        names.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            rounds: fixture["rounds"].as_u64().expect("rounds") as usize,
            ops: fixture["ops"]
                .as_array()
                .expect("ops")
                .iter()
                .map(|s| s.as_str().expect("op").to_owned())
                .collect(),
            keys: fixture["keys"]
                .as_array()
                .expect("keys")
                .iter()
                .map(|s| s.as_str().expect("key").to_owned())
                .collect(),
            ranges: fixture["ranges"]
                .as_array()
                .expect("ranges")
                .iter()
                .map(|r| (r[0].as_i64().expect("lo"), r[1].as_i64().expect("hi")))
                .collect(),
            element_sizes: fixture["element_sizes"]
                .as_array()
                .expect("element_sizes")
                .iter()
                .map(|n| n.as_u64().expect("size") as usize)
                .collect(),
            shuffle_sizes: fixture["shuffle_sizes"]
                .as_array()
                .expect("shuffle_sizes")
                .iter()
                .map(|n| n.as_u64().expect("size") as usize)
                .collect(),
            keyed_ids: names.into_iter().map(|(_, id)| id).collect(),
        }
    }
}

struct BulkDigest {
    hash: u64,
    count: u64,
}

impl BulkDigest {
    fn fold(&mut self, x: f64) {
        for byte in x.to_bits().to_le_bytes() {
            self.hash = (self.hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
        }
        self.count += 1;
    }
}

fn replay_bulk(schedule: &BulkSchedule, run: &Value) -> BulkDigest {
    let seed = run["seed"].as_str().expect("seed");
    let hashed = run
        .get("hashed_seed")
        .map_or_else(|| rng::pseudohash(seed.as_bytes()), num);
    let streams: HashMap<String, f64> = run.get("streams").map_or_else(HashMap::new, |s| {
        s.as_object()
            .expect("streams")
            .iter()
            .map(|(key, value)| (key.clone(), num(value)))
            .collect()
    });
    let mut rng = Rng::from_parts(seed.to_owned(), hashed, streams);
    let mut digest = BulkDigest {
        hash: FNV_OFFSET,
        count: 0,
    };
    digest.fold(rng.hashed_seed());
    for key in &schedule.keys {
        digest.fold(rng::pseudohash_parts(key.as_bytes(), seed.as_bytes()));
        digest.fold(rng::predict_seed(key, seed));
    }
    for round in 1..=schedule.rounds {
        for (ki, key) in (1..).zip(&schedule.keys) {
            let op = schedule.ops[(3 * round + ki) % schedule.ops.len()].as_str();
            match op {
                "random" => digest.fold(rng.random(key)),
                "seed" => digest.fold(rng.seed(key)),
                "range" => {
                    let (lo, hi) = schedule.ranges[(round + ki) % schedule.ranges.len()];
                    digest.fold(rng.random_range(key, lo, hi) as f64);
                }
                "element_array" | "element_sort_id" => {
                    let n = schedule.element_sizes[(round + 2 * ki) % schedule.element_sizes.len()];
                    if op == "element_array" {
                        let index = rng::element_index(n, rng.seed(key));
                        digest.fold((index + 1) as f64);
                    } else {
                        let mut entries: Vec<(f64, usize)> =
                            (1..=n).map(|i| (sort_id(i), i)).collect();
                        entries.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let (id, i) = entries[rng::element_index(n, rng.seed(key))];
                        digest.fold(id);
                        digest.fold(i as f64);
                    }
                }
                "element_keyed" => {
                    let ids = &schedule.keyed_ids;
                    digest.fold(ids[rng::element_index(ids.len(), rng.seed(key))]);
                }
                "shuffle_sort_id" | "shuffle_plain" => {
                    let m = schedule.shuffle_sizes[(round + 3 * ki) % schedule.shuffle_sizes.len()];
                    let mut list: Vec<f64> = if op == "shuffle_sort_id" {
                        let mut ids: Vec<f64> = (1..=m).map(sort_id).collect();
                        ids.sort_by(f64::total_cmp);
                        ids
                    } else {
                        (1..=m).map(|i| i as f64).collect()
                    };
                    rng::shuffle(&mut list, rng.seed(key));
                    for x in list {
                        digest.fold(x);
                    }
                }
                other => panic!("unknown bulk op {other}"),
            }
        }
    }
    digest
}

fn verify_rng_bulk(data: &Value, indices: &[usize]) -> Result<u64, String> {
    let schedule = BulkSchedule::new(data);
    let runs = data["runs"].as_array().ok_or("runs missing")?;
    let draws = (schedule.rounds * schedule.keys.len() * runs.len()) as u64;
    if data["total_draws"].as_u64() != Some(draws) {
        return Err(format!(
            "total_draws expected {draws}, fixture has {:?}",
            data["total_draws"]
        ));
    }
    if draws < 1_000_000 {
        return Err(format!("bulk fixture covers only {draws} draws (< 10^6)"));
    }
    let mut total_values = 0u64;
    for &index in indices {
        let run = runs
            .get(index)
            .ok_or_else(|| format!("bulk run index {index} out of range ({})", runs.len()))?;
        let seed = run["seed"].as_str().expect("seed");
        if let Some(made_by) = run.get("random_string") {
            let length = made_by[0].as_u64().expect("length") as usize;
            let x = num(&made_by[1]);
            let got = rng::random_string(length, x);
            if got != seed {
                return Err(format!(
                    "bulk run {index}: random_string({length}, {x:e}) expected {seed:?}, got {got:?}"
                ));
            }
        }
        let got = replay_bulk(&schedule, run);
        let want_count = run["values"].as_u64().expect("values");
        let want_hash = run["digest"].as_str().expect("digest");
        if got.count != want_count || format!("{:016x}", got.hash) != want_hash {
            let injected = run.get("hashed_seed").is_some() || run.get("streams").is_some();
            return Err(format!(
                "bulk run {index} (seed {seed:?}{}): got {} values digest {:016x}; LuaJIT has \
                 {want_count} values digest {want_hash}",
                if injected { ", injected" } else { "" },
                got.count,
                got.hash
            ));
        }
        total_values += got.count;
    }
    Ok(total_values)
}

// ---------------------------------------------------------------------------
// parity_specs.json + golden_v2.json replay
// ---------------------------------------------------------------------------

fn chain(prev: &str, item: &str) -> String {
    let mut input = String::with_capacity(prev.len() + 1 + item.len());
    input.push_str(prev);
    input.push(':');
    input.push_str(item);
    sha256_hex(input.as_bytes())
}

#[derive(Default)]
struct GoldenReplay {
    digest: String,
    records: usize,
    checkpoints: Vec<String>,
    actions_taken: usize,
    checks: BTreeMap<String, bool>,
}

impl GoldenReplay {
    fn push(&mut self, kind: &str, payload: &Value) {
        let item = canon::digest(&json!([kind, payload]));
        self.digest = chain(&self.digest, &item);
        self.records += 1;
        if self.records.is_multiple_of(10) {
            self.checkpoints.push(self.digest[..16].to_owned());
        }
    }
}

fn scenario_check(name: &str, snapshot: &Value) -> Result<bool, String> {
    let jokers = || {
        snapshot["areas"]["jokers"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
    };
    let last_score = || snapshot["sim"]["last_score"].clone();
    let bones_saved = || -> bool {
        snapshot["phase"] != "game_over" && !jokers().iter().any(|j| j["center"] == "j_mr_bones")
    };
    let result = match name {
        "score_positive" => last_score()
            .get("total")
            .and_then(Value::as_f64)
            .is_some_and(|v| v > 0.0),
        "bones_saved" => bones_saved(),
        "debuffed_and_saved" => {
            let last = last_score();
            last["debuffed"].as_bool() == Some(true) && bones_saved()
        }
        "six_destroyed" => snapshot["areas"]["consumables"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .any(|card| {
                card["center"]
                    .as_str()
                    .and_then(center_by_key)
                    .is_some_and(|center| center.get().set == CenterSet::Spectral)
            }),
        "two_jokers" => jokers().len() >= 2,
        other => return Err(format!("unknown scenario check {other:?}")),
    };
    Ok(result)
}

fn make_game(start: &Value, setup: &Value) -> Result<Game, String> {
    let back_str = start["back"].as_str().ok_or("start.back missing")?;
    let back = center_by_key(back_str).ok_or_else(|| format!("unknown back {back_str:?}"))?;
    let stake = start["stake"].as_u64().ok_or("start.stake missing")? as u8;
    let seed = start["seed"]
        .as_str()
        .ok_or("start.seed missing")?
        .to_owned();
    let challenge = match start["challenge"].as_str() {
        Some(id) => Some(
            jackdaw_core::run::challenge_id(id)
                .ok_or_else(|| format!("unknown challenge {id:?}"))?,
        ),
        None => None,
    };
    let mut game = Game::new_run(&RunSpec {
        back,
        stake,
        seed,
        challenge,
    })
    .map_err(|e| format!("new_run: {e}"))?;
    if let Some(ops) = setup.as_array() {
        for (i, op) in ops.iter().enumerate() {
            game.apply_setup_op(op)
                .map_err(|e| format!("setup op {i} {op}: {e}"))?;
        }
    }
    Ok(game)
}

fn replay_golden_spec(spec: &Value) -> Result<GoldenReplay, String> {
    let name = spec["name"].as_str().unwrap_or("<unnamed>");
    let mut game =
        make_game(&spec["start"], &spec["setup"]).map_err(|e| format!("spec {name:?}: {e}"))?;
    let tape = spec["tape"]
        .as_array()
        .ok_or_else(|| format!("spec {name:?}: tape missing"))?;
    let max_steps = spec["max_steps"].as_u64().unwrap_or(0) as usize;
    let check = spec["check"].as_str();
    let check_after = spec["check_after"].as_u64().unwrap_or(0) as usize;

    let mut replay = GoldenReplay::default();
    replay.push("setup", &game.snapshot());
    let mut checked = check.is_none();
    let mut pos = 0usize;
    let mut step = 0usize;
    while step < max_steps {
        let current_step = step;
        step += 1;
        let snapshot = game.snapshot();
        if !checked && replay.actions_taken >= check_after {
            let check_name = check.expect("unchecked without check");
            let ok = scenario_check(check_name, &snapshot)
                .map_err(|e| format!("spec {name:?} step {current_step}: {e}"))?;
            replay.checks.insert("scenario".to_owned(), ok);
            checked = true;
        }
        let legal = Value::Array(game.legal_actions().iter().map(Action::to_json).collect());
        replay.push("state", &json!({"snapshot": snapshot, "legal": legal}));
        if snapshot["phase"] == "game_over"
            || snapshot["run"]["won"] == Value::Bool(true)
            || legal.as_array().is_some_and(Vec::is_empty)
        {
            break;
        }
        let Some(action_value) = tape.get(pos) else {
            replay.push("tape-exhausted", &Value::Null);
            break;
        };
        pos += 1;
        let stepped = Action::from_json(action_value)
            .and_then(|action| game.step(&action).map_err(|e| e.to_string()));
        match stepped {
            Ok(()) => {
                replay.actions_taken += 1;
                replay.push("action", action_value);
            }
            Err(_) => {
                replay.push("raised", action_value);
                break;
            }
        }
    }
    let final_snapshot = game.snapshot();
    if !checked {
        let check_name = check.expect("unchecked without check");
        let ok = scenario_check(check_name, &final_snapshot)
            .map_err(|e| format!("spec {name:?} final: {e}"))?;
        replay.checks.insert("scenario".to_owned(), ok);
    }
    replay.push("final", &final_snapshot);
    Ok(replay)
}

fn fast_parity_indices(specs: &[Value]) -> Vec<usize> {
    let mut indices: Vec<usize> = Vec::new();
    if !specs.is_empty() {
        indices.push(0);
        if let Some(i) = specs
            .iter()
            .position(|s| s["setup"].as_array().is_some_and(|ops| !ops.is_empty()))
        {
            indices.push(i);
        }
        if let Some(i) = specs.iter().position(|s| !s["check"].is_null()) {
            indices.push(i);
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}

fn fast_bulk_indices(n: usize) -> Vec<usize> {
    if n <= 4 {
        return (0..n).collect();
    }
    (0..4).map(|i| i * (n - 1) / 3).collect()
}

fn verify_golden_v2(
    specs_data: &Value,
    golden: &Value,
    indices: &[usize],
) -> Result<(usize, usize, usize), String> {
    let specs = specs_data["specs"]
        .as_array()
        .ok_or("parity_specs.specs missing")?;
    let trajectories = golden["trajectories"]
        .as_object()
        .ok_or("golden_v2.trajectories missing")?;
    let mut total_actions = 0usize;
    let mut total_records = 0usize;
    for &index in indices {
        let spec = specs
            .get(index)
            .ok_or_else(|| format!("parity spec index {index} out of range ({})", specs.len()))?;
        let name = spec["name"].as_str().unwrap_or("<unnamed>");
        let expected = trajectories
            .get(name)
            .ok_or_else(|| format!("golden_v2 missing trajectory {name:?}"))?;
        let got = replay_golden_spec(spec).map_err(|e| format!("spec {name:?}: {e}"))?;
        let want_digest = expected["digest"].as_str().unwrap_or("<missing>");
        let want_records = expected["records"].as_u64().unwrap_or(0) as usize;
        let want_actions = expected["actions"].as_u64().unwrap_or(0) as usize;
        let want_checkpoints: Vec<String> = expected["checkpoints"]
            .as_array()
            .map(|list| {
                list.iter()
                    .map(|v| v.as_str().unwrap_or_default().to_owned())
                    .collect()
            })
            .unwrap_or_default();
        let want_checks: BTreeMap<String, bool> = expected["checks"]
            .as_object()
            .map(|map| {
                map.iter()
                    .map(|(k, v)| (k.clone(), v.as_bool().unwrap_or(false)))
                    .collect()
            })
            .unwrap_or_default();
        if got.digest != want_digest
            || got.records != want_records
            || got.actions_taken != want_actions
            || got.checkpoints != want_checkpoints
            || got.checks != want_checks
        {
            let first_cp = got
                .checkpoints
                .iter()
                .zip(&want_checkpoints)
                .position(|(a, b)| a != b);
            return Err(format!(
                "spec {name:?}: digest expected {want_digest}, got {}; records expected \
                 {want_records}, got {}; actions expected {want_actions}, got {}; checkpoints \
                 expected {}, got {} (first diff {first_cp:?}); checks expected {want_checks:?}, \
                 got {:?}",
                got.digest,
                got.records,
                got.actions_taken,
                want_checkpoints.len(),
                got.checkpoints.len(),
                got.checks
            ));
        }
        total_actions += got.actions_taken;
        total_records += got.records;
    }
    Ok((indices.len(), total_actions, total_records))
}

// ---------------------------------------------------------------------------
// Gate
// ---------------------------------------------------------------------------

#[test]
fn frozen_luajit_oracle_gate() {
    let mode = std::env::var("LUAIJIT_ORACLE_MODE").unwrap_or_else(|_| "fast".to_owned());
    let full = match mode.as_str() {
        "fast" => false,
        "full" => true,
        other => panic!("invalid LUAIJIT_ORACLE_MODE {other:?} (expected \"fast\" or \"full\")"),
    };
    let started = Instant::now();

    let hand = load_fixture("hand_eval_luajit.json");
    let hand_cases =
        verify_hand_eval(&hand).unwrap_or_else(|e| panic!("FAIL hand_eval_luajit: {e}"));
    println!("[PASS] hand_eval_luajit.json cases={hand_cases}");

    let rng_core = load_fixture("rng_luajit.json");
    let rng_detail =
        verify_rng_core(&rng_core).unwrap_or_else(|e| panic!("FAIL rng_luajit.json: {e}"));
    println!("[PASS] rng_luajit.json sections: {rng_detail}");

    let specs = load_fixture("parity_specs.json");
    let golden = load_fixture("golden_v2.json");
    let all_specs = specs["specs"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let parity_indices = if full {
        (0..all_specs.len()).collect::<Vec<_>>()
    } else {
        fast_parity_indices(all_specs)
    };
    let (parity_count, parity_actions, parity_records) =
        verify_golden_v2(&specs, &golden, &parity_indices)
            .unwrap_or_else(|e| panic!("FAIL golden_v2 parity replay: {e}"));
    println!(
        "[PASS] golden_v2.json specs={parity_count}/{} actions={parity_actions} records={parity_records}",
        all_specs.len()
    );

    let bulk = load_fixture("rng_luajit_bulk.json");
    let all_runs = bulk["runs"].as_array().map(Vec::len).unwrap_or(0);
    let bulk_indices = if full {
        (0..all_runs).collect::<Vec<_>>()
    } else {
        fast_bulk_indices(all_runs)
    };
    let bulk_values = verify_rng_bulk(&bulk, &bulk_indices)
        .unwrap_or_else(|e| panic!("FAIL rng_luajit_bulk.json: {e}"));
    println!(
        "[PASS] rng_luajit_bulk.json runs={}/{} values_checked={bulk_values}",
        bulk_indices.len(),
        all_runs
    );

    println!(
        "[SUMMARY] mode={mode} elapsed_ms={}",
        started.elapsed().as_millis()
    );
}

// ---------------------------------------------------------------------------
// SHA-256 for the golden trajectory chain (stdlib-only test helper)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(value);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        write!(out, "{word:08x}").expect("write hex");
    }
    out
}
