use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::{self, Read, Write};

fn as_array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

fn as_str(value: &Value, key: &str) -> String {
    value.get(key).and_then(Value::as_str).unwrap_or("").trim().to_string()
}

fn field_ids(value: &Value, key: &str) -> Vec<String> {
    let mut result = Vec::new();
    if let Some(items) = value.get(key).and_then(Value::as_array) {
        for item in items {
            if let Some(text) = item.as_str() {
                let trimmed = text.trim();
                if !trimmed.is_empty() && trimmed != "none" {
                    result.push(trimmed.to_string());
                }
            }
        }
    } else if let Some(text) = value.get(key).and_then(Value::as_str) {
        for part in text.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("none") {
                result.push(trimmed.to_string());
            }
        }
    }
    result
}

fn finding(code: &str, message: String, fields: Vec<&str>, scenes: Vec<i64>, characters: Vec<String>, entities: Vec<String>) -> Value {
    json!({
        "code": code,
        "message": message,
        "severity": "error",
        "stage": "rust_story_contract_core",
        "fields": fields,
        "scenes": scenes,
        "characters": characters,
        "entities": entities,
        "repairable": true,
        "repair_scope": fields,
    })
}

fn scene_list(plan: &Value) -> Vec<(i64, Vec<String>, Vec<String>, Vec<String>)> {
    let mut result = Vec::new();
    let scenes = plan.get("scenes");
    if let Some(Value::Object(map)) = scenes {
        let mut keys: Vec<i64> = map.keys().filter_map(|k| k.parse::<i64>().ok()).collect();
        keys.sort();
        for number in keys {
            let state = &map[&number.to_string()];
            let on = field_ids(state, "ON_SCREEN_CHARACTER_IDS");
            let on = if on.is_empty() { field_ids(state, "ON_SCREEN_PRESENT") } else { on };
            let entry = field_ids(state, "ENTRY_PRESENT_IDS");
            let entry = if entry.is_empty() { field_ids(state, "ENTRY_PRESENT") } else { entry };
            let exit = field_ids(state, "EXIT_PRESENT_IDS");
            let exit = if exit.is_empty() { field_ids(state, "EXIT_PRESENT") } else { exit };
            result.push((number, on, entry, exit));
        }
    } else if let Some(items) = scenes.and_then(Value::as_array) {
        for (index, scene) in items.iter().enumerate() {
            let number = scene.get("number").and_then(Value::as_i64).unwrap_or(index as i64 + 1);
            let on = field_ids(scene, "on_screen_character_ids");
            let on = if on.is_empty() { field_ids(scene, "ON_SCREEN_CHARACTER_IDS") } else { on };
            let entry = field_ids(scene, "entry_present_ids");
            let entry = if entry.is_empty() { field_ids(scene, "ENTRY_PRESENT_IDS") } else { entry };
            let exit = field_ids(scene, "exit_present_ids");
            let exit = if exit.is_empty() { field_ids(scene, "EXIT_PRESENT_IDS") } else { exit };
            result.push((number, on, entry, exit));
        }
    }
    result
}

fn validate(plan: &Value) -> Vec<Value> {
    let mut findings = Vec::new();
    let cast = as_array(plan, "cast");
    let registry = as_array(plan, "entity_registry");
    let events = as_array(plan, "state_events");
    let pairs = as_array(plan, "setup_payoff_map");

    let mut cast_ids: HashSet<String> = HashSet::new();
    for member in cast {
        let cid = as_str(member, "character_id");
        if cid.is_empty() { continue; }
        if !cast_ids.insert(cid.clone()) {
            findings.push(finding(
                "DUPLICATE_CHARACTER_ID",
                format!("duplicate stable character_id {cid:?}"),
                vec!["character_id"], vec![], vec![cid], vec![],
            ));
        }
    }
    let mut registry_ids: HashSet<String> = HashSet::new();
    for record in registry {
        let eid = as_str(record, "entity_id");
        if eid.is_empty() { continue; }
        if !registry_ids.insert(eid.clone()) {
            findings.push(finding(
                "cast_duplicate",
                format!("duplicate stable entity_id {eid:?}"),
                vec!["entity_id"], vec![], vec![], vec![eid],
            ));
        }
    }
    let linked_cast: HashSet<String> = registry
        .iter()
        .map(|record| as_str(record, "character_id"))
        .filter(|cid| cast_ids.contains(cid))
        .collect();
    for member in cast {
        let cid = as_str(member, "character_id");
        if !cid.is_empty() && !linked_cast.contains(&cid) {
            findings.push(finding(
                "entity_registry",
                format!("CAST character_id {cid:?} has no linked entity_registry record"),
                vec!["entity_registry", "character_id"], vec![], vec![cid], vec![],
            ));
        }
    }

    let scenes = scene_list(plan);
    let scene_count = scenes.len() as i64;
    let scene_numbers: HashSet<i64> = scenes.iter().map(|item| item.0).collect();
    for (_, on, _, _) in &scenes {
        for cid in on {
            if !cast_ids.contains(cid) {
                findings.push(finding(
                    "UNKNOWN_CHARACTER_REFERENCE",
                    format!("scene on_screen_character_ids references unknown character_id {cid:?}"),
                    vec!["on_screen_character_ids"], vec![], vec![cid.clone()], vec![],
                ));
            }
        }
    }
    for pair in scenes.windows(2) {
        let prev_exit = &pair[0].3;
        let cur_entry = &pair[1].2;
        if prev_exit != cur_entry {
            findings.push(finding(
                "SCENE_PRESENCE_INCONSISTENT",
                format!("scene {} entry_present_ids does not inherit scene {} exit_present_ids", pair[1].0, pair[0].0),
                vec!["entry_present_ids"], vec![pair[1].0], vec![], vec![],
            ));
        }
    }

    for member in cast {
        let cid = as_str(member, "character_id");
        let fate = as_str(member, "fate_status").to_lowercase();
        let death = member.get("death_scene").and_then(Value::as_i64);
        let terminal = matches!(fate.as_str(), "dead" | "terminated" | "destroyed");
        if terminal && death.is_none() {
            findings.push(finding(
                "CHARACTER_FATE_ALIGNMENT",
                format!("CAST character {cid:?} fate_status={fate:?} requires an integer death_scene"),
                vec!["fate_status", "death_scene"], vec![], vec![cid.clone()], vec![],
            ));
        }
        if !terminal && death.is_some() {
            findings.push(finding(
                "CHARACTER_FATE_ALIGNMENT",
                format!("CAST character {cid:?} has death_scene but fate_status={fate:?}"),
                vec!["fate_status", "death_scene"], vec![], vec![cid.clone()], vec![],
            ));
        }
        if let Some(death_scene) = death {
            for (number, on, _, _) in &scenes {
                if *number > death_scene && on.contains(&cid) {
                    findings.push(finding(
                        "CHARACTER_FATE_ALIGNMENT",
                        format!("CAST character {cid:?} appears on screen in scene {number} after death_scene {death_scene}"),
                        vec!["on_screen_character_ids", "death_scene"], vec![*number], vec![cid.clone()], vec![],
                    ));
                }
            }
        }
    }

    let scene_event_ids: HashMap<String, i64> = scene_numbers
        .iter()
        .map(|number| (format!("scene_{number:02}_event"), *number))
        .collect();
    for event in events {
        let eid = as_str(event, "state_event_id");
        let scene = event.get("scene").and_then(Value::as_i64);
        if let Some(scene_number) = scene {
            if !scene_numbers.contains(&scene_number) || scene_number < 1 || scene_number > scene_count {
                findings.push(finding(
                    "state_event",
                    format!("state event {eid:?} references unknown scene {scene_number}"),
                    vec!["scene"], vec![scene_number], vec![], vec![],
                ));
            }
        }
        let entity_id = as_str(event, "entity_id");
        if !registry_ids.contains(&entity_id) {
            findings.push(finding(
                "state_event",
                format!("state event {eid:?} references unknown registry entity_id {entity_id:?}"),
                vec!["entity_id"], vec![], vec![], vec![entity_id],
            ));
        }
        let actor_id = as_str(event, "actor_id");
        if !actor_id.is_empty() && !cast_ids.contains(&actor_id) && !registry_ids.contains(&actor_id) {
            findings.push(finding(
                "state_event",
                format!("state event {eid:?} references unknown actor_id {actor_id:?}"),
                vec!["actor_id"], vec![], vec![actor_id], vec![],
            ));
        }
        let scene_event_id = as_str(event, "scene_event_id");
        if !scene_event_id.is_empty() {
            match (scene_event_ids.get(&scene_event_id), scene) {
                (None, _) => findings.push(finding(
                    "STATE_EVENT_REFERENCE_INVALID",
                    format!("state event {eid:?} references unknown scene_event_id {scene_event_id:?}"),
                    vec!["scene_event_id"], vec![], vec![], vec![],
                )),
                (Some(owner), Some(declared)) if *owner != declared => findings.push(finding(
                    "STATE_EVENT_REFERENCE_INVALID",
                    format!("state event {eid:?} scene_event_id {scene_event_id:?} belongs to scene {owner}, declared scene {declared}"),
                    vec!["scene_event_id", "scene"], vec![declared], vec![], vec![],
                )),
                _ => {}
            }
        }
    }

    let mut pair_ids: BTreeSet<String> = BTreeSet::new();
    for pair in pairs {
        let pid = as_str(pair, "pair_id");
        if !pid.is_empty() && !pair_ids.insert(pid.clone()) {
            findings.push(finding(
                "setup_payoff_map",
                format!("duplicate pair_id {pid:?}"),
                vec!["pair_id"], vec![], vec![], vec![],
            ));
        }
        let plant = pair.get("plant_scene").and_then(Value::as_i64).unwrap_or(0);
        let payoff = pair.get("payoff_scene").and_then(Value::as_i64).unwrap_or(0);
        if !(1 <= plant && plant < payoff && payoff <= scene_count) {
            findings.push(finding(
                "SETUP_PAYOFF_REFERENCE_INVALID",
                format!("setup/payoff {pid:?} has invalid plant/payoff scene ordering {plant}->{payoff}"),
                vec!["plant_scene", "payoff_scene"], vec![plant, payoff], vec![], vec![],
            ));
        }
    }
    findings
}

fn main() {
    let mut input = String::new();
    if let Err(error) = io::stdin().read_to_string(&mut input) {
        let _ = writeln!(io::stdout(), "{}", json!({"error": error.to_string()}));
        std::process::exit(2);
    }
    let payload: Value = match serde_json::from_str(&input) {
        Ok(value) => value,
        Err(error) => {
            let _ = writeln!(io::stdout(), "{}", json!({"error": format!("invalid JSON: {error}")}));
            std::process::exit(2);
        }
    };
    let plan = payload.get("plan").unwrap_or(&payload);
    let response = json!({
        "backend": "rust",
        "schema_version": 1,
        "findings": validate(plan),
    });
    let _ = writeln!(io::stdout(), "{}", response);
}
