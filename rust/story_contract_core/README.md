# Rust deterministic story contract core

This crate is the optional CPU-only structural validation backend for the planner
(`planner/rust_contract_core.py`). It checks only explicit IDs, references, fate/presence
invariants, scene-event references and setup/payoff ordering. It never makes semantic
story decisions.

Build it outside Kaggle and attach the compiled binary or wheel artifact:

```bash
cargo build --release --manifest-path rust/story_contract_core/Cargo.toml
# optional: copy target/release/story_contract_core into an artifact dataset
export H3_RUST_CONTRACT_BIN=/path/to/story_contract_core
```

Input on stdin is JSON `{"plan": <canonical plan or dict>}`; output is JSON with
`findings`. When the binary is absent, `planner/rust_contract_core.py` uses the
equivalent Python rule registry (`planner/contract_rules.py`) and reports
`backend: python_fallback`. Set `H3_RUST_CONTRACT_REQUIRED=1` to fail closed if the
Rust binary is missing. The Python planner never compiles Rust at runtime.
