//! Native CLI helper for Jarvis Cognitive OS.
//!
//! Contract:
//! - One command per invocation, one JSON object on stdout.
//! - Optional live progress events on stderr prefixed with '@'.
//! - Consumed by `src/jarvis/ui_automation/hands_cli_backend.py`.
//!
//! Build on Windows once Rust (`rustup`) is installed:
//!   cargo build --release

use serde_json::{json, Value};
use std::io::Write;

fn emit(value: Value) -> ! {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{value}");
    let _ = out.flush();
    std::process::exit(0);
}

fn fail(msg: &str) -> ! {
    emit(json!({ "ok": false, "error": msg }));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        fail("no command supplied (expected: ping, windows, front, ui, ocr-find, act)");
    };

    match cmd {
        "ping" | "--self-test" => emit(json!({
            "ok": true,
            "helper": "jarvis-hands",
            "version": env!("CARGO_PKG_VERSION"),
            "os": std::env::consts::OS,
        })),
        "windows" | "front" | "ui" | "ocr-find" | "act" => emit(json!({
            "ok": false,
            "error": format!("command '{cmd}' scaffold ready; wire Windows UIA/OCR crate bindings before release build"),
        })),
        other => fail(&format!("unknown command: {other}")),
    }
}
