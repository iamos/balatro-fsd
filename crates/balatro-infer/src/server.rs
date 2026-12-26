//! Lightweight pure-std HTTP/1.1 JSON sidecar server (`GET /health`, `POST /decide`).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use balatro_core::SCHEMA_VERSION;
use serde_json::json;

use crate::{DecideRequest, DecisionEngine};

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn handle_client(mut stream: TcpStream, engine: Arc<Mutex<DecisionEngine>>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }

    match (method, path) {
        ("GET", "/health") => {
            let body = json!({
                "status": "ok",
                "engine": "balatro-infer",
                "schema_version": SCHEMA_VERSION,
            })
            .to_string();
            write_json_response(&mut stream, "200 OK", &body)
        }
        ("POST", "/decide") => match serde_json::from_slice::<DecideRequest>(&body_bytes) {
            Ok(req) => {
                let decision = {
                    let mut guard = engine.lock().unwrap_or_else(|e| e.into_inner());
                    guard.decide_request(&req)
                };
                let body = serde_json::to_string(&decision).unwrap_or_else(|_| "{}".to_string());
                write_json_response(&mut stream, "200 OK", &body)
            }
            Err(err) => {
                let body = json!({ "error": format!("invalid DecideRequest: {err}") }).to_string();
                write_json_response(&mut stream, "400 Bad Request", &body)
            }
        },
        _ => {
            let body = json!({ "error": "not found" }).to_string();
            write_json_response(&mut stream, "404 Not Found", &body)
        }
    }
}

/// Bind `addr` and serve requests forever on the calling thread.
pub fn serve_blocking(addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let local_addr = listener.local_addr()?;
    eprintln!("balatro-infer listening on http://{local_addr}");
    let engine = Arc::new(Mutex::new(DecisionEngine::heuristic()));
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let engine_ref = Arc::clone(&engine);
                thread::spawn(move || {
                    let _ = handle_client(s, engine_ref);
                });
            }
            Err(err) => eprintln!("accept error: {err}"),
        }
    }
    Ok(())
}

/// Spawn a background HTTP sidecar bound to `addr` (use `"127.0.0.1:0"` for ephemeral port).
pub fn spawn_background(addr: &str) -> std::io::Result<SocketAddr> {
    let listener = TcpListener::bind(addr)?;
    let local_addr = listener.local_addr()?;
    let engine = Arc::new(Mutex::new(DecisionEngine::heuristic()));
    thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let engine_ref = Arc::clone(&engine);
            let _ = handle_client(s, engine_ref);
        }
    });
    Ok(local_addr)
}

/// Send a single HTTP/1.1 `POST /decide` request over a loopback `TcpStream`.
pub fn post_decide_http(
    addr: SocketAddr,
    req: &DecideRequest,
) -> Result<balatro_core::ActionDecision, String> {
    let payload = serde_json::to_string(req).map_err(|e| e.to_string())?;
    let mut stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    let http_req = format!(
        "POST /decide HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream
        .write_all(http_req.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let (_, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    serde_json::from_str(body).map_err(|e| format!("decode ActionDecision error: {e}; body={body}"))
}
