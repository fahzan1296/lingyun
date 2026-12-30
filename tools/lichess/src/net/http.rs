//! Pure-Rust HTTPS transport via system `curl` for Lichess Bot API & Hugging Face Hub API.
//!
//! Zero external crate dependencies: supports NDJSON streaming, HTTP 429 `Retry-After` parsing,
//! timeouts, and atomic Hugging Face Dataset commits via base64 NDJSON without `git-lfs`.

use std::fs;
use std::io::{BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

use crate::net::encode::{base64_encode, escape_json_str};

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub retry_after_secs: Option<u64>,
    pub body: String,
}

impl HttpResponse {
    pub fn is_ok(&self) -> bool {
        (200..300).contains(&self.status)
    }
}

fn parse_curl_response(raw: &[u8]) -> Result<HttpResponse, String> {
    let text = String::from_utf8_lossy(raw);
    // Curl with `-i` may emit multiple header blocks (e.g. 100 Continue or redirects).
    // Split on `\r\n\r\n` or `\n\n` and find the last HTTP/ header block.
    let (headers_str, body_str) = if let Some(idx) = text.rfind("\r\n\r\n") {
        (&text[..idx], &text[idx + 4..])
    } else if let Some(idx) = text.rfind("\n\n") {
        (&text[..idx], &text[idx + 2..])
    } else {
        ("", text.as_ref())
    };

    let mut status = 0u16;
    let mut retry_after_secs = None;
    for line in headers_str.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("HTTP/") {
            let mut parts = trimmed.split_whitespace();
            let _proto = parts.next();
            if let Some(code_str) = parts.next()
                && let Ok(code) = code_str.parse::<u16>()
            {
                status = code;
            }
        } else if let Some((k, v)) = trimmed.split_once(':')
            && k.eq_ignore_ascii_case("retry-after")
        {
            retry_after_secs = v.trim().parse::<u64>().ok();
        }
    }

    Ok(HttpResponse {
        status,
        retry_after_secs,
        body: body_str.to_string(),
    })
}

pub fn http_get(url: &str, bearer_token: &str, timeout_secs: u64) -> Result<HttpResponse, String> {
    let out = Command::new("curl")
        .args([
            "-sS",
            "-i",
            "--connect-timeout",
            "10",
            "--max-time",
            &timeout_secs.to_string(),
            "-H",
            &format!("Authorization: Bearer {bearer_token}"),
            "-H",
            "Accept: application/json, application/x-ndjson",
            url,
        ])
        .output()
        .map_err(|e| format!("failed to spawn curl: {e}"))?;

    if !out.status.success() && out.stdout.is_empty() {
        return Err(format!(
            "curl GET failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    parse_curl_response(&out.stdout)
}

pub fn http_post_form(
    url: &str,
    bearer_token: &str,
    fields: &[(&str, &str)],
    timeout_secs: u64,
) -> Result<HttpResponse, String> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "-i",
        "-X",
        "POST",
        "--connect-timeout",
        "10",
        "--max-time",
        &timeout_secs.to_string(),
        "-H",
        &format!("Authorization: Bearer {bearer_token}"),
    ]);
    for (k, v) in fields {
        cmd.arg("-d").arg(format!("{k}={v}"));
    }
    cmd.arg(url);

    let out = cmd
        .output()
        .map_err(|e| format!("failed to spawn curl POST: {e}"))?;
    if !out.status.success() && out.stdout.is_empty() {
        return Err(format!(
            "curl POST failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    parse_curl_response(&out.stdout)
}

/// Spawn a long-lived NDJSON streaming GET request (for `/api/stream/event` and `/api/bot/game/stream/{id}`).
pub fn spawn_ndjson_stream(
    url: &str,
    bearer_token: &str,
) -> Result<(Child, BufReader<ChildStdout>), String> {
    let mut child = Command::new("curl")
        .args([
            "-sS",
            "-N",
            "--no-buffer",
            "--connect-timeout",
            "15",
            "--keepalive-time",
            "20",
            "-H",
            &format!("Authorization: Bearer {bearer_token}"),
            "-H",
            "Accept: application/x-ndjson",
            url,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn curl stream: {e}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "curl stream stdout unavailable".to_string())?;
    Ok((child, BufReader::new(stdout)))
}

/// Upload one or more local files directly to a Hugging Face Dataset repository via the Hub Commit API.
///
/// Uses `POST https://huggingface.co/api/datasets/{repo}/commit/{branch}` with NDJSON base64 payload:
/// zero git clone, zero git-lfs cache, minimal disk usage!
pub fn upload_hf_dataset_files(
    repo_id: &str,
    branch: &str,
    hf_token: &str,
    commit_summary: &str,
    files: &[(&Path, String)],
) -> Result<HttpResponse, String> {
    if files.is_empty() {
        return Err("no files to upload".into());
    }
    let mut ndjson = String::new();
    ndjson.push_str(&format!(
        "{{\"key\":\"header\",\"value\":{{\"summary\":\"{}\"}}}}\n",
        escape_json_str(commit_summary)
    ));
    for (local_path, remote_path) in files {
        let bytes = fs::read(local_path)
            .map_err(|e| format!("failed reading {} for HF upload: {e}", local_path.display()))?;
        let b64 = base64_encode(&bytes);
        ndjson.push_str(&format!(
            "{{\"key\":\"file\",\"value\":{{\"content\":\"{}\",\"path\":\"{}\",\"encoding\":\"base64\"}}}}\n",
            b64,
            escape_json_str(remote_path)
        ));
    }

    let url = format!("https://huggingface.co/api/datasets/{repo_id}/commit/{branch}");
    let mut child = Command::new("curl")
        .args([
            "-sS",
            "-i",
            "-X",
            "POST",
            "--connect-timeout",
            "15",
            "--max-time",
            "120",
            "-H",
            &format!("Authorization: Bearer {hf_token}"),
            "-H",
            "Content-Type: application/x-ndjson",
            "--data-binary",
            "@-",
            &url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn curl for HF commit: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(ndjson.as_bytes())
            .map_err(|e| format!("failed writing HF NDJSON payload: {e}"))?;
    }

    let out = child
        .wait_with_output()
        .map_err(|e| format!("HF curl wait failed: {e}"))?;
    if !out.status.success() && out.stdout.is_empty() {
        return Err(format!(
            "HF commit failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    parse_curl_response(&out.stdout)
}
