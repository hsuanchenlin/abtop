use super::process::{self, ProcInfo};
use crate::model::{AgentSession, ChildProcess, SessionStatus, ToolCall};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// Collector for Moonshot Kimi-CLI sessions.
///
/// Discovery strategy:
/// 1. `ps` to find running `kimi` processes.
/// 2. Resolve each PID's cwd. Kimi names its session directory after
///    `md5(cwd)` literally (verified: `md5("/Users/hsuan") =
///    1bed89d11f51e5bc24deae889113db5a` matches the actual directory
///    name on disk), so we hash and look up directly.
/// 3. Inside `~/.kimi/sessions/<md5>/`, pick the most-recently-modified
///    `<session-uuid>/` subdirectory and read its `wire.jsonl`. Kimi's
///    `~/.kimi/kimi.json` also exposes `last_session_id` per work_dir
///    but that field is updated lazily, so mtime is more reliable for
///    "the session this PID is using right now".
///
/// wire.jsonl schema (one event per line):
/// - `{type:"metadata", protocol_version}`: first line.
/// - `{timestamp, message:{type:"TurnBegin", payload:{user_input:[{text}]}}}`
/// - `{timestamp, message:{type:"StepBegin", payload:{n}}}`
/// - `{timestamp, message:{type:"ContentPart", payload:{type:"think"|"text", text}}}`
/// - `{timestamp, message:{type:"ToolCall", payload:{type, id, function:{name, arguments}, ...}}}`
/// - `{timestamp, message:{type:"StatusUpdate", payload:{context_usage,
///   context_tokens, max_context_tokens, token_usage:{input_other,
///   output, input_cache_read, input_cache_creation}, ...}}}` ← tokens
/// - `{timestamp, message:{type:"ToolResult", payload:{tool_call_id, return_value}}}`
/// - `{timestamp, message:{type:"TurnEnd", payload:{}}}`
pub struct KimiCollector {
    sessions_root: PathBuf,
    config_root: PathBuf,
}

impl KimiCollector {
    pub fn new() -> Self {
        let home = dirs::home_dir().unwrap_or_default();
        let kimi_root = home.join(".kimi");
        Self {
            sessions_root: kimi_root.join("sessions"),
            config_root: kimi_root,
        }
    }

    fn collect_sessions(&self, shared: &super::SharedProcessData) -> Vec<AgentSession> {
        if !self.sessions_root.exists() {
            return vec![];
        }

        let pids = Self::find_kimi_pids(&shared.process_info);
        if pids.is_empty() {
            return vec![];
        }

        let cwds = process::get_pid_cwds(&pids);

        let mut sessions = Vec::new();
        let mut seen_session_dirs = std::collections::HashSet::new();

        for pid in pids {
            let Some(cwd) = cwds.get(&pid) else { continue };
            let cwd_str = cwd.to_string_lossy().to_string();
            let workdir_hash = md5_hex(cwd_str.as_bytes());
            let workdir_dir = self.sessions_root.join(&workdir_hash);
            let Some(session_dir) = newest_session_dir(&workdir_dir) else {
                continue;
            };
            // Multiple kimi PIDs in the same cwd would land on the same
            // session_dir; only show one row.
            if !seen_session_dirs.insert(session_dir.clone()) {
                continue;
            }
            // The original Kimi-CLI write its event stream to wire.jsonl;
            // the current "Kimi Code" build only writes context.jsonl
            // (chat-message format, no typed events). Prefer wire.jsonl
            // when present (richer event data) and fall back to
            // context.jsonl otherwise so new-build sessions still appear.
            let wire_path = session_dir.join("wire.jsonl");
            let context_path = session_dir.join("context.jsonl");
            let (path, format) = if wire_path.exists() {
                (wire_path, KimiFileFormat::Wire)
            } else if context_path.exists() {
                (context_path, KimiFileFormat::Context)
            } else {
                continue;
            };
            if let Some(session) = self.load_session(
                pid,
                cwd_str,
                &path,
                format,
                &shared.process_info,
                &shared.children_map,
                &shared.ports,
            ) {
                sessions.push(session);
            }
        }

        sessions.sort_by_key(|s| std::cmp::Reverse(s.started_at));
        sessions
    }

    #[allow(clippy::too_many_arguments)]
    fn load_session(
        &self,
        pid: u32,
        cwd: String,
        path: &Path,
        format: KimiFileFormat,
        process_info: &HashMap<u32, ProcInfo>,
        children_map: &HashMap<u32, Vec<u32>>,
        ports: &HashMap<u32, Vec<u16>>,
    ) -> Option<AgentSession> {
        // Session UUID is the directory containing the parsed file.
        let session_id = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let result = match format {
            KimiFileFormat::Wire => parse_kimi_wire(path)?,
            KimiFileFormat::Context => parse_kimi_context(path)?,
        };

        let proc = process_info.get(&pid);
        let mem_mb = proc.map(|p| p.rss_kb / 1024).unwrap_or(0);
        let pid_alive = proc.is_some();
        let project_name = process::last_path_segment(&cwd).unwrap_or("?").to_string();

        // Kimi session model: TurnBegin opens, TurnEnd closes. While a turn
        // is open and no tool is in flight, the model is generating.
        let status = if !pid_alive {
            SessionStatus::Done
        } else {
            let has_active_child =
                process::has_active_descendant(pid, children_map, process_info, 5.0);
            if has_active_child || result.pending_since_ms > 0 {
                SessionStatus::Executing
            } else if result.model_generating {
                SessionStatus::Thinking
            } else {
                SessionStatus::Waiting
            }
        };

        let current_tasks = if !result.current_task.is_empty() {
            vec![result.current_task]
        } else if !pid_alive {
            vec!["finished".to_string()]
        } else if matches!(status, SessionStatus::Waiting) {
            vec!["waiting for input".to_string()]
        } else {
            vec!["thinking...".to_string()]
        };

        let context_window = if result.context_window > 0 {
            result.context_window
        } else {
            // Kimi's default coding model is 256k.
            262_144
        };
        let context_percent = if context_window > 0 && result.last_context_tokens > 0 {
            (result.last_context_tokens as f64 / context_window as f64) * 100.0
        } else {
            0.0
        };

        let started_at = if result.started_at > 0 {
            result.started_at
        } else {
            // Fall back to the parsed file's mtime when no TurnBegin has
            // landed yet (brand-new session that hasn't received its
            // first prompt).
            fs::metadata(path)
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0)
        };

        let mut children = Vec::new();
        let mut stack: Vec<u32> = children_map.get(&pid).cloned().unwrap_or_default();
        let mut visited = std::collections::HashSet::new();
        while let Some(cpid) = stack.pop() {
            if !visited.insert(cpid) {
                continue;
            }
            if let Some(cproc) = process_info.get(&cpid) {
                let port = ports.get(&cpid).and_then(|v| v.first().copied());
                children.push(ChildProcess {
                    pid: cpid,
                    command: cproc.command.clone(),
                    mem_kb: cproc.rss_kb,
                    port,
                });
            }
            if let Some(grandchildren) = children_map.get(&cpid) {
                stack.extend(grandchildren);
            }
        }

        let model = if result.model.is_empty() {
            // The new context.jsonl format does not record the model, and
            // a fresh wire.jsonl session can also lack it before the first
            // StatusUpdate. Read `~/.kimi/config.toml`'s `default_model`
            // for the user-configured value, then fall back to the
            // canonical coding-model name.
            self.read_default_model()
                .unwrap_or_else(|| "kimi-for-coding".to_string())
        } else {
            result.model
        };

        Some(AgentSession {
            agent_cli: "kimi",
            pid,
            session_id,
            cwd,
            project_name,
            started_at,
            status,
            model,
            effort: String::new(),
            context_percent,
            total_input_tokens: result.total_input,
            total_output_tokens: result.total_output,
            total_cache_read: result.total_cache_read,
            total_cache_create: result.total_cache_create,
            turn_count: result.turn_count,
            current_tasks,
            mem_mb,
            version: String::new(),
            git_branch: String::new(),
            git_added: 0,
            git_modified: 0,
            token_history: result.token_history,
            context_history: vec![],
            compaction_count: 0,
            context_window,
            subagents: vec![],
            mem_file_count: 0,
            mem_line_count: 0,
            children,
            initial_prompt: result.initial_prompt,
            first_assistant_text: String::new(),
            tool_calls: result.tool_calls,
            pending_since_ms: result.pending_since_ms,
            thinking_since_ms: result.thinking_since_ms,
            file_accesses: vec![],
        })
    }

    /// Read the configured default model name from `config.toml`. Lightweight
    /// parse — only the top-level `default_model = "..."` line. Used as a
    /// fallback when neither wire.jsonl nor context.jsonl has reported a
    /// model yet (the new "Kimi Code" context.jsonl format never does).
    fn read_default_model(&self) -> Option<String> {
        let content = fs::read_to_string(self.config_root.join("config.toml")).ok()?;
        for line in content.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("default_model") {
                let rest = rest.trim_start();
                let rest = rest.strip_prefix('=')?.trim();
                let val = rest.trim_matches('"').trim_matches('\'');
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
        None
    }

    fn find_kimi_pids(process_info: &HashMap<u32, ProcInfo>) -> Vec<u32> {
        let mut pids = Vec::new();
        for (pid, info) in process_info {
            if cmd_is_kimi(&info.command) {
                pids.push(*pid);
            }
        }
        pids
    }
}

/// True if `cmd` looks like a Moonshot Kimi-CLI process.
///
/// Two layouts are accepted:
///
/// - Basename `kimi` in the first two argv tokens — covers the original
///   launcher script invocation (`/usr/local/bin/kimi ...`).
/// - Proctitle `Kimi Code` — the current "Kimi Code" build calls
///   `setproctitle("Kimi Code")` from Python, which on macOS replaces
///   the visible argv with that literal string (with trailing padding).
///   We match it as a prefix so an optional suffix (e.g. `Kimi Code (workspace)`)
///   still resolves; we deliberately do NOT case-fold the `kimi` basename
///   check to avoid colliding with unrelated tools.
fn cmd_is_kimi(cmd: &str) -> bool {
    if process::cmd_has_binary(cmd, "kimi") {
        return true;
    }
    let trimmed = cmd.trim_start();
    if let Some(rest) = trimmed.strip_prefix("Kimi Code") {
        return rest.is_empty()
            || rest.starts_with(' ')
            || rest.starts_with('\t')
            || rest.starts_with('\0');
    }
    false
}

impl super::AgentCollector for KimiCollector {
    fn collect(&mut self, shared: &super::SharedProcessData) -> Vec<AgentSession> {
        self.collect_sessions(shared)
    }
}

fn md5_hex(bytes: &[u8]) -> String {
    format!("{:x}", md5::compute(bytes))
}

/// Pick the `<session-uuid>/` subdirectory with the latest mtime under a
/// workdir-hash directory. mtime is updated whenever the session file is
/// written.
fn newest_session_dir(workdir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(workdir).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        // Use wire.jsonl/context.jsonl mtime when present (the files we
        // actually read), not the directory mtime which can be ahead
        // because of state.json rewrites for empty sessions. Newer
        // "Kimi Code" sessions only have context.jsonl.
        let wire = path.join("wire.jsonl");
        let context = path.join("context.jsonl");
        let mtime_source = if wire.exists() {
            wire
        } else if context.exists() {
            context
        } else {
            path.clone()
        };
        let mtime = fs::metadata(&mtime_source)
            .ok()
            .and_then(|m| m.modified().ok())
            .unwrap_or(std::time::UNIX_EPOCH);
        match &best {
            Some((b_mtime, _)) if *b_mtime >= mtime => {}
            _ => best = Some((mtime, path)),
        }
    }
    best.map(|(_, p)| p)
}

/// Which on-disk format a Kimi session is being read from. The original
/// Kimi-CLI writes `wire.jsonl` (typed event stream); the current "Kimi
/// Code" build only writes `context.jsonl` (chat-message format).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KimiFileFormat {
    Wire,
    Context,
}

struct KimiWireResult {
    started_at: u64,
    model: String,
    context_window: u64,
    turn_count: u32,
    current_task: String,
    /// True iff a TurnBegin has not yet been closed by a TurnEnd.
    model_generating: bool,
    initial_prompt: String,
    total_input: u64,
    total_output: u64,
    total_cache_read: u64,
    total_cache_create: u64,
    last_context_tokens: u64,
    token_history: Vec<u64>,
    tool_calls: Vec<ToolCall>,
    pending_since_ms: u64,
    thinking_since_ms: u64,
}

fn ts_to_ms(ts: f64) -> u64 {
    if ts <= 0.0 {
        0
    } else {
        (ts * 1000.0) as u64
    }
}

fn sanitize_arg(s: &str) -> String {
    let redacted = super::redact_secrets(s);
    redacted.chars().take(120).collect()
}

/// Pull a short representative arg from a Kimi tool-call arguments JSON
/// string. Same priority order as Codex: file path, then command, then
/// the first scalar.
fn tool_arg_from_arguments(arguments: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(arguments) else {
        return String::new();
    };
    for key in ["file_path", "absolute_path", "path"] {
        if let Some(s) = value[key].as_str() {
            let short = process::last_path_segment(s).unwrap_or(s);
            return sanitize_arg(short);
        }
    }
    for key in ["command", "cmd", "pattern", "query", "prompt", "url"] {
        if let Some(s) = value[key].as_str() {
            return sanitize_arg(s);
        }
    }
    if let Some(obj) = value.as_object() {
        for v in obj.values() {
            if let Some(s) = v.as_str() {
                return sanitize_arg(s);
            }
        }
    }
    String::new()
}

fn parse_kimi_wire(path: &Path) -> Option<KimiWireResult> {
    let file = fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);

    let mut result = KimiWireResult {
        started_at: 0,
        model: String::new(),
        context_window: 0,
        turn_count: 0,
        current_task: String::new(),
        model_generating: false,
        initial_prompt: String::new(),
        total_input: 0,
        total_output: 0,
        total_cache_read: 0,
        total_cache_create: 0,
        last_context_tokens: 0,
        token_history: Vec::new(),
        tool_calls: Vec::new(),
        pending_since_ms: 0,
        thinking_since_ms: 0,
    };

    const MAX_LINE_BYTES: usize = 10 * 1024 * 1024;
    const MAX_TOOL_CALLS: usize = 500;
    let mut line_buf = String::new();
    // call_id → (start_ms, tool_calls index). Start time comes from the
    // ToolCall event; the matching ToolResult closes the duration.
    let mut call_starts: HashMap<String, u64> = HashMap::new();
    let mut call_indices: HashMap<String, usize> = HashMap::new();

    loop {
        line_buf.clear();
        match reader
            .by_ref()
            .take(MAX_LINE_BYTES as u64 + 1)
            .read_line(&mut line_buf)
        {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        if line_buf.len() > MAX_LINE_BYTES && !line_buf.ends_with('\n') {
            break;
        }
        let line = line_buf.trim();
        if line.is_empty() {
            continue;
        }
        let val: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };

        // First line: {type:"metadata", protocol_version}.
        if val["type"].as_str() == Some("metadata") {
            continue;
        }

        let ts_ms = val["timestamp"].as_f64().map(ts_to_ms).unwrap_or(0);
        let msg = &val["message"];
        let event_type = msg["type"].as_str().unwrap_or("");
        let payload = &msg["payload"];

        match event_type {
            "TurnBegin" => {
                if result.started_at == 0 {
                    result.started_at = ts_ms;
                }
                result.model_generating = true;
                result.thinking_since_ms = ts_ms;
                if result.initial_prompt.is_empty() {
                    if let Some(arr) = payload["user_input"].as_array() {
                        if let Some(text) = arr.iter().find_map(|p| p["text"].as_str()) {
                            let truncated: String = text.chars().take(120).collect();
                            result.initial_prompt = super::redact_secrets(&truncated);
                        }
                    }
                }
            }
            "TurnEnd" => {
                result.turn_count += 1;
                result.model_generating = false;
                result.thinking_since_ms = 0;
            }
            "ToolCall" => {
                let name = payload["function"]["name"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let arguments = payload["function"]["arguments"].as_str().unwrap_or("");
                let arg = tool_arg_from_arguments(arguments);
                let task = if arg.is_empty() {
                    name.clone()
                } else {
                    format!("{} {}", name, arg)
                };
                result.current_task = task;
                // Once a tool is in flight, the model is no longer generating.
                result.model_generating = false;
                result.thinking_since_ms = 0;
                if let Some(call_id) = payload["id"].as_str() {
                    call_starts.insert(call_id.to_string(), ts_ms);
                    if result.tool_calls.len() < MAX_TOOL_CALLS {
                        let idx = result.tool_calls.len();
                        result.tool_calls.push(ToolCall {
                            name,
                            arg,
                            duration_ms: 0,
                        });
                        call_indices.insert(call_id.to_string(), idx);
                    }
                }
            }
            "ToolResult" => {
                if let Some(call_id) = payload["tool_call_id"].as_str() {
                    if let Some(start_ms) = call_starts.remove(call_id) {
                        if let Some(idx) = call_indices.get(call_id).copied() {
                            if let Some(tc) = result.tool_calls.get_mut(idx) {
                                tc.duration_ms = ts_ms.saturating_sub(start_ms);
                            }
                        }
                    }
                    // After a tool completes, the model resumes generating
                    // until the next ContentPart or TurnEnd.
                    result.model_generating = true;
                    result.thinking_since_ms = ts_ms;
                }
            }
            "StatusUpdate" => {
                let token_usage = &payload["token_usage"];
                if token_usage.is_object() {
                    let inp = token_usage["input_other"].as_u64().unwrap_or(0);
                    let out = token_usage["output"].as_u64().unwrap_or(0);
                    let cache_read = token_usage["input_cache_read"].as_u64().unwrap_or(0);
                    let cache_create =
                        token_usage["input_cache_creation"].as_u64().unwrap_or(0);
                    // Kimi's StatusUpdate is per-step rather than session-
                    // cumulative, so accumulate across status updates.
                    result.total_input = result.total_input.saturating_add(inp);
                    result.total_output = result.total_output.saturating_add(out);
                    result.total_cache_read = result.total_cache_read.saturating_add(cache_read);
                    result.total_cache_create =
                        result.total_cache_create.saturating_add(cache_create);
                    let step_total = inp + out + cache_read + cache_create;
                    if result.token_history.len() < 10_000 {
                        result.token_history.push(step_total);
                    }
                }
                if let Some(ctx_tokens) = payload["context_tokens"].as_u64() {
                    result.last_context_tokens = ctx_tokens;
                }
                if let Some(max_ctx) = payload["max_context_tokens"].as_u64() {
                    result.context_window = max_ctx;
                }
            }
            _ => {}
        }
    }

    result.pending_since_ms = call_starts.values().copied().min().unwrap_or(0);
    if !result.model_generating {
        result.thinking_since_ms = 0;
    }
    Some(result)
}

/// Parse the `context.jsonl` format used by the current "Kimi Code" build.
///
/// Schema (one JSON object per line):
/// - `{role:"_system_prompt", content:"..."}` — first line.
/// - `{role:"_checkpoint", id:N}` — turn boundary marker.
/// - `{role:"_usage", token_count:N}` — cumulative context size.
/// - `{role:"user", content:"..."}` — user prompt.
/// - `{role:"assistant", content:[{type,...}], tool_calls:[{id,function:{name,arguments}}]}`
///   — model reply (think/text content), with optional tool calls.
/// - `{role:"tool", content:[...], tool_call_id:"..."}` — tool result.
///
/// Differences from wire.jsonl that flow through to the dashboard:
/// - No timestamps anywhere, so duration_ms / pending_since_ms /
///   thinking_since_ms are all 0.
/// - No model name, no max_context_tokens; caller fills these in via
///   `read_default_model` and the 256k default.
/// - `_usage.token_count` is a single cumulative number with no
///   input/output/cache split. We surface it as `last_context_tokens`
///   and as `total_input` so the panel's "Tok:" total isn't always 0,
///   leaving output/cache at 0 to be honest about the missing breakdown.
fn parse_kimi_context(path: &Path) -> Option<KimiWireResult> {
    let file = fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);

    let mut result = KimiWireResult {
        started_at: 0,
        model: String::new(),
        context_window: 0,
        turn_count: 0,
        current_task: String::new(),
        model_generating: false,
        initial_prompt: String::new(),
        total_input: 0,
        total_output: 0,
        total_cache_read: 0,
        total_cache_create: 0,
        last_context_tokens: 0,
        token_history: Vec::new(),
        tool_calls: Vec::new(),
        pending_since_ms: 0,
        thinking_since_ms: 0,
    };

    const MAX_LINE_BYTES: usize = 10 * 1024 * 1024;
    const MAX_TOOL_CALLS: usize = 500;
    let mut line_buf = String::new();
    // Track the role of the most recent message so we can derive
    // `model_generating`: a trailing `user` (with no following assistant)
    // means the model is mid-reply.
    let mut last_role = String::new();

    loop {
        line_buf.clear();
        match reader
            .by_ref()
            .take(MAX_LINE_BYTES as u64 + 1)
            .read_line(&mut line_buf)
        {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        if line_buf.len() > MAX_LINE_BYTES && !line_buf.ends_with('\n') {
            break;
        }
        let line = line_buf.trim();
        if line.is_empty() {
            continue;
        }
        let val: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let role = val["role"].as_str().unwrap_or("");
        match role {
            "user" => {
                if result.initial_prompt.is_empty() {
                    if let Some(text) = val["content"].as_str() {
                        let truncated: String = text.chars().take(120).collect();
                        result.initial_prompt = super::redact_secrets(&truncated);
                    }
                }
                last_role = role.to_string();
            }
            "assistant" => {
                if let Some(calls) = val["tool_calls"].as_array() {
                    for call in calls {
                        let name = call["function"]["name"]
                            .as_str()
                            .unwrap_or("")
                            .to_string();
                        if name.is_empty() {
                            continue;
                        }
                        let arguments = call["function"]["arguments"].as_str().unwrap_or("");
                        let arg = tool_arg_from_arguments(arguments);
                        let task = if arg.is_empty() {
                            name.clone()
                        } else {
                            format!("{} {}", name, arg)
                        };
                        result.current_task = task;
                        if result.tool_calls.len() < MAX_TOOL_CALLS {
                            result.tool_calls.push(ToolCall {
                                name,
                                arg,
                                duration_ms: 0,
                            });
                        }
                    }
                }
                last_role = role.to_string();
            }
            "tool" => {
                last_role = role.to_string();
            }
            "_checkpoint" => {
                // A checkpoint is written at each turn boundary — the count
                // is one ahead of the last completed turn, so we track raw
                // checkpoint count and let the caller treat it as turn_count.
                result.turn_count = result.turn_count.saturating_add(1);
            }
            "_usage" => {
                if let Some(tokens) = val["token_count"].as_u64() {
                    if tokens >= result.last_context_tokens {
                        result.last_context_tokens = tokens;
                    }
                    if result.token_history.len() < 10_000 {
                        result.token_history.push(tokens);
                    }
                }
            }
            _ => {}
        }
    }

    // No timestamps in this format, so use the file's mtime as the
    // session start time. It will be the time of the most-recent write,
    // not the actual start, but it's the best signal available.
    if let Ok(meta) = fs::metadata(path) {
        if let Ok(modified) = meta.modified() {
            if let Ok(d) = modified.duration_since(std::time::UNIX_EPOCH) {
                result.started_at = d.as_millis() as u64;
            }
        }
    }

    // Surface the cumulative usage as total_input so the "Tok:" column
    // is non-zero. Output/cache stay at 0 — this format does not split
    // them out, and faking a split would be misleading.
    result.total_input = result.last_context_tokens;

    // If the trailing role is `user` (or `tool` mid-toolchain), the
    // model is generating its next reply. After an `assistant` line,
    // it's idle.
    result.model_generating = matches!(last_role.as_str(), "user" | "tool");

    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_lines(file: &mut tempfile::NamedTempFile, lines: &[&str]) {
        for line in lines {
            writeln!(file, "{}", line).unwrap();
        }
        file.flush().unwrap();
    }

    #[test]
    fn cmd_is_kimi_matches_legacy_kimi_basename() {
        assert!(cmd_is_kimi("/usr/local/bin/kimi --resume"));
        assert!(cmd_is_kimi("kimi"));
    }

    #[test]
    fn cmd_is_kimi_matches_kimi_code_proctitle() {
        // Current "Kimi Code" build sets its proctitle via Python's
        // setproctitle. macOS ps shows it with trailing padding spaces;
        // a Linux /proc/cmdline read would show NUL padding instead.
        assert!(cmd_is_kimi("Kimi Code"));
        assert!(cmd_is_kimi("Kimi Code  "));
        assert!(cmd_is_kimi("Kimi Code\0\0"));
        assert!(cmd_is_kimi("Kimi Code (workspace)"));
        // `Kimi` alone or with a different second word is not Kimi-CLI.
        assert!(!cmd_is_kimi("Kimi"));
        assert!(!cmd_is_kimi("Kimify"));
        assert!(!cmd_is_kimi("KimiCode"));
    }

    #[test]
    fn md5_matches_kimi_workdir_naming() {
        // Kimi names sessions/<dir> after literal md5(cwd) — verified
        // against a real install.
        assert_eq!(md5_hex(b"/Users/hsuan"), "1bed89d11f51e5bc24deae889113db5a");
    }

    #[test]
    fn parses_turn_begin_and_initial_prompt() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"type":"metadata","protocol_version":"1.9"}"#,
                r#"{"timestamp":1776718257.48303,"message":{"type":"TurnBegin","payload":{"user_input":[{"type":"text","text":"hello world"}]}}}"#,
            ],
        );
        let r = parse_kimi_wire(f.path()).unwrap();
        assert!(r.model_generating);
        assert!(r.started_at > 0);
        assert_eq!(r.initial_prompt, "hello world");
    }

    #[test]
    fn status_update_accumulates_tokens() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"type":"metadata","protocol_version":"1.9"}"#,
                r#"{"timestamp":1776718257.48303,"message":{"type":"TurnBegin","payload":{"user_input":[{"text":"x"}]}}}"#,
                r#"{"timestamp":1776718263.49,"message":{"type":"StatusUpdate","payload":{"context_usage":0.05,"context_tokens":12079,"max_context_tokens":262144,"token_usage":{"input_other":2863,"output":320,"input_cache_read":9216,"input_cache_creation":0}}}}"#,
                r#"{"timestamp":1776718265.0,"message":{"type":"StatusUpdate","payload":{"context_tokens":13000,"max_context_tokens":262144,"token_usage":{"input_other":100,"output":50,"input_cache_read":0,"input_cache_creation":200}}}}"#,
            ],
        );
        let r = parse_kimi_wire(f.path()).unwrap();
        assert_eq!(r.total_input, 2963);
        assert_eq!(r.total_output, 370);
        assert_eq!(r.total_cache_read, 9216);
        assert_eq!(r.total_cache_create, 200);
        assert_eq!(r.last_context_tokens, 13000);
        assert_eq!(r.context_window, 262_144);
        assert_eq!(r.token_history.len(), 2);
    }

    #[test]
    fn turn_end_increments_turn_and_clears_generating() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"type":"metadata","protocol_version":"1.9"}"#,
                r#"{"timestamp":1776718257.48,"message":{"type":"TurnBegin","payload":{"user_input":[{"text":"hi"}]}}}"#,
                r#"{"timestamp":1776718263.5,"message":{"type":"TurnEnd","payload":{}}}"#,
                r#"{"timestamp":1776754531.7,"message":{"type":"TurnBegin","payload":{"user_input":[{"text":"again"}]}}}"#,
                r#"{"timestamp":1776754534.3,"message":{"type":"TurnEnd","payload":{}}}"#,
            ],
        );
        let r = parse_kimi_wire(f.path()).unwrap();
        assert_eq!(r.turn_count, 2);
        assert!(!r.model_generating);
        // Initial prompt locked to the first turn.
        assert_eq!(r.initial_prompt, "hi");
    }

    #[test]
    fn tool_call_then_result_records_duration() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"type":"metadata","protocol_version":"1.9"}"#,
                r#"{"timestamp":1776718257.0,"message":{"type":"TurnBegin","payload":{"user_input":[{"text":"go"}]}}}"#,
                r#"{"timestamp":1776718260.0,"message":{"type":"ToolCall","payload":{"type":"function","id":"call_1","function":{"name":"Shell","arguments":"{\"command\":\"cargo test\"}"}}}}"#,
                r#"{"timestamp":1776718265.0,"message":{"type":"ToolResult","payload":{"tool_call_id":"call_1","return_value":"ok"}}}"#,
            ],
        );
        let r = parse_kimi_wire(f.path()).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].name, "Shell");
        assert_eq!(r.tool_calls[0].arg, "cargo test");
        assert_eq!(r.tool_calls[0].duration_ms, 5_000);
        assert_eq!(r.current_task, "Shell cargo test");
        // Tool finished, no other event followed: the model is generating
        // again until TurnEnd.
        assert!(r.model_generating);
        assert_eq!(r.pending_since_ms, 0);
    }

    #[test]
    fn pending_tool_marks_pending_since_ms() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"type":"metadata","protocol_version":"1.9"}"#,
                r#"{"timestamp":1776718257.0,"message":{"type":"TurnBegin","payload":{"user_input":[{"text":"go"}]}}}"#,
                r#"{"timestamp":1776718260.0,"message":{"type":"ToolCall","payload":{"type":"function","id":"call_1","function":{"name":"Shell","arguments":"{\"command\":\"sleep 100\"}"}}}}"#,
            ],
        );
        let r = parse_kimi_wire(f.path()).unwrap();
        assert!(r.pending_since_ms > 0);
        assert!(!r.model_generating); // tool in flight, not generating
    }

    #[test]
    fn malformed_lines_skipped() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"type":"metadata","protocol_version":"1.9"}"#,
                "NOT JSON",
                r#"{"timestamp":1776718257.0,"message":{"type":"TurnBegin","payload":{"user_input":[{"text":"x"}]}}}"#,
            ],
        );
        let r = parse_kimi_wire(f.path()).unwrap();
        assert!(r.model_generating);
    }

    #[test]
    fn newest_session_dir_picks_subdir_with_wire_jsonl() {
        let tmp = tempfile::tempdir().unwrap();
        let a = tmp.path().join("a-uuid");
        let b = tmp.path().join("b-uuid");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        // Only `b` has a wire.jsonl — but `newest_session_dir` should still
        // return one of them (it does not filter on wire.jsonl presence).
        fs::write(b.join("wire.jsonl"), "{}").unwrap();
        let pick = newest_session_dir(tmp.path()).unwrap();
        assert!(pick == a || pick == b);
    }

    #[test]
    fn newest_session_dir_returns_none_for_missing() {
        let tmp = tempfile::tempdir().unwrap();
        // workdir hash that doesn't exist
        let missing = tmp.path().join("doesnt-exist");
        assert!(newest_session_dir(&missing).is_none());
    }

    #[test]
    fn parses_context_jsonl_basic_session() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"role":"_system_prompt","content":"You are Kimi Code CLI..."}"#,
                r#"{"role":"_checkpoint","id":0}"#,
                r#"{"role":"user","content":"recover session"}"#,
                r#"{"role":"_usage","token_count":11575}"#,
                r#"{"role":"assistant","content":[{"type":"think","think":"..."}],"tool_calls":[{"type":"function","id":"tool_a","function":{"name":"Shell","arguments":"{\"command\":\"ls -la\"}"}}]}"#,
                r#"{"role":"tool","content":[{"type":"text","text":"ok"}],"tool_call_id":"tool_a"}"#,
                r#"{"role":"_usage","token_count":11799}"#,
                r#"{"role":"assistant","content":[{"type":"text","text":"done"}],"tool_calls":[]}"#,
            ],
        );
        let r = parse_kimi_context(f.path()).unwrap();
        assert_eq!(r.initial_prompt, "recover session");
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].name, "Shell");
        assert_eq!(r.tool_calls[0].arg, "ls -la");
        assert_eq!(r.current_task, "Shell ls -la");
        assert_eq!(r.last_context_tokens, 11799);
        assert_eq!(r.total_input, 11799);
        assert_eq!(r.token_history, vec![11575, 11799]);
        assert_eq!(r.turn_count, 1); // one _checkpoint
        // Trailing assistant → not generating.
        assert!(!r.model_generating);
        // No timestamps in this format.
        assert_eq!(r.pending_since_ms, 0);
        assert_eq!(r.thinking_since_ms, 0);
    }

    #[test]
    fn context_jsonl_trailing_user_marks_generating() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"role":"_system_prompt","content":"..."}"#,
                r#"{"role":"user","content":"hi"}"#,
            ],
        );
        let r = parse_kimi_context(f.path()).unwrap();
        assert!(r.model_generating);
    }

    #[test]
    fn context_jsonl_starts_at_uses_mtime() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[r#"{"role":"_system_prompt","content":"..."}"#],
        );
        let r = parse_kimi_context(f.path()).unwrap();
        // mtime is non-zero on any reasonable filesystem.
        assert!(r.started_at > 0);
    }

    #[test]
    fn context_jsonl_skips_malformed_lines() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                r#"{"role":"_system_prompt","content":"..."}"#,
                "NOT JSON",
                r#"{"role":"user","content":"x"}"#,
            ],
        );
        let r = parse_kimi_context(f.path()).unwrap();
        assert_eq!(r.initial_prompt, "x");
    }

    #[test]
    fn read_default_model_parses_quoted_value() {
        let tmp = tempfile::tempdir().unwrap();
        let kimi_root = tmp.path().to_path_buf();
        fs::write(
            kimi_root.join("config.toml"),
            "default_model = \"kimi-code/kimi-for-coding\"\n",
        )
        .unwrap();
        let collector = KimiCollector {
            sessions_root: kimi_root.join("sessions"),
            config_root: kimi_root,
        };
        assert_eq!(
            collector.read_default_model().as_deref(),
            Some("kimi-code/kimi-for-coding")
        );
    }
}
