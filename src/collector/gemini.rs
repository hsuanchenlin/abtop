use super::process::{self, ProcInfo};
use crate::model::{AgentSession, ChildProcess, SessionStatus, ToolCall};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// Collector for Google Gemini CLI sessions.
///
/// Discovery strategy:
/// 1. `ps` to find running `gemini` processes (the cmdline contains
///    `node ... /gemini`, so `cmd_has_binary` matches the basename token).
/// 2. Resolve each PID's cwd (Gemini does NOT hold the session JSONL open
///    between writes — it reopens for every line — so `lsof` cannot map PID
///    → JSONL the way it does for Codex).
/// 3. Reverse-look up cwd in `~/.gemini/projects.json` to get the project's
///    short name.
/// 4. Open the most-recently-modified `~/.gemini/tmp/<short>/chats/session-*.jsonl`
///    for that project — that is the active session.
///
/// Session JSONL format (one event per line):
/// - First line: `{sessionId, projectHash, startTime, lastUpdated, kind}`
/// - `{$set: {...}}`: meta updates (skipped)
/// - `{type:"info", ...}`: status messages
/// - `{type:"user", content:[{text}], displayContent}`: user prompts
/// - `{type:"gemini", content, thoughts:[], tokens:{input,output,cached,thoughts,tool,total}, model, toolCalls:[]}`:
///   assistant turns; `tokens` is a per-turn cumulative snapshot for the
///   current request, not a true running total.
pub struct GeminiCollector {
    config_dir: PathBuf,
}

impl GeminiCollector {
    pub fn new() -> Self {
        let home = dirs::home_dir().unwrap_or_default();
        Self {
            config_dir: home.join(".gemini"),
        }
    }

    fn collect_sessions(&self, shared: &super::SharedProcessData) -> Vec<AgentSession> {
        if !self.config_dir.exists() {
            return vec![];
        }

        let pids = Self::find_gemini_pids(&shared.process_info);
        if pids.is_empty() {
            return vec![];
        }

        let cwds = process::get_pid_cwds(&pids);
        let projects = read_projects_map(&self.config_dir.join("projects.json"));

        let mut sessions = Vec::new();
        let mut seen_chat_paths = std::collections::HashSet::new();

        for pid in pids {
            let Some(cwd) = cwds.get(&pid) else { continue };
            let cwd_str = cwd.to_string_lossy().to_string();
            // Find this project's short name. If unmapped (gemini hasn't
            // written projects.json yet for a brand-new directory), skip —
            // we have no way to find its chats dir.
            let Some(short) = projects.get(&cwd_str) else {
                continue;
            };
            let chats_dir = self.config_dir.join("tmp").join(short).join("chats");
            let Some(chat_path) = newest_jsonl(&chats_dir) else {
                continue;
            };
            // If two gemini PIDs share a cwd they will both pick the same
            // newest chat file — show only one row, mirroring Claude's
            // multi-PID-per-cwd behavior described in AGENTS.md.
            if !seen_chat_paths.insert(chat_path.clone()) {
                continue;
            }
            if let Some(session) = self.load_session(
                pid,
                cwd_str.clone(),
                &chat_path,
                &chats_dir,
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
        chat_path: &Path,
        chats_dir: &Path,
        process_info: &HashMap<u32, ProcInfo>,
        children_map: &HashMap<u32, Vec<u32>>,
        ports: &HashMap<u32, Vec<u16>>,
    ) -> Option<AgentSession> {
        let mut result = parse_gemini_jsonl(chat_path)?;

        // The active session's first `gemini` event is the only place the
        // model name appears in a jsonl. Until the user sends their first
        // prompt that line doesn't exist, so a brand-new session would
        // otherwise show "-" indefinitely. Fall back to the most recent
        // model recorded in any other session file in the same chats dir,
        // and finally to the current Gemini CLI default.
        if result.model == "-" || result.model.is_empty() {
            if let Some(m) = fallback_model_from_chats_dir(chats_dir, chat_path) {
                result.model = m;
            } else {
                result.model = DEFAULT_GEMINI_MODEL.to_string();
            }
        }

        let proc = process_info.get(&pid);
        let mem_mb = proc.map(|p| p.rss_kb / 1024).unwrap_or(0);
        let pid_alive = proc.is_some();

        let project_name = process::last_path_segment(&cwd).unwrap_or("?").to_string();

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
            // Gemini 2.5/3 models all expose a 1M-token window. Use that as
            // the default when the file hasn't reported a value yet.
            1_000_000
        };
        let context_percent = if context_window > 0 && result.last_context_tokens > 0 {
            (result.last_context_tokens as f64 / context_window as f64) * 100.0
        } else {
            0.0
        };

        // Recursive descendant walk — same shape as Codex.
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

        Some(AgentSession {
            agent_cli: "gemini",
            pid,
            session_id: result.session_id,
            cwd,
            project_name,
            started_at: result.started_at,
            status,
            model: result.model,
            effort: String::new(),
            context_percent,
            total_input_tokens: result.total_input,
            total_output_tokens: result.total_output,
            total_cache_read: result.total_cache_read,
            total_cache_create: 0,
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

    fn find_gemini_pids(process_info: &HashMap<u32, ProcInfo>) -> Vec<u32> {
        let mut pids = Vec::new();
        for (pid, info) in process_info {
            // Gemini is launched as `node ... /gemini` (npm global install).
            // `cmd_has_binary` checks the first two argv tokens, so it
            // matches both the wrapper (`node /opt/homebrew/bin/gemini`) and
            // the resolved interpreter form. The wrapper and its child can
            // both match — we dedupe later by chat-file path.
            if process::cmd_has_binary(&info.command, "gemini") {
                pids.push(*pid);
            }
        }
        pids
    }
}

impl super::AgentCollector for GeminiCollector {
    fn collect(&mut self, shared: &super::SharedProcessData) -> Vec<AgentSession> {
        self.collect_sessions(shared)
    }
}

fn read_projects_map(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(content) = fs::read_to_string(path) else {
        return map;
    };
    let Ok(val): Result<Value, _> = serde_json::from_str(&content) else {
        return map;
    };
    let Some(projects) = val["projects"].as_object() else {
        return map;
    };
    for (cwd, short) in projects {
        if let Some(short_str) = short.as_str() {
            map.insert(cwd.clone(), short_str.to_string());
        }
    }
    map
}

/// Default model name used by Gemini CLI 0.40.x when nothing else is
/// known. Verified against the bundled string
/// `DEFAULT_GEMINI_MODEL = "gemini-2.5-pro"`. Wrong if the user has
/// switched models with `/model`, but that selection is also not
/// recorded on disk anywhere — so this is the best guess we can make
/// before the first turn lands.
const DEFAULT_GEMINI_MODEL: &str = "gemini-2.5-pro";

/// Scan files in `chats_dir` (newest first, excluding `exclude`) for the
/// most recent `"model":"..."` value. Used as a fallback when the active
/// session jsonl has no `gemini` event yet.
///
/// Reads only the head of each file (up to `HEAD_BYTES`) — Gemini's
/// legacy single-object `.json` format puts the first gemini turn near
/// the start, and new-format `.jsonl` files only get large after many
/// turns (each of which still includes a model field), so a bounded
/// read is sufficient and avoids loading multi-MB legacy files.
fn fallback_model_from_chats_dir(chats_dir: &Path, exclude: &Path) -> Option<String> {
    const HEAD_BYTES: u64 = 64 * 1024;
    const MAX_FILES: usize = 8;

    let entries = fs::read_dir(chats_dir).ok()?;
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if path == exclude {
                return None;
            }
            let ext = path.extension().and_then(|x| x.to_str())?;
            if ext != "jsonl" && ext != "json" {
                return None;
            }
            let mtime = e.metadata().ok()?.modified().ok()?;
            Some((mtime, path))
        })
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0));

    for (_, path) in candidates.into_iter().take(MAX_FILES) {
        let Ok(file) = fs::File::open(&path) else {
            continue;
        };
        let mut head = Vec::with_capacity(HEAD_BYTES as usize);
        if file.take(HEAD_BYTES).read_to_end(&mut head).is_err() {
            continue;
        }
        let head_str = String::from_utf8_lossy(&head);
        if let Some(m) = extract_last_model_field(&head_str) {
            return Some(m);
        }
    }
    None
}

/// Substring search for `"model":"..."` returning the last value found.
/// Handles both jsonl event lines and the legacy single-object format —
/// no JSON parsing required, which keeps the scan cheap.
fn extract_last_model_field(text: &str) -> Option<String> {
    const KEY: &str = "\"model\":";
    let mut last: Option<String> = None;
    let mut idx = 0;
    while idx < text.len() {
        let Some(rel) = text[idx..].find(KEY) else { break };
        let after_key = idx + rel + KEY.len();
        let bytes = text.as_bytes();
        let mut p = after_key;
        while p < bytes.len() && matches!(bytes[p], b' ' | b'\t' | b'\n' | b'\r') {
            p += 1;
        }
        if p >= bytes.len() || bytes[p] != b'"' {
            idx = after_key;
            continue;
        }
        p += 1;
        let Some(rel_end) = text[p..].find('"') else { break };
        let end = p + rel_end;
        let model = &text[p..end];
        if !model.is_empty() && model.len() <= 64 {
            last = Some(model.to_string());
        }
        idx = end + 1;
    }
    last
}

/// Pick the most-recently-modified `session-*.jsonl` in `chats_dir`.
/// Gemini creates one file per `gemini` launch and writes append-only.
fn newest_jsonl(chats_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(chats_dir).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let mtime = entry
            .metadata()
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

struct GeminiJSONLResult {
    session_id: String,
    started_at: u64,
    model: String,
    context_window: u64,
    turn_count: u32,
    current_task: String,
    /// True iff the latest event is a `user` line not yet followed by a
    /// `gemini` line — i.e. the model is generating. Mirrors
    /// `model_generating` in Codex.
    model_generating: bool,
    initial_prompt: String,
    /// Cumulative tokens reported by the latest `gemini` line. Gemini
    /// writes `tokens.total` per request as a request-level cumulative,
    /// not a true session lifetime sum, but it's the closest proxy we
    /// have without re-summing every turn.
    total_input: u64,
    total_output: u64,
    total_cache_read: u64,
    last_context_tokens: u64,
    token_history: Vec<u64>,
    tool_calls: Vec<ToolCall>,
    pending_since_ms: u64,
    thinking_since_ms: u64,
}

fn rfc3339_ms(s: &str) -> Option<u64> {
    let dt = chrono::DateTime::parse_from_rfc3339(s).ok()?;
    u64::try_from(dt.timestamp_millis()).ok()
}

fn sanitize_arg(s: &str) -> String {
    let redacted = super::redact_secrets(s);
    redacted.chars().take(120).collect()
}

/// Pull a short representative arg from a Gemini tool-call args object.
/// Prefers file-path-like fields, then commands, then the first scalar.
fn tool_arg_from_value(args: &Value) -> String {
    for key in ["file_path", "absolute_path", "path"] {
        if let Some(s) = args[key].as_str() {
            let short = process::last_path_segment(s).unwrap_or(s);
            return sanitize_arg(short);
        }
    }
    for key in ["command", "cmd", "pattern", "query", "prompt", "url"] {
        if let Some(s) = args[key].as_str() {
            return sanitize_arg(s);
        }
    }
    if let Some(obj) = args.as_object() {
        for v in obj.values() {
            if let Some(s) = v.as_str() {
                return sanitize_arg(s);
            }
        }
    }
    String::new()
}

fn parse_gemini_jsonl(path: &Path) -> Option<GeminiJSONLResult> {
    let file = fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);

    let mut result = GeminiJSONLResult {
        session_id: String::new(),
        started_at: 0,
        model: String::from("-"),
        context_window: 0,
        turn_count: 0,
        current_task: String::new(),
        model_generating: false,
        initial_prompt: String::new(),
        total_input: 0,
        total_output: 0,
        total_cache_read: 0,
        last_context_tokens: 0,
        token_history: Vec::new(),
        tool_calls: Vec::new(),
        pending_since_ms: 0,
        thinking_since_ms: 0,
    };

    const MAX_LINE_BYTES: usize = 10 * 1024 * 1024;
    let mut line_buf = String::new();
    /// Cap on tool calls retained per session — same as Codex.
    const MAX_TOOL_CALLS: usize = 500;
    let mut last_user_ts_ms: u64 = 0;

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

        // First line is the session_meta object — no `type` field.
        if !val["sessionId"].is_null() && result.session_id.is_empty() {
            if let Some(id) = val["sessionId"].as_str() {
                result.session_id = id.to_string();
            }
            if let Some(start) = val["startTime"].as_str() {
                if let Some(ms) = rfc3339_ms(start) {
                    result.started_at = ms;
                }
            }
            continue;
        }

        // {$set: ...} meta updates carry no event data we use.
        if val.get("$set").is_some() {
            continue;
        }

        let ts_ms = val["timestamp"]
            .as_str()
            .and_then(rfc3339_ms)
            .unwrap_or(0);

        match val["type"].as_str() {
            Some("user") => {
                result.model_generating = true;
                last_user_ts_ms = ts_ms;
                result.thinking_since_ms = ts_ms;
                if result.initial_prompt.is_empty() {
                    // Prefer displayContent (slash-command shorthand like
                    // "/init") so the title row stays human-readable; fall
                    // back to the expanded `content` text when that is
                    // missing.
                    let display = val["displayContent"][0]["text"].as_str();
                    let content = val["content"][0]["text"].as_str();
                    if let Some(text) = display.or(content) {
                        let truncated: String = text.chars().take(120).collect();
                        result.initial_prompt = super::redact_secrets(&truncated);
                    }
                }
            }
            Some("gemini") => {
                result.turn_count += 1;
                // A `gemini` line at-or-after the latest `user` line means
                // the model has replied, so the thinking window closes.
                if ts_ms >= last_user_ts_ms {
                    result.model_generating = false;
                    result.thinking_since_ms = 0;
                }

                if let Some(m) = val["model"].as_str() {
                    result.model = m.to_string();
                }

                let tokens = &val["tokens"];
                if tokens.is_object() {
                    let inp = tokens["input"].as_u64().unwrap_or(0);
                    let out = tokens["output"].as_u64().unwrap_or(0);
                    let cache = tokens["cached"].as_u64().unwrap_or(0);
                    let total = tokens["total"].as_u64().unwrap_or(inp + out + cache);
                    // Gemini reports per-request *cumulative* tokens that
                    // grow monotonically across a session, so it is safe to
                    // overwrite (last value wins). If the per-request total
                    // ever drops we keep the higher snapshot to avoid the
                    // rate sparkline jumping backward on context window
                    // truncation.
                    if inp >= result.total_input {
                        result.total_input = inp;
                    }
                    if out >= result.total_output {
                        result.total_output = out;
                    }
                    if cache >= result.total_cache_read {
                        result.total_cache_read = cache;
                    }
                    result.last_context_tokens = inp + cache;
                    if result.token_history.len() < 10_000 {
                        result.token_history.push(total);
                    }
                }

                // Tool calls inside a gemini turn. The same line gets
                // rewritten in-place when the tool result lands (mtime
                // updates, file truncated and replaced), so we record
                // each call once with a complete duration if available.
                if let Some(calls) = val["toolCalls"].as_array() {
                    for call in calls {
                        let name = call["name"].as_str().unwrap_or("").to_string();
                        if name.is_empty() {
                            continue;
                        }
                        let arg = tool_arg_from_value(&call["args"]);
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
                        // Tool result is included on the same gemini line
                        // (inside `result`), so by the time we read it the
                        // call is already complete — no pending window.
                    }
                }
            }
            Some("info") => {
                // info events carry no tokens/turns; skipped.
            }
            _ => {}
        }
    }

    if result.session_id.is_empty() {
        return None;
    }

    // If the trailing event is a user line, leave the thinking window open.
    if !result.model_generating {
        result.thinking_since_ms = 0;
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const META: &str = r#"{"sessionId":"sid-1","projectHash":"h","startTime":"2026-04-23T20:50:59.640Z","lastUpdated":"2026-04-23T20:50:59.640Z","kind":"main"}"#;

    fn write_lines(file: &mut tempfile::NamedTempFile, lines: &[&str]) {
        for line in lines {
            writeln!(file, "{}", line).unwrap();
        }
        file.flush().unwrap();
    }

    #[test]
    fn parses_session_meta_first_line() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(&mut f, &[META]);
        let r = parse_gemini_jsonl(f.path()).unwrap();
        assert_eq!(r.session_id, "sid-1");
        assert!(r.started_at > 0);
    }

    #[test]
    fn user_then_gemini_updates_tokens_and_clears_generating() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                META,
                r#"{"id":"u","timestamp":"2026-04-23T20:51:00.000Z","type":"user","content":[{"text":"hi"}],"displayContent":[{"text":"hi"}]}"#,
                r#"{"id":"g","timestamp":"2026-04-23T20:51:05.000Z","type":"gemini","content":"hello","tokens":{"input":100,"output":20,"cached":50,"thoughts":5,"tool":0,"total":175},"model":"gemini-3-flash-preview","toolCalls":[]}"#,
            ],
        );
        let r = parse_gemini_jsonl(f.path()).unwrap();
        assert_eq!(r.model, "gemini-3-flash-preview");
        assert_eq!(r.total_input, 100);
        assert_eq!(r.total_output, 20);
        assert_eq!(r.total_cache_read, 50);
        assert_eq!(r.last_context_tokens, 150); // input + cached
        assert_eq!(r.token_history, vec![175]);
        assert_eq!(r.turn_count, 1);
        assert!(!r.model_generating);
        assert_eq!(r.initial_prompt, "hi");
    }

    #[test]
    fn trailing_user_line_marks_generating() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                META,
                r#"{"id":"g","timestamp":"2026-04-23T20:51:00.000Z","type":"gemini","content":"hi","tokens":{"input":1,"output":1,"cached":0,"total":2},"model":"gemini-3-flash-preview"}"#,
                r#"{"id":"u","timestamp":"2026-04-23T20:51:05.000Z","type":"user","content":[{"text":"more"}],"displayContent":[{"text":"more"}]}"#,
            ],
        );
        let r = parse_gemini_jsonl(f.path()).unwrap();
        assert!(r.model_generating);
        assert!(r.thinking_since_ms > 0);
    }

    #[test]
    fn tool_calls_extracted_with_path_arg() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                META,
                r#"{"id":"u","timestamp":"2026-04-23T20:51:00.000Z","type":"user","content":[{"text":"read it"}]}"#,
                r#"{"id":"g","timestamp":"2026-04-23T20:51:05.000Z","type":"gemini","content":"","tokens":{"input":1,"output":1,"cached":0,"total":2},"model":"gemini-3-flash-preview","toolCalls":[{"id":"c1","name":"read_file","args":{"absolute_path":"/Users/x/notes/01-llm-fundamentals.md"},"result":[]}]}"#,
            ],
        );
        let r = parse_gemini_jsonl(f.path()).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].name, "read_file");
        assert_eq!(r.tool_calls[0].arg, "01-llm-fundamentals.md");
        assert_eq!(r.current_task, "read_file 01-llm-fundamentals.md");
    }

    #[test]
    fn dollar_set_lines_skipped() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                META,
                r#"{"$set":{"lastUpdated":"2026-04-23T20:51:02.147Z"}}"#,
                r#"{"id":"u","timestamp":"2026-04-23T20:51:04.050Z","type":"user","content":[{"text":"x"}]}"#,
            ],
        );
        let r = parse_gemini_jsonl(f.path()).unwrap();
        assert!(r.model_generating);
    }

    #[test]
    fn malformed_lines_skipped() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write_lines(
            &mut f,
            &[
                META,
                "NOT JSON",
                r#"{"id":"g","timestamp":"2026-04-23T20:51:05.000Z","type":"gemini","content":"hi","tokens":{"input":1,"output":1,"cached":0,"total":2},"model":"gemini-3-flash-preview"}"#,
            ],
        );
        let r = parse_gemini_jsonl(f.path()).unwrap();
        assert_eq!(r.turn_count, 1);
    }

    #[test]
    fn read_projects_map_handles_missing_file() {
        let tmp = tempfile::tempdir().unwrap();
        let map = read_projects_map(&tmp.path().join("projects.json"));
        assert!(map.is_empty());
    }

    #[test]
    fn read_projects_map_parses_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("projects.json");
        fs::write(
            &path,
            r#"{"projects":{"/Users/foo":"foo","/Users/foo/Bar":"bar"}}"#,
        )
        .unwrap();
        let map = read_projects_map(&path);
        assert_eq!(map.get("/Users/foo"), Some(&"foo".to_string()));
        assert_eq!(map.get("/Users/foo/Bar"), Some(&"bar".to_string()));
    }

    #[test]
    fn newest_jsonl_returns_none_for_empty_dir() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(newest_jsonl(tmp.path()).is_none());
    }

    #[test]
    fn newest_jsonl_finds_jsonl_file() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("session-x.jsonl");
        fs::write(&p, "{}").unwrap();
        // Non-jsonl file in the same dir must be ignored.
        fs::write(tmp.path().join("notes.txt"), "hi").unwrap();
        assert_eq!(newest_jsonl(tmp.path()).unwrap(), p);
    }

    #[test]
    fn extract_last_model_field_picks_most_recent() {
        let text = r#"{"type":"gemini","model":"gemini-3-flash-preview","tokens":{}}
{"type":"gemini","model":"gemini-2.5-pro","tokens":{}}"#;
        assert_eq!(
            extract_last_model_field(text).as_deref(),
            Some("gemini-2.5-pro"),
        );
    }

    #[test]
    fn extract_last_model_field_handles_whitespace() {
        let text = r#"{"type":"gemini", "model": "gemini-3-pro" }"#;
        assert_eq!(
            extract_last_model_field(text).as_deref(),
            Some("gemini-3-pro"),
        );
    }

    #[test]
    fn extract_last_model_field_returns_none_when_absent() {
        let text = r#"{"sessionId":"x","kind":"main"}"#;
        assert!(extract_last_model_field(text).is_none());
    }

    #[test]
    fn fallback_model_finds_model_from_other_session_file() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let active = dir.join("active.jsonl");
        fs::write(&active, "{}").unwrap();
        let other = dir.join("session-other.jsonl");
        fs::write(
            &other,
            r#"{"type":"gemini","model":"gemini-2.5-pro"}"#,
        )
        .unwrap();
        assert_eq!(
            fallback_model_from_chats_dir(dir, &active).as_deref(),
            Some("gemini-2.5-pro"),
        );
    }

    #[test]
    fn fallback_model_excludes_active_path() {
        let tmp = tempfile::tempdir().unwrap();
        let active = tmp.path().join("active.jsonl");
        // Active file even has a model — but it must be excluded.
        fs::write(&active, r#"{"type":"gemini","model":"oops"}"#).unwrap();
        assert!(fallback_model_from_chats_dir(tmp.path(), &active).is_none());
    }

    #[test]
    fn fallback_model_reads_legacy_json_format() {
        let tmp = tempfile::tempdir().unwrap();
        let active = tmp.path().join("active.jsonl");
        fs::write(&active, "{}").unwrap();
        // Legacy single-object format has the model nested in messages[].
        let legacy = tmp.path().join("session-old.json");
        fs::write(
            &legacy,
            r#"{"sessionId":"x","messages":[{"type":"gemini","model":"gemini-3-pro","tokens":{}}]}"#,
        )
        .unwrap();
        assert_eq!(
            fallback_model_from_chats_dir(tmp.path(), &active).as_deref(),
            Some("gemini-3-pro"),
        );
    }
}
