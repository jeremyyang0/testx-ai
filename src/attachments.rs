//! 会话附件管理（本地图片/日志直读 + 可插拔外部 `DocumentParser` HTTP 接口 + 定时 TTL 清理）。

use chrono::{Duration as ChronoDuration, Utc};
use regex::RegexBuilder;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::domain::AttachmentRecord;
use crate::store::AiStore;

pub const MAX_ATTACHMENT_BYTES: usize = 20 * 1024 * 1024;
const PREVIEW_CHARS: usize = 600;
const GREP_REGEX_SIZE_LIMIT: usize = 2 * 1024 * 1024;
const GREP_MAX_MATCH_LINE_CHARS: usize = 500;
const GREP_MAX_CTX_LINE_CHARS: usize = 300;
const JSON_ITEM_STRING_CLIP_CHARS: usize = 600;

#[derive(Debug, Clone, Deserialize)]
pub struct JsonQueryFilter {
    #[serde(default)]
    pub field: String,
    #[serde(default = "default_filter_op")]
    pub op: String,
    #[serde(default)]
    pub value: Value,
    #[serde(default)]
    pub case_insensitive: Option<bool>,
}

fn default_filter_op() -> String {
    "eq".to_string()
}

#[derive(Debug, Clone)]
pub struct GrepOptions {
    pub pattern: String,
    pub is_regex: bool,
    pub case_insensitive: bool,
    pub line_start: usize,
    pub line_end: Option<usize>,
    pub context_lines: usize,
    pub max_matches: usize,
    pub count_only: bool,
}

#[derive(Debug, Clone)]
pub struct JsonQueryOptions {
    pub path: Option<String>,
    pub filters: Vec<JsonQueryFilter>,
    pub fields: Vec<String>,
    pub group_by: Option<String>,
    pub sort_by: Option<String>,
    pub sort_desc: bool,
    pub offset: usize,
    pub limit: usize,
}

pub struct AttachmentService {
    store: Arc<dyn AiStore>,
    base_dir: PathBuf,
    ttl_hours: i64,
    doc_parser_url: String,
    doc_parser_token: String,
    client: reqwest::Client,
}

impl AttachmentService {
    pub fn new(
        store: Arc<dyn AiStore>,
        base_dir: impl Into<PathBuf>,
        ttl_hours: i64,
        doc_parser_url: String,
        doc_parser_token: String,
    ) -> Self {
        let dir = base_dir.into();
        let _ = std::fs::create_dir_all(&dir);
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(60))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            store,
            base_dir: dir,
            ttl_hours: ttl_hours.clamp(1, 24 * 30),
            doc_parser_url,
            doc_parser_token,
            client,
        }
    }

    pub async fn save_upload(
        &self,
        user_id: &str,
        session_id: &str,
        filename: &str,
        mime_type: &str,
        bytes: &[u8],
    ) -> Result<AttachmentRecord, String> {
        if bytes.is_empty() || bytes.len() > MAX_ATTACHMENT_BYTES {
            return Err(format!(
                "附件大小需在 1B..={}MiB 之间",
                MAX_ATTACHMENT_BYTES / (1024 * 1024)
            ));
        }

        let safe_name = sanitize_filename(filename);
        let id = Uuid::new_v4().to_string();
        let ext = Path::new(&safe_name)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mime = if mime_type.trim().is_empty() || mime_type == "application/octet-stream" {
            guess_mime(&ext).to_string()
        } else {
            mime_type.trim().to_string()
        };

        let kind = classify_kind(&mime, &ext);
        let stored_file = self.base_dir.join(format!("{id}_{safe_name}"));
        tokio::fs::write(&stored_file, bytes)
            .await
            .map_err(|e| format!("保存附件文件失败: {e}"))?;

        let mut text_preview = String::new();
        if kind == "text" {
            let txt = String::from_utf8_lossy(bytes);
            text_preview = txt.chars().take(PREVIEW_CHARS).collect();
        } else if kind == "document" {
            let parsed_text = self.try_parse_document(&safe_name, &mime, bytes).await;
            let parsed_path = self.base_dir.join(format!("{id}.parsed.txt"));
            let _ = tokio::fs::write(&parsed_path, parsed_text.as_bytes()).await;
            text_preview = parsed_text.chars().take(PREVIEW_CHARS).collect();
        }

        let now = Utc::now();
        let rec = AttachmentRecord {
            id,
            user_id: user_id.to_string(),
            session_id: session_id.to_string(),
            filename: safe_name,
            mime_type: mime,
            kind: kind.to_string(),
            size_bytes: bytes.len() as i64,
            storage_path: stored_file.to_string_lossy().to_string(),
            text_preview,
            expires_at: now + ChronoDuration::hours(self.ttl_hours),
            created_at: now,
        };
        self.store
            .create_attachment(rec)
            .await
            .map_err(|e| format!("记录附件元数据失败: {e}"))
    }

    pub async fn read_bytes(&self, rec: &AttachmentRecord) -> Result<Vec<u8>, String> {
        tokio::fs::read(&rec.storage_path)
            .await
            .map_err(|e| format!("读取附件文件失败: {e}"))
    }

    /// 读取文本或已解析文档附件的完整文本（自动支持 UTF-8 / GB18030）。
    pub async fn load_text(&self, rec: &AttachmentRecord) -> Result<String, String> {
        if rec.kind == "text" {
            let raw = self.read_bytes(rec).await?;
            Ok(decode_text_lossy(&raw))
        } else if rec.kind == "document" {
            let parsed_path = self.base_dir.join(format!("{}.parsed.txt", rec.id));
            tokio::fs::read_to_string(&parsed_path)
                .await
                .or_else(|_| Ok(rec.text_preview.clone()))
        } else {
            Err("图片附件不支持文本读取或检索，请直接结合视觉内容查看".to_string())
        }
    }

    /// 统计文本/文档附件行数（供 `list_attachments` 展示）。
    pub async fn count_text_lines(&self, rec: &AttachmentRecord) -> Option<usize> {
        if rec.kind == "image" {
            return None;
        }
        let text = self.load_text(rec).await.ok()?;
        Some(text.lines().count())
    }

    /// 分页读取文本或已解析文档附件（供 `read_attachment` 工具调用）。
    pub async fn read_text_slice(
        &self,
        rec: &AttachmentRecord,
        offset_line: usize,
        limit_lines: usize,
    ) -> Result<Value, String> {
        let text = self.load_text(rec).await?;

        let lines: Vec<&str> = text.lines().collect();
        let total = lines.len();
        let start = offset_line.max(1);
        let limit = limit_lines.clamp(1, 500);
        let start_idx = (start - 1).min(total);
        let end_idx = (start_idx + limit).min(total);
        let slice = lines[start_idx..end_idx].join("\n");
        Ok(json!({
            "attachment_id": rec.id,
            "filename": rec.filename,
            "kind": rec.kind,
            "total_lines": total,
            "start_line": if total == 0 { 0 } else { start_idx + 1 },
            "end_line": end_idx,
            "truncated": end_idx < total,
            "content": slice,
        }))
    }

    /// 在单个文本/文档附件内按关键词或正则检索命中行及上下文（供 `grep_attachment` 工具调用）。
    pub async fn grep_text(
        &self,
        rec: &AttachmentRecord,
        opts: &GrepOptions,
    ) -> Result<Value, String> {
        let pat = opts.pattern.trim();
        if pat.is_empty() {
            return Err("检索词 pattern 不能为空".to_string());
        }
        let expr = if opts.is_regex {
            pat.to_string()
        } else {
            regex::escape(pat)
        };
        let re = RegexBuilder::new(&expr)
            .size_limit(GREP_REGEX_SIZE_LIMIT)
            .case_insensitive(opts.case_insensitive)
            .build()
            .map_err(|e| format!("正则表达式不合法: {e}"))?;

        let text = self.load_text(rec).await?;
        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();
        let start_idx = opts.line_start.max(1).saturating_sub(1).min(total_lines);
        let end_idx = opts
            .line_end
            .map(|e| e.min(total_lines))
            .unwrap_or(total_lines);
        let ctx_n = opts.context_lines.min(5);
        let max_matches = opts.max_matches.clamp(1, 100);

        let mut total_matches = 0usize;
        let mut matches = Vec::new();
        for idx in start_idx..end_idx {
            let line_str = lines[idx];
            if !re.is_match(line_str) {
                continue;
            }
            total_matches += 1;
            if opts.count_only || matches.len() >= max_matches {
                continue;
            }
            let mut item = Map::new();
            item.insert("line".into(), json!(idx + 1));
            item.insert("text".into(), json!(clip_str(line_str, GREP_MAX_MATCH_LINE_CHARS)));
            if ctx_n > 0 {
                let lo = idx.saturating_sub(ctx_n);
                let before: Vec<Value> = (lo..idx)
                    .map(|i| {
                        json!({
                            "line": i + 1,
                            "text": clip_str(lines[i], GREP_MAX_CTX_LINE_CHARS),
                        })
                    })
                    .collect();
                let hi = (idx + 1 + ctx_n).min(total_lines);
                let after: Vec<Value> = ((idx + 1)..hi)
                    .map(|i| {
                        json!({
                            "line": i + 1,
                            "text": clip_str(lines[i], GREP_MAX_CTX_LINE_CHARS),
                        })
                    })
                    .collect();
                if !before.is_empty() {
                    item.insert("before".into(), Value::Array(before));
                }
                if !after.is_empty() {
                    item.insert("after".into(), Value::Array(after));
                }
            }
            matches.push(Value::Object(item));
        }

        let mut out = Map::new();
        out.insert("attachment_id".into(), json!(rec.id));
        out.insert("filename".into(), json!(rec.filename));
        out.insert("total_lines".into(), json!(total_lines));
        out.insert("total_matches".into(), json!(total_matches));
        if !opts.count_only {
            out.insert("returned_matches".into(), json!(matches.len()));
            out.insert("truncated".into(), json!(total_matches > matches.len()));
            out.insert("matches".into(), Value::Array(matches));
        }
        Ok(Value::Object(out))
    }

    /// 对 JSON 附件执行轻量结构化下钻、过滤、投影、排序与分组聚合（供 `query_attachment_json` 工具调用）。
    pub async fn query_json(
        &self,
        rec: &AttachmentRecord,
        opts: &JsonQueryOptions,
    ) -> Result<Value, String> {
        let text = self.load_text(rec).await?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("该附件不是合法 JSON（{e}），请改用 grep_attachment 按文本检索"))?;

        let raw_path = opts.path.as_deref().unwrap_or("").trim();
        let has_query_ops = !opts.filters.is_empty()
            || opts.group_by.as_deref().is_some_and(|s| !s.trim().is_empty())
            || !opts.fields.is_empty()
            || opts.sort_by.as_deref().is_some_and(|s| !s.trim().is_empty());

        let (resolved_path, target) = if raw_path.is_empty() || raw_path == "." || raw_path == "$" {
            if has_query_ops && root.is_object() {
                if let Some((auto_path, arr_val)) = auto_resolve_primary_array(&root) {
                    (auto_path.to_string(), arr_val)
                } else {
                    ("$".to_string(), &root)
                }
            } else {
                ("$".to_string(), &root)
            }
        } else {
            let v = navigate_json_path(&root, raw_path)?;
            (raw_path.to_string(), v)
        };

        // 非数组目标：返回结构概要或字段投影
        let Some(arr) = target.as_array() else {
            if let (Some(obj), false) = (target.as_object(), opts.fields.is_empty()) {
                let mut proj = Map::new();
                for f in &opts.fields {
                    let key = f.trim();
                    if key.is_empty() {
                        continue;
                    }
                    if let Some(v) = get_dotted_value(&Value::Object(obj.clone()), key) {
                        proj.insert(key.to_string(), clip_json_strings(v, JSON_ITEM_STRING_CLIP_CHARS));
                    }
                }
                return Ok(json!({
                    "attachment_id": rec.id,
                    "filename": rec.filename,
                    "path": resolved_path,
                    "kind": "object",
                    "value": Value::Object(proj),
                }));
            }
            return Ok(json!({
                "attachment_id": rec.id,
                "filename": rec.filename,
                "path": resolved_path,
                "summary": summarize_json_node(target),
            }));
        };

        let total_before_filter = arr.len();
        let available_fields = collect_sample_object_keys(arr, 12);

        // 预编译过滤器（提前校验正则合法性）
        let compiled_filters = compile_json_filters(&opts.filters)?;

        let mut matched: Vec<&Value> = arr
            .iter()
            .filter(|item| compiled_filters.iter().all(|f| f.matches(item)))
            .collect();
        let matched_total = matched.len();

        // 分组聚合模式
        if let Some(group_field) = opts
            .group_by
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for item in &matched {
                let key = get_dotted_value(item, group_field)
                    .map(json_scalar_label)
                    .unwrap_or_else(|| "(null)".to_string());
                *counts.entry(key).or_insert(0) += 1;
            }
            let mut buckets: Vec<(String, usize)> = counts.into_iter().collect();
            buckets.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let total_groups = buckets.len();
            let offset = opts.offset.min(total_groups);
            let limit = opts.limit.clamp(1, 200);
            let end = (offset + limit).min(total_groups);
            let groups: Vec<Value> = buckets[offset..end]
                .iter()
                .map(|(k, c)| json!({ "value": k, "count": c }))
                .collect();
            return Ok(json!({
                "attachment_id": rec.id,
                "filename": rec.filename,
                "path": resolved_path,
                "total_before_filter": total_before_filter,
                "matched_total": matched_total,
                "group_by": group_field,
                "total_groups": total_groups,
                "offset": offset,
                "limit": limit,
                "has_more": end < total_groups,
                "groups": groups,
            }));
        }

        // 排序
        if let Some(sort_field) = opts
            .sort_by
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            matched.sort_by(|a, b| {
                let va = get_dotted_value(a, sort_field);
                let vb = get_dotted_value(b, sort_field);
                let ord = compare_opt_json_values(va, vb);
                if opts.sort_desc { ord.reverse() } else { ord }
            });
        }

        let offset = opts.offset.min(matched_total);
        let limit = opts.limit.clamp(1, 100);
        let end = (offset + limit).min(matched_total);
        let clip_limit = if end.saturating_sub(offset) <= 1 {
            4000
        } else {
            JSON_ITEM_STRING_CLIP_CHARS
        };

        let items: Vec<Value> = matched[offset..end]
            .iter()
            .map(|item| {
                if opts.fields.is_empty() {
                    clip_json_strings(item, clip_limit)
                } else {
                    let mut proj = Map::new();
                    for f in &opts.fields {
                        let key = f.trim();
                        if key.is_empty() {
                            continue;
                        }
                        if let Some(v) = get_dotted_value(item, key) {
                            proj.insert(key.to_string(), clip_json_strings(v, clip_limit));
                        }
                    }
                    Value::Object(proj)
                }
            })
            .collect();

        Ok(json!({
            "attachment_id": rec.id,
            "filename": rec.filename,
            "path": resolved_path,
            "total_before_filter": total_before_filter,
            "matched_total": matched_total,
            "offset": offset,
            "limit": limit,
            "has_more": end < matched_total,
            "available_fields": available_fields,
            "items": items,
        }))
    }

    pub async fn delete_with_file(&self, rec: &AttachmentRecord) -> Result<(), String> {
        let _ = tokio::fs::remove_file(&rec.storage_path).await;
        let parsed = self.base_dir.join(format!("{}.parsed.txt", rec.id));
        let _ = tokio::fs::remove_file(&parsed).await;
        self.store
            .delete_attachment(&rec.id)
            .await
            .map_err(|e| e.to_string())
    }

    pub async fn run_ttl_cleaner(self: Arc<Self>, cancel: CancellationToken) {
        let mut ticker = tokio::time::interval(Duration::from_secs(1800));
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = ticker.tick() => {
                    if let Ok(expired) = self.store.delete_expired_attachments(Utc::now()).await {
                        for rec in expired {
                            let _ = tokio::fs::remove_file(&rec.storage_path).await;
                            let parsed = self.base_dir.join(format!("{}.parsed.txt", rec.id));
                            let _ = tokio::fs::remove_file(&parsed).await;
                        }
                    }
                }
            }
        }
    }

    async fn try_parse_document(&self, filename: &str, mime: &str, bytes: &[u8]) -> String {
        if self.doc_parser_url.is_empty() {
            return format!(
                "[文档附件 `{filename}` ({mime}) 尚未配置外部 DocumentParser（环境变量 TESTX_AI_DOC_PARSER_URL），如需解析 PDF/Office 请接入外部 HTTP 解析服务（如 MarkItDown / Docling）]"
            );
        }
        let part = reqwest::multipart::Part::bytes(bytes.to_vec())
            .file_name(filename.to_string())
            .mime_str(mime)
            .unwrap_or_else(|_| reqwest::multipart::Part::bytes(bytes.to_vec()));
        let form = reqwest::multipart::Form::new().part("file", part);
        let mut rb = self.client.post(&self.doc_parser_url).multipart(form);
        if !self.doc_parser_token.is_empty() {
            rb = rb.bearer_auth(&self.doc_parser_token);
        }
        match rb.send().await {
            Ok(resp) if resp.status().is_success() => {
                let text = resp.text().await.unwrap_or_default();
                if let Ok(v) = serde_json::from_str::<Value>(&text) {
                    v.get("markdown")
                        .or_else(|| v.get("text"))
                        .or_else(|| v.get("content"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or(text)
                } else {
                    text
                }
            }
            Ok(resp) => format!(
                "[外部文档解析器返回 HTTP {}]",
                resp.status().as_u16()
            ),
            Err(e) => format!("[调用外部文档解析器失败: {e}]"),
        }
    }
}

fn sanitize_filename(raw: &str) -> String {
    let base = raw
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("attachment.bin")
        .trim();
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();
    if cleaned.is_empty() {
        "attachment.bin".to_string()
    } else {
        cleaned.chars().take(180).collect()
    }
}

fn guess_mime(ext: &str) -> &'static str {
    match ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "json" => "application/json",
        "csv" => "text/csv",
        "tsv" => "text/tab-separated-values",
        "patch" | "diff" => "text/x-diff",
        "md" | "markdown" => "text/markdown",
        "xml" => "application/xml",
        "yaml" | "yml" => "application/yaml",
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "txt" | "log" | "py" | "rs" | "ts" | "tsx" | "js" | "jsx" | "sh" | "bat" | "ps1"
        | "ini" | "toml" | "cfg" | "conf" | "sql" | "html" | "css" | "go" | "java" | "c"
        | "cpp" | "h" | "hpp" | "vue" | "rb" | "php" | "properties" | "env" => "text/plain",
        _ => "application/octet-stream",
    }
}

fn classify_kind(mime: &str, ext: &str) -> &'static str {
    let lower = mime.to_ascii_lowercase();
    if lower.starts_with("image/") {
        return "image";
    }
    if lower.starts_with("text/")
        || matches!(
            lower.as_str(),
            "application/json" | "application/xml" | "application/yaml" | "application/x-yaml"
        )
        || matches!(
            ext,
            "txt"
                | "log"
                | "md"
                | "json"
                | "yaml"
                | "yml"
                | "toml"
                | "ini"
                | "cfg"
                | "conf"
                | "csv"
                | "tsv"
                | "patch"
                | "diff"
                | "xml"
                | "html"
                | "css"
                | "py"
                | "rs"
                | "ts"
                | "tsx"
                | "js"
                | "jsx"
                | "sh"
                | "bat"
                | "ps1"
                | "sql"
                | "go"
                | "java"
                | "c"
                | "cpp"
                | "h"
                | "hpp"
                | "vue"
                | "rb"
                | "php"
                | "properties"
                | "env"
        )
    {
        return "text";
    }
    "document"
}

fn decode_text_lossy(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes) {
        s.to_owned()
    } else {
        let (cow, _, _) = encoding_rs::GB18030.decode(bytes);
        cow.into_owned()
    }
}

fn clip_str(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars).collect();
        format!("{head}…")
    }
}

/// 轻量 Glob 匹配（支持 `*` / `**` / `?` / `{a,b}` / `[abc]`），用于附件文件名筛选。
pub fn glob_matches(pattern: &str, candidate: &str, case_insensitive: bool) -> bool {
    let pat = pattern.trim();
    if pat.is_empty() || pat == "*" || pat == "**" {
        return true;
    }
    let normalized_pat = pat.replace('\\', "/");
    let normalized_cand = candidate.replace('\\', "/");
    let has_slash = normalized_pat.contains('/');
    let regex_str = glob_to_regex(&normalized_pat, has_slash);
    if let Ok(re) = RegexBuilder::new(&regex_str)
        .size_limit(GREP_REGEX_SIZE_LIMIT)
        .case_insensitive(case_insensitive)
        .build()
    {
        if re.is_match(&normalized_cand) {
            return true;
        }
        // 无斜杠模式时同时也匹配纯文件名
        if !has_slash {
            if let Some(base) = normalized_cand.rsplit('/').next() {
                return re.is_match(base);
            }
        }
        false
    } else if case_insensitive {
        normalized_cand
            .to_ascii_lowercase()
            .contains(&normalized_pat.to_ascii_lowercase())
    } else {
        normalized_cand.contains(&normalized_pat)
    }
}

fn glob_to_regex(pattern: &str, slash_sensitive: bool) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::from("^");
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    if i + 2 < chars.len() && chars[i + 2] == '/' {
                        out.push_str("(?:.*/)?");
                        i += 3;
                    } else {
                        out.push_str(".*");
                        i += 2;
                    }
                } else {
                    out.push_str(if slash_sensitive { "[^/]*" } else { ".*" });
                    i += 1;
                }
            }
            '?' => {
                out.push_str(if slash_sensitive { "[^/]" } else { "." });
                i += 1;
            }
            '{' => {
                if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '}') {
                    let body: String = chars[i + 1..i + 1 + rel_end].iter().collect();
                    let parts: Vec<String> = body
                        .split(',')
                        .map(|seg| regex::escape(seg.trim()))
                        .collect();
                    out.push_str("(?:");
                    out.push_str(&parts.join("|"));
                    out.push(')');
                    i += rel_end + 2;
                } else {
                    out.push_str("\\{");
                    i += 1;
                }
            }
            '[' => {
                if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == ']') {
                    let inner: String = chars[i + 1..i + 1 + rel_end].iter().collect();
                    if let Some(rest) = inner.strip_prefix('!') {
                        out.push_str("[^");
                        out.push_str(rest);
                        out.push(']');
                    } else {
                        out.push('[');
                        out.push_str(&inner);
                        out.push(']');
                    }
                    i += rel_end + 2;
                } else {
                    out.push_str("\\[");
                    i += 1;
                }
            }
            c => {
                let mut buf = [0u8; 4];
                out.push_str(&regex::escape(c.encode_utf8(&mut buf)));
                i += 1;
            }
        }
    }
    out.push('$');
    out
}

fn auto_resolve_primary_array(root: &Value) -> Option<(&'static str, &Value)> {
    const CANDIDATES: &[&str] = &[
        "items",
        "rows",
        "cases",
        "machines",
        "entries",
        "results",
        "data.items",
        "data.rows",
        "data.cases",
        "data.entries",
        "data.machines",
        "data.results",
        "data",
    ];
    for p in CANDIDATES {
        if let Ok(v) = navigate_json_path(root, p) {
            if v.is_array() {
                return Some((p, v));
            }
        }
    }
    None
}

fn navigate_json_path<'a>(root: &'a Value, raw_path: &str) -> Result<&'a Value, String> {
    let trimmed = raw_path
        .trim()
        .trim_start_matches('$')
        .trim_start_matches('.');
    if trimmed.is_empty() {
        return Ok(root);
    }

    let mut cur = root;
    for segment in trimmed.split('.') {
        if segment.is_empty() {
            continue;
        }
        // 支持 `items[0]` 或 `[0]`
        let mut rest = segment;
        if let Some(bracket_pos) = rest.find('[') {
            let key_part = &rest[..bracket_pos];
            if !key_part.is_empty() {
                cur = step_json_segment(cur, key_part, raw_path)?;
            }
            rest = &rest[bracket_pos..];
            while let Some(after_open) = rest.strip_prefix('[') {
                let Some(close_pos) = after_open.find(']') else {
                    return Err(format!("路径 `{raw_path}` 中缺少闭合的 `]`"));
                };
                let idx_str = after_open[..close_pos].trim();
                let idx: usize = idx_str
                    .parse()
                    .map_err(|_| format!("路径 `{raw_path}` 中的数组下标 `{idx_str}` 非法"))?;
                cur = cur
                    .as_array()
                    .and_then(|a| a.get(idx))
                    .ok_or_else(|| format!("路径 `{raw_path}` 中下标 `[{idx}]` 越界或非数组"))?;
                rest = &after_open[close_pos + 1..];
            }
        } else {
            cur = step_json_segment(cur, rest, raw_path)?;
        }
    }
    Ok(cur)
}

fn step_json_segment<'a>(cur: &'a Value, seg: &str, full_path: &str) -> Result<&'a Value, String> {
    match cur {
        Value::Object(map) => map.get(seg).ok_or_else(|| {
            let keys: Vec<&str> = map.keys().take(12).map(String::as_str).collect();
            format!("路径 `{full_path}` 中不存在字段 `{seg}`（当前层级可用字段: {keys:?}）")
        }),
        Value::Array(arr) => {
            let idx: usize = seg
                .parse()
                .map_err(|_| format!("路径 `{full_path}` 期望数组索引但得到 `{seg}`"))?;
            arr.get(idx)
                .ok_or_else(|| format!("路径 `{full_path}` 数组索引 `{idx}` 超出长度 {}", arr.len()))
        }
        _ => Err(format!("路径 `{full_path}` 在 `{seg}` 处无法继续下钻（非对象/数组）")),
    }
}

fn get_dotted_value<'a>(item: &'a Value, field: &str) -> Option<&'a Value> {
    let trimmed = field.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Some(item);
    }
    navigate_json_path(item, trimmed).ok()
}

fn collect_sample_object_keys(arr: &[Value], sample_n: usize) -> Vec<String> {
    let mut keys = BTreeSet::new();
    for item in arr.iter().take(sample_n) {
        if let Some(obj) = item.as_object() {
            for k in obj.keys() {
                keys.insert(k.clone());
                if keys.len() >= 40 {
                    break;
                }
            }
        }
    }
    keys.into_iter().collect()
}

fn summarize_json_node(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut fields = Map::new();
            for (k, v) in map.iter().take(40) {
                let desc = match v {
                    Value::Array(a) => {
                        let sample_keys = collect_sample_object_keys(a, 5);
                        if sample_keys.is_empty() {
                            json!({ "type": "array", "len": a.len() })
                        } else {
                            json!({ "type": "array", "len": a.len(), "item_fields": sample_keys })
                        }
                    }
                    Value::Object(m) => {
                        let sub_keys: Vec<&str> = m.keys().take(15).map(String::as_str).collect();
                        json!({ "type": "object", "keys": sub_keys })
                    }
                    Value::String(s) => json!(clip_str(s, 160)),
                    other => other.clone(),
                };
                fields.insert(k.clone(), desc);
            }
            json!({
                "type": "object",
                "total_keys": map.len(),
                "fields": Value::Object(fields),
            })
        }
        Value::Array(a) => json!({
            "type": "array",
            "len": a.len(),
            "item_fields": collect_sample_object_keys(a, 10),
        }),
        Value::String(s) => json!({ "type": "string", "value": clip_str(s, 1000) }),
        other => other.clone(),
    }
}

fn clip_json_strings(val: &Value, max_chars: usize) -> Value {
    match val {
        Value::String(s) => json!(clip_str(s, max_chars)),
        Value::Array(arr) => {
            let cap = 20usize;
            let mut out: Vec<Value> = arr
                .iter()
                .take(cap)
                .map(|v| clip_json_strings(v, max_chars))
                .collect();
            if arr.len() > cap {
                out.push(json!({ "_omitted": arr.len() - cap }));
            }
            Value::Array(out)
        }
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), clip_json_strings(v, max_chars));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn json_scalar_label(v: &Value) -> String {
    match v {
        Value::Null => "(null)".to_string(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "(complex)".to_string()),
    }
}

enum CompiledOp {
    Eq { target: Value, ci: bool },
    Neq { target: Value, ci: bool },
    Contains { needle: String, ci: bool },
    NotContains { needle: String, ci: bool },
    Regex(regex::Regex),
    In { list: Vec<Value>, ci: bool },
    NotIn { list: Vec<Value>, ci: bool },
    Cmp { target: Value, mode: CmpMode },
    Exists(bool),
}

#[derive(Clone, Copy)]
enum CmpMode {
    Gt,
    Gte,
    Lt,
    Lte,
}

struct CompiledJsonFilter {
    field: String,
    op: CompiledOp,
}

impl CompiledJsonFilter {
    fn matches(&self, item: &Value) -> bool {
        let field_val = get_dotted_value(item, &self.field);
        match &self.op {
            CompiledOp::Exists(want) => {
                let present = field_val.is_some_and(|v| !v.is_null());
                present == *want
            }
            CompiledOp::Eq { target, ci } => field_val.is_some_and(|v| json_eq(v, target, *ci)),
            CompiledOp::Neq { target, ci } => !field_val.is_some_and(|v| json_eq(v, target, *ci)),
            CompiledOp::Contains { needle, ci } => field_val.is_some_and(|v| json_contains(v, needle, *ci)),
            CompiledOp::NotContains { needle, ci } => !field_val.is_some_and(|v| json_contains(v, needle, *ci)),
            CompiledOp::Regex(re) => field_val.is_some_and(|v| {
                let s = json_scalar_label(v);
                re.is_match(&s)
            }),
            CompiledOp::In { list, ci } => {
                field_val.is_some_and(|v| list.iter().any(|cand| json_eq(v, cand, *ci)))
            }
            CompiledOp::NotIn { list, ci } => {
                !field_val.is_some_and(|v| list.iter().any(|cand| json_eq(v, cand, *ci)))
            }
            CompiledOp::Cmp { target, mode } => {
                let Some(v) = field_val else {
                    return false;
                };
                if v.is_null() {
                    return false;
                }
                let ord = compare_json_values(v, target);
                match mode {
                    CmpMode::Gt => ord.is_gt(),
                    CmpMode::Gte => ord.is_ge(),
                    CmpMode::Lt => ord.is_lt(),
                    CmpMode::Lte => ord.is_le(),
                }
            }
        }
    }
}

fn compile_json_filters(filters: &[JsonQueryFilter]) -> Result<Vec<CompiledJsonFilter>, String> {
    let mut out = Vec::with_capacity(filters.len());
    for f in filters {
        let op_name = f.op.trim().to_ascii_lowercase();
        let op = match op_name.as_str() {
            "" | "eq" | "=" | "==" => CompiledOp::Eq {
                target: f.value.clone(),
                ci: f.case_insensitive.unwrap_or(false),
            },
            "neq" | "!=" | "<>" => CompiledOp::Neq {
                target: f.value.clone(),
                ci: f.case_insensitive.unwrap_or(false),
            },
            "contains" => CompiledOp::Contains {
                needle: json_scalar_label(&f.value),
                ci: f.case_insensitive.unwrap_or(true),
            },
            "not_contains" => CompiledOp::NotContains {
                needle: json_scalar_label(&f.value),
                ci: f.case_insensitive.unwrap_or(true),
            },
            "regex" | "matches" => {
                let pat = f
                    .value
                    .as_str()
                    .ok_or_else(|| "regex 过滤条件要求 value 为字符串".to_string())?;
                let re = RegexBuilder::new(pat)
                    .size_limit(GREP_REGEX_SIZE_LIMIT)
                    .case_insensitive(f.case_insensitive.unwrap_or(true))
                    .build()
                    .map_err(|e| format!("过滤条件正则 `{pat}` 不合法: {e}"))?;
                CompiledOp::Regex(re)
            }
            "in" => {
                let list = f
                    .value
                    .as_array()
                    .cloned()
                    .ok_or_else(|| "in 过滤条件要求 value 为数组".to_string())?;
                CompiledOp::In {
                    list,
                    ci: f.case_insensitive.unwrap_or(false),
                }
            }
            "not_in" => {
                let list = f
                    .value
                    .as_array()
                    .cloned()
                    .ok_or_else(|| "not_in 过滤条件要求 value 为数组".to_string())?;
                CompiledOp::NotIn {
                    list,
                    ci: f.case_insensitive.unwrap_or(false),
                }
            }
            "gt" | ">" => CompiledOp::Cmp {
                target: f.value.clone(),
                mode: CmpMode::Gt,
            },
            "gte" | ">=" => CompiledOp::Cmp {
                target: f.value.clone(),
                mode: CmpMode::Gte,
            },
            "lt" | "<" => CompiledOp::Cmp {
                target: f.value.clone(),
                mode: CmpMode::Lt,
            },
            "lte" | "<=" => CompiledOp::Cmp {
                target: f.value.clone(),
                mode: CmpMode::Lte,
            },
            "exists" => CompiledOp::Exists(f.value.as_bool().unwrap_or(true)),
            other => {
                return Err(format!(
                    "不支持的过滤操作符 `{other}`，支持: eq/neq/contains/not_contains/regex/in/not_in/gt/gte/lt/lte/exists"
                ));
            }
        };
        out.push(CompiledJsonFilter {
            field: f.field.trim().to_string(),
            op,
        });
    }
    Ok(out)
}

fn json_eq(a: &Value, b: &Value, ci: bool) -> bool {
    match (a, b) {
        (Value::String(sa), Value::String(sb)) => {
            if ci {
                sa.to_lowercase() == sb.to_lowercase()
            } else {
                sa == sb
            }
        }
        (Value::Number(na), Value::Number(nb)) => {
            if let (Some(fa), Some(fb)) = (na.as_f64(), nb.as_f64()) {
                (fa - fb).abs() < f64::EPSILON
            } else {
                na == nb
            }
        }
        _ => a == b,
    }
}

fn json_contains(val: &Value, needle: &str, ci: bool) -> bool {
    match val {
        Value::Array(arr) => arr.iter().any(|el| json_contains(el, needle, ci)),
        other => {
            let hay = json_scalar_label(other);
            if ci {
                hay.to_lowercase().contains(&needle.to_lowercase())
            } else {
                hay.contains(needle)
            }
        }
    }
}

fn compare_opt_json_values(a: Option<&Value>, b: Option<&Value>) -> std::cmp::Ordering {
    match (a, b) {
        (None, None) | (Some(Value::Null), Some(Value::Null)) => std::cmp::Ordering::Equal,
        (None | Some(Value::Null), Some(_)) => std::cmp::Ordering::Greater,
        (Some(_), None | Some(Value::Null)) => std::cmp::Ordering::Less,
        (Some(va), Some(vb)) => compare_json_values(va, vb),
    }
}

fn compare_json_values(a: &Value, b: &Value) -> std::cmp::Ordering {
    if let (Some(fa), Some(fb)) = (as_f64_lossy(a), as_f64_lossy(b)) {
        return fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal);
    }
    json_scalar_label(a).cmp(&json_scalar_label(b))
}

fn as_f64_lossy(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::memory::MemoryAiStore;

    #[test]
    fn glob_matches_filenames_and_nested_paths() {
        assert!(glob_matches("tool_*.json", "tool_execution_cases.json", true));
        assert!(glob_matches("*.{log,txt}", "pytest.LOG", true));
        assert!(!glob_matches("*.log", "report.json", true));
        assert!(glob_matches("**/*.log", "a/b/run.log", true));
        assert!(glob_matches("diag/app?.log", "diag/app1.log", false));
        assert!(!glob_matches("diag/app?.log", "diag/app12.log", false));
    }

    #[tokio::test]
    async fn grep_and_query_json_work_on_saved_attachments() {
        let dir = std::env::temp_dir().join(format!("testx-ai-att-test-{}", Uuid::new_v4()));
        let store: Arc<dyn AiStore> = Arc::new(MemoryAiStore::new());
        let svc = AttachmentService::new(store, &dir, 24, String::new(), String::new());

        // 1) GB18030 日志 grep（支持字面量特殊字符、正则与上下文行）
        let log_text = "line1 info ok\nline2 [ERROR] TimeoutError on m-001\nline3 stack detail\nline4 [WARN] retry\nline5 [ERROR] ConnectionRefused on m-002\n";
        let (gbk_bytes, _, _) = encoding_rs::GB18030.encode(log_text);
        let log_rec = svc
            .save_upload("u1", "s1", "agent_run.log", "text/plain", gbk_bytes.as_ref())
            .await
            .unwrap();

        let literal = svc
            .grep_text(
                &log_rec,
                &GrepOptions {
                    pattern: "[ERROR]".into(),
                    is_regex: false,
                    case_insensitive: true,
                    line_start: 1,
                    line_end: None,
                    context_lines: 1,
                    max_matches: 10,
                    count_only: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(literal["total_matches"], json!(2));
        assert_eq!(literal["matches"][0]["line"], json!(2));
        assert_eq!(literal["matches"][0]["before"][0]["line"], json!(1));
        assert_eq!(literal["matches"][0]["after"][0]["line"], json!(3));

        let regex_res = svc
            .grep_text(
                &log_rec,
                &GrepOptions {
                    pattern: "TimeoutError|ConnectionRefused".into(),
                    is_regex: true,
                    case_insensitive: false,
                    line_start: 1,
                    line_end: None,
                    context_lines: 0,
                    max_matches: 1,
                    count_only: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(regex_res["total_matches"], json!(2));
        assert_eq!(regex_res["returned_matches"], json!(1));
        assert_eq!(regex_res["truncated"], json!(true));

        // 2) 结构化 JSON 过滤、字段投影、排序与分组聚合
        let payload = json!({
            "total": 4,
            "data": {
                "items": [
                    { "case": "test_login", "status": "failed", "machine": "m-001", "duration": 12.5, "err": { "kind": "Timeout" } },
                    { "case": "test_pay", "status": "failed", "machine": "m-002", "duration": 45.0, "err": { "kind": "Assertion" } },
                    { "case": "test_cart", "status": "passed", "machine": "m-001", "duration": 3.1, "err": null },
                    { "case": "test_order", "status": "failed", "machine": "m-001", "duration": 22.0, "err": { "kind": "Timeout" } }
                ]
            }
        });
        let json_bytes = serde_json::to_vec_pretty(&payload).unwrap();
        let json_rec = svc
            .save_upload("u1", "s1", "tool_cases.json", "application/json", &json_bytes)
            .await
            .unwrap();

        // 自动探测 data.items + 过滤 + 投影 + 降序排序
        let q = svc
            .query_json(
                &json_rec,
                &JsonQueryOptions {
                    path: None,
                    filters: vec![
                        JsonQueryFilter {
                            field: "status".into(),
                            op: "eq".into(),
                            value: json!("failed"),
                            case_insensitive: None,
                        },
                        JsonQueryFilter {
                            field: "duration".into(),
                            op: "gte".into(),
                            value: json!(15),
                            case_insensitive: None,
                        },
                    ],
                    fields: vec!["case".into(), "duration".into(), "err.kind".into()],
                    group_by: None,
                    sort_by: Some("duration".into()),
                    sort_desc: true,
                    offset: 0,
                    limit: 10,
                },
            )
            .await
            .unwrap();
        assert_eq!(q["path"], json!("data.items"));
        assert_eq!(q["matched_total"], json!(2));
        assert_eq!(q["items"][0]["case"], json!("test_pay"));
        assert_eq!(q["items"][0]["err.kind"], json!("Assertion"));
        assert_eq!(q["items"][1]["case"], json!("test_order"));

        // 分组计数
        let grp = svc
            .query_json(
                &json_rec,
                &JsonQueryOptions {
                    path: Some("data.items".into()),
                    filters: vec![JsonQueryFilter {
                        field: "status".into(),
                        op: "eq".into(),
                        value: json!("failed"),
                        case_insensitive: None,
                    }],
                    fields: vec![],
                    group_by: Some("err.kind".into()),
                    sort_by: None,
                    sort_desc: false,
                    offset: 0,
                    limit: 10,
                },
            )
            .await
            .unwrap();
        assert_eq!(grp["groups"][0], json!({ "value": "Timeout", "count": 2 }));
        assert_eq!(grp["groups"][1], json!({ "value": "Assertion", "count": 1 }));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
