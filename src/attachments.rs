//! 会话附件管理（本地图片/日志直读 + 可插拔外部 `DocumentParser` HTTP 接口 + 定时 TTL 清理）。

use chrono::{Duration as ChronoDuration, Utc};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::domain::AttachmentRecord;
use crate::store::AiStore;

pub const MAX_ATTACHMENT_BYTES: usize = 20 * 1024 * 1024;
const PREVIEW_CHARS: usize = 600;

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

    /// 分页读取文本或已解析文档附件（供 `read_attachment` 工具调用）。
    pub async fn read_text_slice(
        &self,
        rec: &AttachmentRecord,
        offset_line: usize,
        limit_lines: usize,
    ) -> Result<Value, String> {
        let text = if rec.kind == "text" {
            let raw = self.read_bytes(rec).await?;
            String::from_utf8_lossy(&raw).to_string()
        } else if rec.kind == "document" {
            let parsed_path = self.base_dir.join(format!("{}.parsed.txt", rec.id));
            tokio::fs::read_to_string(&parsed_path)
                .await
                .unwrap_or_else(|_| rec.text_preview.clone())
        } else {
            return Err("图片附件不支持按文本分页读取，请直接结合视觉内容查看".to_string());
        };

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
        "md" | "markdown" => "text/markdown",
        "xml" => "application/xml",
        "yaml" | "yml" => "application/yaml",
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "txt" | "log" | "py" | "rs" | "ts" | "tsx" | "js" | "sh" | "bat" | "ps1" | "ini"
        | "toml" | "cfg" | "conf" | "sql" | "html" | "css" => "text/plain",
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
                | "xml"
                | "py"
                | "rs"
                | "ts"
                | "tsx"
                | "js"
                | "sh"
                | "bat"
                | "ps1"
                | "sql"
        )
    {
        return "text";
    }
    "document"
}
