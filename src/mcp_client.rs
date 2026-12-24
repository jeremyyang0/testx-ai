//! 远程 Streamable HTTP MCP 客户端（零本地 `stdio` 子进程，零命令注入面）。
//!
//! - 严格校验 URL（仅允许 `http://` / `https://`，并遵循管理员 `mcp_allowed_hosts` 白名单与基本 SSRF 防护）；
//! - 自动解密存储在数据库中的自定义请求头（AES-256-GCM）；
//! - 完整支持 Streamable HTTP MCP 的 `initialize` → `tools/list` → `tools/call` 协议（兼容 JSON 与 SSE 响应格式）；
//! - 将远程工具包装为 `rpi_agent::AgentTool`，直接无缝注入 `AgentHarness`。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, ACCEPT, CONTENT_TYPE};
use rpi_agent::types::{AgentToolResult, TextContentOrImage, ToolResultPartial};
use rpi_agent::{AgentError, AgentTool};
use rpi_ai::types::{TextContent, TextContentType, Tool};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::attachments::AttachmentService;
use crate::crypto::decrypt_secret;
use crate::domain::McpServerRecord;
use crate::store::AiStore;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteMcpToolSpec {
    pub server_id: String,
    pub server_name: String,
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct McpProbeResult {
    pub ok: bool,
    pub message: String,
    pub tools: Vec<RemoteMcpToolSpec>,
}

/// 校验远程 MCP URL 合法性（禁止非 http/https、禁止回环元数据地址、遵循管理员域名白名单）。
pub fn validate_mcp_url(raw_url: &str, allowed_hosts: &[String], is_user_scope: bool) -> Result<Url, String> {
    let parsed = Url::parse(raw_url.trim()).map_err(|_| "MCP 服务地址格式不合法".to_string())?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err("仅支持 http:// 或 https:// 协议的 Streamable HTTP MCP 服务".to_string());
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| "MCP URL 缺少有效主机名".to_string())?
        .to_ascii_lowercase();

    // 阻止云元数据地址
    if host == "169.254.169.254" || host == "metadata.google.internal" {
        return Err("禁止连接云元数据地址".to_string());
    }
    if is_user_scope {
        if let Ok(ip) = host.parse::<IpAddr>() {
            if ip.is_loopback() || ip.is_unspecified() {
                return Err("个人 MCP 禁止指向服务本机回环地址".to_string());
            }
        }
        if host == "localhost" {
            return Err("个人 MCP 禁止指向 localhost".to_string());
        }
    }

    if !allowed_hosts.is_empty() {
        let matched = allowed_hosts.iter().any(|rule| {
            let r = rule.trim().to_ascii_lowercase();
            if r.is_empty() {
                return false;
            }
            if let Some(suffix) = r.strip_prefix("*.") {
                host == suffix || host.ends_with(&format!(".{suffix}"))
            } else {
                host == r
            }
        });
        if !matched {
            return Err(format!(
                "主机 `{host}` 不在管理员配置的 MCP 外联白名单内"
            ));
        }
    }
    Ok(parsed)
}

#[derive(Clone)]
pub struct RemoteMcpClient {
    http: reqwest::Client,
    session_ids: Arc<RwLock<HashMap<String, String>>>,
}

impl RemoteMcpClient {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            http,
            session_ids: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    async fn rpc_call(
        &self,
        server_key: &str,
        url: &str,
        custom_headers: &BTreeMap<String, String>,
        timeout_secs: u64,
        method: &str,
        params: Value,
    ) -> Result<Value, String> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );
        for (k, v) in custom_headers {
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(k.trim().as_bytes()),
                HeaderValue::from_str(v.trim()),
            ) {
                headers.insert(hn, hv);
            }
        }
        if let Some(sid) = self.session_ids.read().await.get(server_key).cloned() {
            if let Ok(hv) = HeaderValue::from_str(&sid) {
                headers.insert(HeaderName::from_static("mcp-session-id"), hv);
            }
        }

        let payload = json!({
            "jsonrpc": "2.0",
            "id": uuid::Uuid::new_v4().to_string(),
            "method": method,
            "params": params,
        });

        let resp = self
            .http
            .post(url)
            .timeout(Duration::from_secs(timeout_secs.clamp(5, 3600)))
            .headers(headers)
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("MCP 请求失败: {e}"))?;

        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            self.session_ids
                .write()
                .await
                .insert(server_key.to_string(), sid.to_string());
        }

        let status = resp.status();
        let ct = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let short: String = body.trim().chars().take(300).collect();
            return Err(format!("MCP 服务返回 HTTP {}: {}", status.as_u16(), short));
        }

        let msg: Value = if ct.contains("text/event-stream") {
            parse_last_sse_json(&body)
                .ok_or_else(|| "MCP SSE 响应未包含合法 JSON-RPC 结果".to_string())?
        } else {
            serde_json::from_str(&body)
                .map_err(|e| format!("解析 MCP JSON-RPC 响应失败: {e}"))?
        };

        if let Some(err) = msg.get("error") {
            let em = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("MCP 工具返回错误");
            return Err(em.to_string());
        }
        Ok(msg.get("result").cloned().unwrap_or(Value::Null))
    }

    pub async fn probe_server(
        &self,
        server_id: &str,
        server_name: &str,
        url: &str,
        headers: &BTreeMap<String, String>,
        timeout_secs: u64,
    ) -> McpProbeResult {
        let key = format!("probe:{server_id}:{url}");
        let _ = self
            .rpc_call(
                &key,
                url,
                headers,
                timeout_secs,
                "initialize",
                json!({
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "testx-ai", "version": "0.1.0" }
                }),
            )
            .await;

        match self
            .rpc_call(&key, url, headers, timeout_secs, "tools/list", json!({}))
            .await
        {
            Ok(res) => {
                let mut tools = Vec::new();
                if let Some(arr) = res.get("tools").and_then(Value::as_array) {
                    for item in arr {
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .trim()
                            .to_string();
                        if name.is_empty() {
                            continue;
                        }
                        let desc = item
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let schema = item
                            .get("inputSchema")
                            .cloned()
                            .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                        tools.push(RemoteMcpToolSpec {
                            server_id: server_id.to_string(),
                            server_name: server_name.to_string(),
                            name,
                            description: desc,
                            input_schema: schema,
                        });
                    }
                }
                McpProbeResult {
                    ok: true,
                    message: format!("探测成功，共发现 {} 个工具", tools.len()),
                    tools,
                }
            }
            Err(e) => McpProbeResult {
                ok: false,
                message: e,
                tools: Vec::new(),
            },
        }
    }

    /// 发现当前用户全部已启用的远程 MCP 服务器上的工具，并包装为 `AgentTool`。
    #[allow(clippy::too_many_arguments)]
    pub async fn load_user_mcp_tools(
        &self,
        store: &Arc<dyn AiStore>,
        attachments: Arc<AttachmentService>,
        secret_key: &str,
        user_id: &str,
        session_id: &str,
        allow_user_mcp: bool,
        allowed_hosts: &[String],
    ) -> Vec<Arc<dyn AgentTool>> {
        let prefs = store.get_user_prefs(user_id).await.unwrap_or_default();
        let disabled: HashSet<&str> = prefs.disabled_mcp_ids.iter().map(String::as_str).collect();

        let mut servers: Vec<McpServerRecord> = store
            .list_global_mcp_servers()
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|s| s.is_enabled && !disabled.contains(s.id.as_str()))
            .collect();
        if allow_user_mcp {
            servers.extend(
                store
                    .list_user_mcp_servers(user_id)
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|s| s.is_enabled && !disabled.contains(s.id.as_str())),
            );
        }

        let mut out: Vec<Arc<dyn AgentTool>> = Vec::new();
        for srv in servers {
            let is_user_scope = srv.scope == "user";
            if validate_mcp_url(&srv.url, allowed_hosts, is_user_scope).is_err() {
                continue;
            }
            let headers = decode_headers(secret_key, &srv.headers_ciphertext, &srv.headers_nonce);
            let probe = self
                .probe_server(
                    &srv.id,
                    &srv.name,
                    &srv.url,
                    &headers,
                    srv.timeout_secs.clamp(5, 60) as u64,
                )
                .await;
            if !probe.ok {
                continue;
            }
            let safe_srv = sanitize_tool_ident(&srv.name);
            for t in probe.tools {
                let tool_name = format!("mcp__{safe_srv}__{}", sanitize_tool_ident(&t.name));
                out.push(Arc::new(RemoteMcpTool {
                    client: self.clone(),
                    attachments: Arc::clone(&attachments),
                    user_id: user_id.to_string(),
                    session_id: session_id.to_string(),
                    server_id: srv.id.clone(),
                    server_url: srv.url.clone(),
                    headers: headers.clone(),
                    timeout_secs: srv.timeout_secs.clamp(5, 3600) as u64,
                    remote_name: t.name,
                    label: format!("MCP {} / {}", srv.name, tool_name),
                    schema: Tool {
                        name: tool_name,
                        description: format!("[MCP:{}] {}", srv.name, t.description),
                        parameters: t.input_schema.into(),
                        constrained_sampling: None,
                    },
                }));
            }
        }
        out
    }
}

pub fn decode_headers(secret_key: &str, ct: &str, nonce: &str) -> BTreeMap<String, String> {
    if ct.trim().is_empty() || nonce.trim().is_empty() {
        return BTreeMap::new();
    }
    decrypt_secret(secret_key, ct, nonce)
        .ok()
        .and_then(|s| serde_json::from_str::<BTreeMap<String, String>>(&s).ok())
        .unwrap_or_default()
}

fn sanitize_tool_ident(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    out.trim_matches('_').chars().take(48).collect()
}

fn parse_last_sse_json(body: &str) -> Option<Value> {
    let mut last = None;
    for line in body.lines() {
        if let Some(data) = line.strip_prefix("data:") {
            let trimmed = data.trim();
            if trimmed.is_empty() || trimmed == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                last = Some(v);
            }
        }
    }
    last
}

struct RemoteMcpTool {
    client: RemoteMcpClient,
    attachments: Arc<AttachmentService>,
    user_id: String,
    session_id: String,
    server_id: String,
    server_url: String,
    headers: BTreeMap<String, String>,
    timeout_secs: u64,
    remote_name: String,
    label: String,
    schema: Tool,
}

#[async_trait]
impl AgentTool for RemoteMcpTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }

    fn label(&self) -> &str {
        &self.label
    }

    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let key = format!("run:{}:{}", self.server_id, self.server_url);
        let fut = self.client.rpc_call(
            &key,
            &self.server_url,
            &self.headers,
            self.timeout_secs,
            "tools/call",
            json!({
                "name": self.remote_name,
                "arguments": params,
            }),
        );
        let result = tokio::select! {
            _ = signal.cancelled() => return Err(AgentError::Abort),
            r = fut => r.map_err(AgentError::Tool)?,
        };

        let mut text_parts = Vec::new();
        if let Some(arr) = result.get("content").and_then(Value::as_array) {
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_string());
                }
            }
        }
        let raw_text = if text_parts.is_empty() {
            serde_json::to_string(&result).unwrap_or_default()
        } else {
            text_parts.join("\n")
        };
        let (text, truncated, overflow_att_id) = crate::workspace::budget::finalize_text_for_llm(
            Some((
                self.attachments.as_ref(),
                &self.user_id,
                &self.session_id,
            )),
            &format!("mcp_{}", self.remote_name),
            &raw_text,
            crate::workspace::budget::DEFAULT_TOOL_OUTPUT_MAX_CHARS,
        )
        .await;
        let mut details = result;
        if let Some(att_id) = overflow_att_id {
            if let Some(obj) = details.as_object_mut() {
                obj.insert("overflow_attachment_id".to_string(), json!(att_id));
            }
        }
        if truncated || text.chars().count() > crate::workspace::budget::AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
            crate::workspace::budget::attach_provider_retention(
                &mut details,
                "mcp",
                &self.server_id,
                &self.remote_name,
                4,
            );
        }

        Ok(AgentToolResult {
            content: vec![TextContentOrImage::Text(TextContent {
                kind: TextContentType,
                text,
                text_signature: None,
            })],
            details,
            usage: None,
            added_tool_names: vec![],
            terminate: false,
        })
    }
}
