//! 内置统一 Rust Model Gateway：
//! - 11 项服务商预设 + 兼容性归一化；
//! - AES-256-GCM 凭据解密（绝不向前端或日志泄露明文 Key）；
//! - 多端点 `failover` / `balanced` 调度 + 30 秒失败冷却 + 首包前重试；
//! - `<think>...</think>` / `thinking_prefill` / `delta.thinking` SSE 实时归一化；
//! - 视觉输入自动压缩与裁剪；
//! - 并发信号量限流 + PostgreSQL `ai.usage_ledger` 用量与成本记账；
//! - 兼容 OpenAI `/v1/chat/completions`、`/v1/responses`、`/v1/embeddings`、`/v1/rerank`。

pub mod presets;
pub mod thinking;
pub mod vision;

use axum::body::Body;
use axum::http::{header, HeaderValue, Response, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use bytes::Bytes;
use chrono::Utc;
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

use crate::crypto::decrypt_secret;
use crate::domain::{AiModelRecord, UsageLedgerEntry};
use crate::gateway::presets::{resolve_compat, scrub_request_overrides};
use crate::gateway::thinking::{normalize_sse_chat_chunk_frames, ThinkingContentParser};
use crate::gateway::vision::sanitize_chat_messages_vision;
use crate::store::AiStore;

const ENDPOINT_COOLDOWN: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Default)]
pub struct UsageAttribution {
    pub user_id: String,
    pub username: String,
    pub session_id: String,
    pub project_id: String,
    pub thinking_level: String,
}

#[derive(Debug, Clone)]
struct ResolvedEndpoint {
    url: String,
    api_key: String,
    weight: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProbeDraftRequest {
    pub provider: String,
    #[serde(default = "default_chat")]
    pub model_type: String,
    #[serde(default = "default_chat_wire")]
    pub wire_api: String,
    pub model_id: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    /// 编辑已有模型未重新填 Key 时，传入 existing_model_id 复用已加密保存的 Key
    #[serde(default)]
    pub existing_model_id: Option<String>,
    #[serde(default)]
    pub compat: Map<String, Value>,
    #[serde(default)]
    pub request_overrides: Map<String, Value>,
}

fn default_chat() -> String {
    "chat".to_string()
}
fn default_chat_wire() -> String {
    "chat_completions".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeDraftResponse {
    pub ok: bool,
    pub latency_ms: u64,
    pub status_code: u16,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_preview: Option<String>,
}

pub struct ModelGateway {
    store: Arc<dyn AiStore>,
    secret_key: String,
    client: reqwest::Client,
    cooldowns: RwLock<HashMap<String, Instant>>,
    semaphores: RwLock<HashMap<String, (usize, Arc<Semaphore>)>>,
    rr_counter: AtomicUsize,
}

impl ModelGateway {
    pub fn new(store: Arc<dyn AiStore>, secret_key: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            store,
            secret_key: secret_key.into(),
            client,
            cooldowns: RwLock::new(HashMap::new()),
            semaphores: RwLock::new(HashMap::new()),
            rr_counter: AtomicUsize::new(0),
        }
    }

    pub fn secret_key(&self) -> &str {
        &self.secret_key
    }

    /// 供 `rpi-ai` 构造指向本地 Model Gateway `/v1` 的模型元数据。
    pub async fn resolve_chat_model(&self, model_id_or_name: Option<&str>) -> Result<AiModelRecord, String> {
        if let Some(id) = model_id_or_name.map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(m) = self.store.get_model(id).await {
                if m.is_enabled {
                    return Ok(m);
                }
            }
            if let Ok(m) = self.store.get_model_by_name(id).await {
                if m.is_enabled {
                    return Ok(m);
                }
            }
        }
        let all = self.store.list_models().await.map_err(|e| e.to_string())?;
        if let Some(m) = all
            .iter()
            .find(|m| m.is_enabled && m.model_type == "chat" && m.is_default)
        {
            return Ok(m.clone());
        }
        if let Some(m) = all.into_iter().find(|m| m.is_enabled && m.model_type == "chat") {
            return Ok(m);
        }
        Err("尚未配置可用的对话模型，请前往「系统设置 → AI 配置」添加模型".to_string())
    }

    /// 纯内存草稿连通性探测：绝不将未保存的 API Key 写入数据库。
    pub async fn probe_draft(&self, req: &ProbeDraftRequest) -> ProbeDraftResponse {
        let started = Instant::now();
        let preset = presets::find_preset(&req.provider);
        let base_url = if req.base_url.trim().is_empty() {
            preset.base_url.to_string()
        } else {
            req.base_url.trim().trim_end_matches('/').to_string()
        };
        if base_url.is_empty() {
            return ProbeDraftResponse {
                ok: false,
                latency_ms: 0,
                status_code: 400,
                message: "请填写模型服务地址 (Base URL)".to_string(),
                reply_preview: None,
            };
        }

        let mut api_key = req.api_key.clone().unwrap_or_default().trim().to_string();
        if api_key.is_empty() {
            if let Some(ref existing_id) = req.existing_model_id {
                if let Ok(existing) = self.store.get_model(existing_id).await {
                    api_key = decrypt_secret(
                        &self.secret_key,
                        &existing.api_key_ciphertext,
                        &existing.api_key_nonce,
                    )
                    .unwrap_or_default();
                }
            }
        }

        let eff_compat = resolve_compat(&req.provider, &req.compat);
        let (path, payload) = match req.model_type.as_str() {
            "embedding" => (
                "/embeddings",
                json!({ "model": req.model_id, "input": "ping" }),
            ),
            "rerank" => (
                "/rerank",
                json!({
                    "model": req.model_id,
                    "query": "ping",
                    "documents": ["hello world"]
                }),
            ),
            _ if req.wire_api == "responses" => (
                "/responses",
                json!({
                    "model": req.model_id,
                    "input": "Reply with OK.",
                    "max_output_tokens": 16,
                    "stream": false
                }),
            ),
            _ => {
                let mut body = json!({
                    "model": req.model_id,
                    "messages": [{ "role": "user", "content": "Reply with OK." }],
                    "stream": false
                });
                body[eff_compat.max_tokens_field.as_str()] = json!(16);
                ("/chat/completions", body)
            }
        };

        let target = format!("{base_url}{path}");
        let mut rb = self
            .client
            .post(&target)
            .timeout(Duration::from_secs(20))
            .header(header::CONTENT_TYPE, "application/json")
            .json(&payload);
        if !api_key.is_empty() {
            rb = rb.bearer_auth(&api_key);
        }

        match rb.send().await {
            Ok(resp) => {
                let code = resp.status().as_u16();
                let latency_ms = started.elapsed().as_millis() as u64;
                let text = resp.text().await.unwrap_or_default();
                if (200..300).contains(&code) {
                    let preview = serde_json::from_str::<Value>(&text)
                        .ok()
                        .and_then(|v| {
                            v["choices"][0]["message"]["content"]
                                .as_str()
                                .or_else(|| v["output_text"].as_str())
                                .map(|s| s.chars().take(120).collect::<String>())
                        });
                    ProbeDraftResponse {
                        ok: true,
                        latency_ms,
                        status_code: code,
                        message: "模型连接探测成功".to_string(),
                        reply_preview: preview,
                    }
                } else {
                    let short: String = text.trim().chars().take(300).collect();
                    ProbeDraftResponse {
                        ok: false,
                        latency_ms,
                        status_code: code,
                        message: format!("上游返回 HTTP {code}: {short}"),
                        reply_preview: None,
                    }
                }
            }
            Err(err) => ProbeDraftResponse {
                ok: false,
                latency_ms: started.elapsed().as_millis() as u64,
                status_code: 502,
                message: format!("连接上游失败: {err}"),
                reply_preview: None,
            },
        }
    }

    /// OpenAI 兼容统一转发入口（`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`）。
    pub async fn proxy_openai(
        self: &Arc<Self>,
        kind: &str, // "chat_completions" | "responses" | "embeddings" | "rerank"
        mut body: Value,
        attr: UsageAttribution,
    ) -> Response<Body> {
        let started = Instant::now();
        let requested_model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();

        let model = match self.lookup_model(&requested_model, kind).await {
            Ok(m) => m,
            Err(msg) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": { "message": msg, "type": "invalid_request_error" } })),
                )
                    .into_response();
            }
        };

        // 并发控制（max_concurrency > 0 时生效）
        let _permit = if model.max_concurrency > 0 {
            let sem = self.get_semaphore(&model.id, model.max_concurrency as usize);
            match sem.acquire_owned().await {
                Ok(p) => Some(p),
                Err(_) => None,
            }
        } else {
            None
        };

        // 组装候选端点
        let endpoints = self.ordered_endpoints(&model);
        if endpoints.is_empty() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": "模型未配置有效上游地址 (base_url)" } })),
            )
                .into_response();
        }

        // 重写 model 字段为上游真实 model_id，并应用 compat + request_overrides + 视觉压缩
        let eff_compat = resolve_compat(&model.provider, &model.compat);
        if let Some(obj) = body.as_object_mut() {
            obj.insert("model".to_string(), json!(model.model_id));
            if kind == "chat_completions" {
                // max_tokens 字段名兼容转换
                if eff_compat.max_tokens_field == "max_completion_tokens" {
                    if let Some(mt) = obj.remove("max_tokens") {
                        obj.entry("max_completion_tokens").or_insert(mt);
                    }
                } else if let Some(mct) = obj.remove("max_completion_tokens") {
                    obj.entry("max_tokens").or_insert(mct);
                }
                if !eff_compat.supports_reasoning_effort {
                    obj.remove("reasoning_effort");
                }
                // 按服务商兼容协议透传单次会话选定的思考强度
                let req_thinking = attr.thinking_level.trim().to_ascii_lowercase();
                if model.supports_reasoning && !req_thinking.is_empty() {
                    match eff_compat.thinking_format.as_str() {
                        "zai" => {
                            let mode = if req_thinking == "off" { "disabled" } else { "enabled" };
                            obj.entry("thinking")
                                .or_insert_with(|| json!({ "type": mode }));
                        }
                        "qwen" => {
                            obj.entry("enable_thinking")
                                .or_insert_with(|| json!(req_thinking != "off"));
                        }
                        "qwen-chat-template" => {
                            obj.entry("chat_template_kwargs").or_insert_with(|| {
                                json!({ "enable_thinking": req_thinking != "off" })
                            });
                        }
                        "openrouter" => {
                            obj.remove("reasoning_effort");
                            if req_thinking != "off" {
                                obj.entry("reasoning")
                                    .or_insert_with(|| json!({ "effort": req_thinking }));
                            }
                        }
                        _ => {
                            if eff_compat.supports_reasoning_effort {
                                if req_thinking == "off" {
                                    obj.remove("reasoning_effort");
                                } else {
                                    obj.insert("reasoning_effort".to_string(), json!(req_thinking));
                                }
                            }
                        }
                    }
                }
                if !eff_compat.supports_store {
                    obj.remove("store");
                }
                if !eff_compat.supports_developer_role {
                    if let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) {
                        for m in msgs {
                            if m.get("role").and_then(Value::as_str) == Some("developer") {
                                if let Some(mo) = m.as_object_mut() {
                                    mo.insert("role".to_string(), json!("system"));
                                }
                            }
                        }
                    }
                }
                let is_stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
                if is_stream && eff_compat.supports_usage_in_streaming {
                    obj.entry("stream_options")
                        .or_insert_with(|| json!({ "include_usage": true }));
                }
            }
            for (k, v) in scrub_request_overrides(&model.request_overrides, kind) {
                obj.entry(k).or_insert(v);
            }
        }

        if kind == "chat_completions" {
            sanitize_chat_messages_vision(&mut body, model.supports_images);
        }

        let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let upstream_path = match kind {
            "responses" => "/responses",
            "embeddings" => "/embeddings",
            "rerank" => "/rerank",
            _ => "/chat/completions",
        };

        let mut last_err = String::new();
        let mut chosen_resp: Option<(reqwest::Response, String)> = None;

        for ep in &endpoints {
            let target = format!("{}{}", ep.url.trim_end_matches('/'), upstream_path);
            let mut rb = self
                .client
                .post(&target)
                .header(header::CONTENT_TYPE, "application/json")
                .json(&body);
            if !ep.api_key.is_empty() {
                rb = rb.bearer_auth(&ep.api_key);
            }
            match rb.send().await {
                Ok(resp) if resp.status().is_success() => {
                    chosen_resp = Some((resp, ep.url.clone()));
                    break;
                }
                Ok(resp) => {
                    let status = resp.status();
                    let err_txt = resp.text().await.unwrap_or_default();
                    let short: String = err_txt.trim().chars().take(400).collect();
                    last_err = format!("HTTP {} from {}: {}", status.as_u16(), ep.url, short);
                    // 仅对 429 / 5xx 标记冷却并尝试故障转移；4xx 参数错误直接透传返回
                    if status.as_u16() == 429 || status.is_server_error() {
                        self.mark_cooldown(&ep.url);
                        continue;
                    }
                    self.record_usage_bg(
                        &model,
                        &attr,
                        &ep.url,
                        0,
                        0,
                        0,
                        started.elapsed().as_millis() as i64,
                        "error",
                        &last_err,
                    );
                    return Response::builder()
                        .status(StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_REQUEST))
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(err_txt))
                        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
                }
                Err(err) => {
                    last_err = format!("{} 连接失败: {err}", ep.url);
                    self.mark_cooldown(&ep.url);
                }
            }
        }

        let Some((upstream_resp, ep_url)) = chosen_resp else {
            self.record_usage_bg(
                &model,
                &attr,
                "",
                0,
                0,
                0,
                started.elapsed().as_millis() as i64,
                "error",
                &last_err,
            );
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": format!("所有上游端点均不可用: {last_err}") } })),
            )
                .into_response();
        };

        if !is_stream {
            let status = StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let raw_bytes = upstream_resp.bytes().await.unwrap_or_default();
            let (inp, out, cached) = extract_usage_tokens(&raw_bytes);
            self.record_usage_bg(
                &model,
                &attr,
                &ep_url,
                inp,
                out,
                cached,
                started.elapsed().as_millis() as i64,
                if status.is_success() { "ok" } else { "error" },
                "",
            );
            return Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(raw_bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        }

        // 流式 SSE：实时执行 `<think>` / `thinking_prefill` / `delta.thinking` 归一化，并在流结束后写入 usage_ledger
        let gateway_clone = Arc::clone(self);
        let model_clone = model.clone();
        let prefill = model.thinking_prefill;
        let is_chat = kind == "chat_completions";

        let byte_stream = upstream_resp.bytes_stream().eventsource();
        let out_stream = async_stream_sse(
            byte_stream,
            is_chat,
            prefill,
            gateway_clone,
            model_clone,
            attr,
            ep_url,
            started,
        );

        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", HeaderValue::from_static("no"))
            .body(Body::from_stream(out_stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    }

    /// 供内部知识库流水线调用：批量生成向量（自动分批、故障转移并计量至 `ai.usage_ledger`）。
    pub async fn embed_texts(
        self: &Arc<Self>,
        model_id_or_name: &str,
        texts: &[String],
        attr: UsageAttribution,
    ) -> Result<(Vec<Vec<f32>>, usize, String), String> {
        if texts.is_empty() {
            return Ok((Vec::new(), 0, model_id_or_name.to_string()));
        }
        let model = self.lookup_model(model_id_or_name, "embeddings").await?;
        let mut all_vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        let mut detected_dim: usize = 0;

        for batch in texts.chunks(32) {
            let body = json!({
                "model": model.id,
                "input": batch,
                "encoding_format": "float"
            });
            let val = self.invoke_json("embeddings", &model, body, &attr).await?;
            let Some(data) = val.get("data").and_then(Value::as_array) else {
                return Err("Embedding 上游响应缺少 data 数组".to_string());
            };
            // 按 index 排序确保与输入顺序完全一致
            let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
            for (pos, item) in data.iter().enumerate() {
                let idx = item
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(pos);
                let vec_vals = item
                    .get("embedding")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "Embedding 响应项缺少 embedding 浮点数组".to_string())?;
                let mut vec_f32 = Vec::with_capacity(vec_vals.len());
                for x in vec_vals {
                    vec_f32.push(x.as_f64().unwrap_or(0.0) as f32);
                }
                if detected_dim == 0 && !vec_f32.is_empty() {
                    detected_dim = vec_f32.len();
                }
                indexed.push((idx, vec_f32));
            }
            indexed.sort_by_key(|(idx, _)| *idx);
            if indexed.len() != batch.len() {
                return Err(format!(
                    "Embedding 返回数量({})与输入批次({})不匹配",
                    indexed.len(),
                    batch.len()
                ));
            }
            for (_, v) in indexed {
                all_vectors.push(v);
            }
        }
        Ok((all_vectors, detected_dim, model.id))
    }

    /// 供内部知识库混合检索调用：使用 Rerank 模型对候选文档重排，返回 `(doc_index, score)` 降序列表。
    pub async fn rerank_documents(
        self: &Arc<Self>,
        model_id_or_name: &str,
        query: &str,
        documents: &[String],
        top_n: usize,
        attr: UsageAttribution,
    ) -> Result<Vec<(usize, f64)>, String> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let model = self.lookup_model(model_id_or_name, "rerank").await?;
        let body = json!({
            "model": model.id,
            "query": query,
            "documents": documents,
            "top_n": top_n.clamp(1, documents.len()),
            "return_documents": false
        });
        let val = self.invoke_json("rerank", &model, body, &attr).await?;
        let list = val
            .get("results")
            .or_else(|| val.get("data"))
            .and_then(Value::as_array)
            .ok_or_else(|| "Rerank 上游响应缺少 results/data 数组".to_string())?;
        let mut out: Vec<(usize, f64)> = Vec::with_capacity(list.len());
        for (pos, item) in list.iter().enumerate() {
            let idx = item
                .get("index")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .unwrap_or(pos);
            let score = item
                .get("relevance_score")
                .or_else(|| item.get("score"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            if idx < documents.len() {
                out.push((idx, score));
            }
        }
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(out)
    }

    /// 供内部知识库摘要 / VLM 图片理解调用：发送非流式文本或图文 Chat 请求并计量。
    pub async fn complete_text(
        self: &Arc<Self>,
        model_id_or_name: &str,
        system_prompt: &str,
        user_text: &str,
        images: &[(String, String)], // (mime_type, base64_data)
        max_tokens: u32,
        attr: UsageAttribution,
    ) -> Result<String, String> {
        let model = self.lookup_model(model_id_or_name, "chat_completions").await?;
        let mut messages: Vec<Value> = Vec::new();
        if !system_prompt.trim().is_empty() {
            messages.push(json!({ "role": "system", "content": system_prompt.trim() }));
        }
        if images.is_empty() {
            messages.push(json!({ "role": "user", "content": user_text }));
        } else {
            if !model.supports_images {
                return Err(format!("所选模型 `{}` 未启用视觉能力 (supports_images=false)", model.name));
            }
            let mut parts: Vec<Value> = Vec::with_capacity(images.len() + 1);
            parts.push(json!({ "type": "text", "text": user_text }));
            for (mime, b64) in images {
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:{mime};base64,{b64}") }
                }));
            }
            messages.push(json!({ "role": "user", "content": parts }));
        }
        let body = json!({
            "model": model.id,
            "messages": messages,
            "stream": false,
            "max_tokens": max_tokens.clamp(64, 4096),
            "temperature": 0.2
        });
        let val = self
            .invoke_json("chat_completions", &model, body, &attr)
            .await?;
        let content = val["choices"][0]["message"]["content"]
            .as_str()
            .or_else(|| val["output_text"].as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        Ok(content)
    }

    /// 内部非流式 JSON 调用核心（共享端点故障转移、并发限流、兼容字段重写与用量记账）。
    async fn invoke_json(
        self: &Arc<Self>,
        kind: &str,
        model: &AiModelRecord,
        mut body: Value,
        attr: &UsageAttribution,
    ) -> Result<Value, String> {
        let started = Instant::now();
        let _permit = if model.max_concurrency > 0 {
            let sem = self.get_semaphore(&model.id, model.max_concurrency as usize);
            sem.acquire_owned().await.ok()
        } else {
            None
        };

        let endpoints = self.ordered_endpoints(model);
        if endpoints.is_empty() {
            return Err("模型未配置有效上游地址 (base_url)".to_string());
        }

        let eff_compat = resolve_compat(&model.provider, &model.compat);
        if let Some(obj) = body.as_object_mut() {
            obj.insert("model".to_string(), json!(model.model_id));
            if kind == "chat_completions" {
                if eff_compat.max_tokens_field == "max_completion_tokens" {
                    if let Some(mt) = obj.remove("max_tokens") {
                        obj.entry("max_completion_tokens").or_insert(mt);
                    }
                }
                if !eff_compat.supports_store {
                    obj.remove("store");
                }
            }
            for (k, v) in scrub_request_overrides(&model.request_overrides, kind) {
                obj.entry(k).or_insert(v);
            }
        }
        if kind == "chat_completions" {
            sanitize_chat_messages_vision(&mut body, model.supports_images);
        }

        let upstream_path = match kind {
            "embeddings" => "/embeddings",
            "rerank" => "/rerank",
            _ => "/chat/completions",
        };

        let mut last_err = String::new();
        for ep in &endpoints {
            let target = format!("{}{}", ep.url.trim_end_matches('/'), upstream_path);
            let mut rb = self
                .client
                .post(&target)
                .timeout(Duration::from_secs(90))
                .header(header::CONTENT_TYPE, "application/json")
                .json(&body);
            if !ep.api_key.is_empty() {
                rb = rb.bearer_auth(&ep.api_key);
            }
            match rb.send().await {
                Ok(resp) if resp.status().is_success() => {
                    let raw = resp.bytes().await.unwrap_or_default();
                    let (inp, out, cached) = extract_usage_tokens(&raw);
                    self.record_usage_bg(
                        model,
                        attr,
                        &ep.url,
                        inp,
                        out,
                        cached,
                        started.elapsed().as_millis() as i64,
                        "ok",
                        "",
                    );
                    return serde_json::from_slice::<Value>(&raw)
                        .map_err(|e| format!("解析上游 JSON 失败: {e}"));
                }
                Ok(resp) => {
                    let status = resp.status();
                    let err_txt = resp.text().await.unwrap_or_default();
                    let short: String = err_txt.trim().chars().take(360).collect();
                    last_err = format!("HTTP {} from {}: {}", status.as_u16(), ep.url, short);
                    if status.as_u16() == 429 || status.is_server_error() {
                        self.mark_cooldown(&ep.url);
                        continue;
                    }
                    self.record_usage_bg(
                        model,
                        attr,
                        &ep.url,
                        0,
                        0,
                        0,
                        started.elapsed().as_millis() as i64,
                        "error",
                        &last_err,
                    );
                    return Err(last_err);
                }
                Err(err) => {
                    last_err = format!("{} 连接失败: {err}", ep.url);
                    self.mark_cooldown(&ep.url);
                }
            }
        }

        self.record_usage_bg(
            model,
            attr,
            "",
            0,
            0,
            0,
            started.elapsed().as_millis() as i64,
            "error",
            &last_err,
        );
        Err(format!("所有上游端点均不可用: {last_err}"))
    }

    async fn lookup_model(&self, requested: &str, kind: &str) -> Result<AiModelRecord, String> {
        let want_type = match kind {
            "embeddings" => "embedding",
            "rerank" => "rerank",
            _ => "chat",
        };
        if !requested.is_empty() {
            if let Ok(m) = self.store.get_model(requested).await {
                if m.is_enabled {
                    return Ok(m);
                }
            }
            if let Ok(m) = self.store.get_model_by_name(requested).await {
                if m.is_enabled {
                    return Ok(m);
                }
            }
        }
        let all = self.store.list_models().await.map_err(|e| e.to_string())?;
        if let Some(m) = all
            .iter()
            .find(|m| m.is_enabled && m.model_type == want_type && m.is_default)
        {
            return Ok(m.clone());
        }
        if let Some(m) = all
            .into_iter()
            .find(|m| m.is_enabled && m.model_type == want_type)
        {
            return Ok(m);
        }
        Err(format!("未找到已启用的 `{want_type}` 类型模型 `{requested}`"))
    }

    fn ordered_endpoints(&self, model: &AiModelRecord) -> Vec<ResolvedEndpoint> {
        let preset = presets::find_preset(&model.provider);
        let main_key = decrypt_secret(
            &self.secret_key,
            &model.api_key_ciphertext,
            &model.api_key_nonce,
        )
        .unwrap_or_default();
        let main_url = if model.base_url.trim().is_empty() {
            preset.base_url.to_string()
        } else {
            model.base_url.trim().trim_end_matches('/').to_string()
        };

        let mut all: Vec<ResolvedEndpoint> = Vec::new();
        if !main_url.is_empty() {
            all.push(ResolvedEndpoint {
                url: main_url,
                api_key: main_key.clone(),
                weight: 100,
            });
        }
        for ep in &model.endpoints {
            let u = ep.url.trim().trim_end_matches('/').to_string();
            if u.is_empty() {
                continue;
            }
            let k = if !ep.api_key_ciphertext.is_empty() {
                decrypt_secret(&self.secret_key, &ep.api_key_ciphertext, &ep.api_key_nonce)
                    .unwrap_or_else(|_| main_key.clone())
            } else {
                main_key.clone()
            };
            all.push(ResolvedEndpoint {
                url: u,
                api_key: k,
                weight: ep.weight.max(1),
            });
        }

        if all.len() <= 1 {
            return all;
        }

        if model.endpoint_strategy == "balanced" {
            // 按权重展开轮询池，使高权重端点承担更多流量
            let mut weighted_indices: Vec<usize> = Vec::new();
            for (i, ep) in all.iter().enumerate() {
                let copies = (ep.weight.clamp(1, 100) / 10).max(1) as usize;
                for _ in 0..copies {
                    weighted_indices.push(i);
                }
            }
            if !weighted_indices.is_empty() {
                let pick = weighted_indices
                    [self.rr_counter.fetch_add(1, Ordering::Relaxed) % weighted_indices.len()];
                all.rotate_left(pick);
            }
        }

        let now = Instant::now();
        let cooldowns = self.cooldowns.read().unwrap();
        let mut healthy = Vec::new();
        let mut cooling = Vec::new();
        for ep in all {
            if cooldowns
                .get(&ep.url)
                .map(|until| *until > now)
                .unwrap_or(false)
            {
                cooling.push(ep);
            } else {
                healthy.push(ep);
            }
        }
        healthy.extend(cooling);
        healthy
    }

    fn mark_cooldown(&self, url: &str) {
        self.cooldowns
            .write()
            .unwrap()
            .insert(url.to_string(), Instant::now() + ENDPOINT_COOLDOWN);
    }

    fn get_semaphore(&self, model_id: &str, limit: usize) -> Arc<Semaphore> {
        let mut guard = self.semaphores.write().unwrap();
        if let Some((cap, sem)) = guard.get(model_id) {
            if *cap == limit {
                return Arc::clone(sem);
            }
        }
        let sem = Arc::new(Semaphore::new(limit.max(1)));
        guard.insert(model_id.to_string(), (limit, Arc::clone(&sem)));
        sem
    }

    #[allow(clippy::too_many_arguments)]
    fn record_usage_bg(
        &self,
        model: &AiModelRecord,
        attr: &UsageAttribution,
        endpoint_url: &str,
        input_tokens: i64,
        output_tokens: i64,
        cached_tokens: i64,
        latency_ms: i64,
        status: &str,
        error_message: &str,
    ) {
        let cost = (input_tokens as f64 / 1_000_000.0) * model.input_price_per_1m
            + (output_tokens as f64 / 1_000_000.0) * model.output_price_per_1m;
        let entry = UsageLedgerEntry {
            id: 0,
            user_id: attr.user_id.clone(),
            username: attr.username.clone(),
            session_id: attr.session_id.clone(),
            project_id: attr.project_id.clone(),
            model_id: model.id.clone(),
            model_name: model.name.clone(),
            provider: model.provider.clone(),
            endpoint_url: endpoint_url.to_string(),
            input_tokens,
            output_tokens,
            cached_tokens,
            estimated_cost_usd: cost,
            latency_ms,
            status: status.to_string(),
            error_message: error_message.chars().take(500).collect(),
            created_at: Utc::now(),
        };
        let store = Arc::clone(&self.store);
        tokio::spawn(async move {
            let _ = store.record_usage(entry).await;
        });
    }
}

fn extract_usage_tokens(raw: &[u8]) -> (i64, i64, i64) {
    let Ok(v) = serde_json::from_slice::<Value>(raw) else {
        return (0, 0, 0);
    };
    extract_usage_from_value(&v)
}

fn extract_usage_from_value(v: &Value) -> (i64, i64, i64) {
    let u = &v["usage"];
    let inp = u["prompt_tokens"]
        .as_i64()
        .or_else(|| u["input_tokens"].as_i64())
        .unwrap_or(0);
    let out = u["completion_tokens"]
        .as_i64()
        .or_else(|| u["output_tokens"].as_i64())
        .unwrap_or(0);
    let cached = u["prompt_tokens_details"]["cached_tokens"]
        .as_i64()
        .or_else(|| u["input_tokens_details"]["cached_tokens"].as_i64())
        .unwrap_or(0);
    (inp, out, cached)
}

#[allow(clippy::too_many_arguments)]
fn async_stream_sse<S, E>(
    mut upstream: S,
    is_chat: bool,
    prefill: bool,
    gateway: Arc<ModelGateway>,
    model: AiModelRecord,
    attr: UsageAttribution,
    ep_url: String,
    started: Instant,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: futures_util::Stream<Item = Result<eventsource_stream::Event, E>> + Unpin + Send + 'static,
    E: std::fmt::Display + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        let mut parser = ThinkingContentParser::new(prefill);
        let mut inp_tokens = 0i64;
        let mut out_tokens = 0i64;
        let mut cached_tokens = 0i64;
        let mut err_msg = String::new();

        while let Some(item) = upstream.next().await {
            match item {
                Ok(evt) => {
                    let data = evt.data;
                    if data.trim() == "[DONE]" {
                        let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                        break;
                    }
                    if let Ok(val) = serde_json::from_str::<Value>(&data) {
                        let (i, o, c) = extract_usage_from_value(&val);
                        if i > 0 || o > 0 {
                            inp_tokens = i;
                            out_tokens = o;
                            cached_tokens = c;
                        }
                        let frames = if is_chat {
                            normalize_sse_chat_chunk_frames(val, &mut parser)
                        } else {
                            vec![val]
                        };
                        let mut closed = false;
                        for out_val in frames {
                            let mut frame = String::new();
                            if !evt.event.is_empty() && evt.event != "message" {
                                frame.push_str("event: ");
                                frame.push_str(&evt.event);
                                frame.push('\n');
                            }
                            frame.push_str("data: ");
                            frame.push_str(&out_val.to_string());
                            frame.push_str("\n\n");
                            if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                                closed = true;
                                break;
                            }
                        }
                        if closed {
                            break;
                        }
                    } else {
                        let frame = format!("data: {data}\n\n");
                        if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                            break;
                        }
                    }
                }
                Err(e) => {
                    err_msg = e.to_string();
                    break;
                }
            }
        }

        gateway.record_usage_bg(
            &model,
            &attr,
            &ep_url,
            inp_tokens,
            out_tokens,
            cached_tokens,
            started.elapsed().as_millis() as i64,
            if err_msg.is_empty() { "ok" } else { "error" },
            &err_msg,
        );
    });
    tokio_stream::wrappers::ReceiverStream::new(rx)
}
