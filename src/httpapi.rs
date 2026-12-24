//! `testx-ai` HTTP API 路由层：
//! - `GET /healthz`
//! - 内部 OpenAI 兼容 Model Gateway：`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`
//! - 管理员配置接口：`/api/v1/ai/admin/*`（模型预设/CRUD/生效预览/纯内存探测、Agent 配置、共享技能、共享 HTTP MCP、用量台账）
//! - 智测工作台接口：`/api/v1/ai/workspace/*`（引导、偏好、项目、会话、SSE、Prompt/Steer/Abort/UI-Response、树回溯/分叉/克隆/导出、审批联动、个人技能、个人 HTTP MCP、附件）

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, Request, State};
use axum::http::header::{self, HeaderValue};
use axum::http::{HeaderMap, Response, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{delete, get, post, put};
use axum::{Extension, Json, Router};
use chrono::Utc;
use futures_util::stream;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;
use uuid::Uuid;

use crate::attachments::AttachmentService;
use crate::crypto::encrypt_secret;
use crate::domain::*;
use crate::gateway::presets::{build_call_preview, find_preset, provider_presets};
use crate::gateway::{ModelGateway, ProbeDraftRequest, UsageAttribution};
use crate::knowledge::KnowledgeService;
use crate::mcp_client::{decode_headers, validate_mcp_url, RemoteMcpClient};
use crate::skills::{parse_skill_zip, sanitize_slug};
use crate::store::{AiStore, StoreError};
use crate::testx_client::TestXCoreClient;
use crate::workspace::{PromptRequest, WorkspaceOrchestrator};

#[derive(Clone)]
pub struct AppState {
    pub store: Arc<dyn AiStore>,
    pub gateway: Arc<ModelGateway>,
    pub orchestrator: Arc<WorkspaceOrchestrator>,
    pub attachments: Arc<AttachmentService>,
    pub knowledge: Arc<KnowledgeService>,
    pub core_client: TestXCoreClient,
    pub mcp_client: RemoteMcpClient,
    pub internal_token: String,
    pub secret_key: String,
}

type ApiResult<T> = Result<T, (StatusCode, Json<Value>)>;

fn err_resp(status: StatusCode, detail: impl Into<String>) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({ "ok": false, "detail": detail.into() })),
    )
}

fn map_store_err(e: StoreError) -> (StatusCode, Json<Value>) {
    match e {
        StoreError::NotFound => err_resp(StatusCode::NOT_FOUND, "资源不存在"),
        StoreError::Conflict(m) => err_resp(StatusCode::CONFLICT, m),
        StoreError::Other(m) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, m),
    }
}

pub fn build_router(state: AppState) -> Router {
    let gateway_routes = Router::new()
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/responses", post(v1_responses))
        .route("/v1/embeddings", post(v1_embeddings))
        .route("/v1/rerank", post(v1_rerank));

    let admin_routes = Router::new()
        .route("/api/v1/ai/admin/models/providers", get(admin_model_providers))
        .route("/api/v1/ai/admin/models/resolve", post(admin_model_resolve))
        .route("/api/v1/ai/admin/models/probe-draft", post(admin_model_probe_draft))
        .route("/api/v1/ai/admin/models", get(admin_list_models).post(admin_create_model))
        .route(
            "/api/v1/ai/admin/models/{id}",
            put(admin_update_model).delete(admin_delete_model),
        )
        .route("/api/v1/ai/admin/agent", get(admin_get_agent).put(admin_save_agent))
        .route("/api/v1/ai/admin/skills", get(admin_list_skills).post(admin_upsert_skill))
        .route("/api/v1/ai/admin/skills/upload", post(admin_upload_skill_zip))
        .route(
            "/api/v1/ai/admin/skills/{id}",
            put(admin_update_skill).delete(admin_delete_skill),
        )
        .route("/api/v1/ai/admin/mcp", get(admin_list_mcp).post(admin_upsert_mcp))
        .route("/api/v1/ai/admin/mcp/probe-draft", post(admin_probe_mcp_draft))
        .route("/api/v1/ai/admin/mcp/{id}/probe", post(admin_probe_mcp_saved))
        .route(
            "/api/v1/ai/admin/mcp/{id}",
            put(admin_update_mcp).delete(admin_delete_mcp),
        )
        .route("/api/v1/ai/admin/usage", get(admin_usage_summary));

    let workspace_routes = Router::new()
        .route("/api/v1/ai/workspace/bootstrap", get(ws_bootstrap))
        .route("/api/v1/ai/workspace/prefs", get(ws_get_prefs).put(ws_save_prefs))
        .route(
            "/api/v1/ai/workspace/projects",
            get(ws_list_projects).post(ws_create_project),
        )
        .route(
            "/api/v1/ai/workspace/projects/{id}",
            put(ws_update_project).delete(ws_delete_project),
        )
        .route(
            "/api/v1/ai/workspace/sessions",
            get(ws_list_sessions).post(ws_create_session),
        )
        .route(
            "/api/v1/ai/workspace/sessions/{id}",
            get(ws_get_session).patch(ws_patch_session).delete(ws_delete_session),
        )
        .route("/api/v1/ai/workspace/sessions/{id}/events", get(ws_session_events))
        .route("/api/v1/ai/workspace/sessions/{id}/prompt", post(ws_session_prompt))
        .route("/api/v1/ai/workspace/sessions/{id}/steer", post(ws_session_steer))
        .route("/api/v1/ai/workspace/sessions/{id}/abort", post(ws_session_abort))
        .route(
            "/api/v1/ai/workspace/sessions/{id}/ui-response",
            post(ws_session_ui_response),
        )
        .route("/api/v1/ai/workspace/sessions/{id}/rewind", post(ws_session_rewind))
        .route("/api/v1/ai/workspace/sessions/{id}/fork", post(ws_session_fork))
        .route("/api/v1/ai/workspace/sessions/{id}/clone", post(ws_session_clone))
        .route("/api/v1/ai/workspace/sessions/{id}/compact", post(ws_session_compact))
        .route("/api/v1/ai/workspace/sessions/{id}/export", get(ws_session_export))
        .route(
            "/api/v1/ai/workspace/sessions/{id}/share",
            post(ws_session_share_create).delete(ws_session_share_revoke),
        )
        .route(
            "/api/v1/ai/workspace/sessions/{id}/entries/{entry_id}/images/{index}",
            get(ws_session_entry_image),
        )
        .route(
            "/api/v1/ai/workspace/sessions/{id}/actions/{audit_id}",
            get(ws_action_get),
        )
        .route(
            "/api/v1/ai/workspace/sessions/{id}/actions/{audit_id}/resolve",
            post(ws_action_resolve),
        )
        .route(
            "/api/v1/ai/workspace/sessions/{id}/actions/{audit_id}/confirm",
            post(ws_action_confirm),
        )
        .route(
            "/api/v1/ai/workspace/sessions/{id}/actions/{audit_id}/cancel",
            post(ws_action_cancel),
        )
        .route(
            "/api/v1/ai/workspace/sessions/{id}/actions/{audit_id}/retry-failed",
            post(ws_action_retry_failed),
        )
        .route("/api/v1/ai/workspace/skills", get(ws_list_skills).post(ws_upsert_user_skill))
        .route("/api/v1/ai/workspace/skills/upload", post(ws_upload_user_skill_zip))
        .route(
            "/api/v1/ai/workspace/skills/{id}",
            put(ws_update_user_skill).delete(ws_delete_user_skill),
        )
        .route("/api/v1/ai/workspace/mcp", get(ws_list_mcp).post(ws_upsert_user_mcp))
        .route("/api/v1/ai/workspace/mcp/probe-draft", post(ws_probe_user_mcp_draft))
        .route(
            "/api/v1/ai/workspace/mcp/{id}",
            put(ws_update_user_mcp).delete(ws_delete_user_mcp),
        )
        .route(
            "/api/v1/ai/workspace/attachments",
            get(ws_list_attachments).post(ws_upload_attachment),
        )
        .route(
            "/api/v1/ai/workspace/attachments/{id}/content",
            get(ws_attachment_content),
        )
        .route(
            "/api/v1/ai/workspace/attachments/{id}",
            delete(ws_delete_attachment),
        );

    let public_share_routes = Router::new()
        .route("/api/v1/ai/public/shares/{token}", get(public_share_get))
        .route(
            "/api/v1/ai/public/shares/{token}/export",
            get(public_share_export),
        )
        .route(
            "/api/v1/ai/public/shares/{token}/entries/{entry_id}/images/{index}",
            get(public_share_entry_image),
        )
        .route(
            "/api/v1/ai/public/shares/{token}/attachments/{id}/content",
            get(public_share_attachment_content),
        );

    Router::new()
        .route("/healthz", get(healthz))
        .merge(gateway_routes)
        .merge(admin_routes)
        .merge(workspace_routes)
        .merge(public_share_routes)
        .merge(crate::knowledge::httpapi::knowledge_routes())
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            internal_auth_middleware,
        ))
        .with_state(state)
}

async fn healthz() -> Json<Value> {
    Json(json!({ "status": "ok", "service": "testx-ai" }))
}

fn read_hdr(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim()
        .to_string()
}

async fn internal_auth_middleware(
    State(state): State<AppState>,
    mut req: Request,
    next: Next,
) -> Response<Body> {
    let path = req.uri().path().to_string();
    if path == "/healthz" {
        return next.run(req).await;
    }

    if !state.internal_token.is_empty() {
        let got_header = read_hdr(req.headers(), "x-testx-internal-token");
        let got_bearer = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .unwrap_or("")
            .trim()
            .to_string();
        if got_header != state.internal_token && got_bearer != state.internal_token {
            return err_resp(StatusCode::UNAUTHORIZED, "缺少有效的内部服务令牌").into_response();
        }
    }

    let user_id = {
        let u = read_hdr(req.headers(), "x-testx-user-id");
        if u.is_empty() {
            "default-admin".to_string()
        } else {
            u
        }
    };
    let username = {
        let u = read_hdr(req.headers(), "x-testx-username");
        if u.is_empty() {
            "admin".to_string()
        } else {
            u
        }
    };
    let is_superuser = read_hdr(req.headers(), "x-testx-is-superuser").eq_ignore_ascii_case("true");
    let delegated_auth = {
        let d = read_hdr(req.headers(), "x-testx-delegated-auth");
        if d.is_empty() { None } else { Some(d) }
    };

    if path.starts_with("/api/v1/ai/admin") && !is_superuser {
        return err_resp(StatusCode::FORBIDDEN, "仅管理员可访问 AI 配置接口").into_response();
    }

    req.extensions_mut().insert(RequestIdentity {
        user_id,
        username,
        is_superuser,
        delegated_auth,
    });
    next.run(req).await
}

// ---------------- Internal OpenAI-compatible Model Gateway (/v1/*) ----------------

fn attribution_from_headers(headers: &HeaderMap) -> UsageAttribution {
    let get = |k: &str| {
        headers
            .get(k)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .trim()
            .to_string()
    };
    UsageAttribution {
        user_id: get("x-ai-user-id"),
        username: get("x-ai-username"),
        session_id: get("x-ai-session-id"),
        project_id: get("x-ai-project-id"),
        thinking_level: get("x-ai-thinking-level"),
    }
}

async fn v1_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response<Body> {
    state
        .gateway
        .proxy_openai("chat_completions", body, attribution_from_headers(&headers))
        .await
}

async fn v1_responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response<Body> {
    state
        .gateway
        .proxy_openai("responses", body, attribution_from_headers(&headers))
        .await
}

async fn v1_embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response<Body> {
    state
        .gateway
        .proxy_openai("embeddings", body, attribution_from_headers(&headers))
        .await
}

async fn v1_rerank(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response<Body> {
    state
        .gateway
        .proxy_openai("rerank", body, attribution_from_headers(&headers))
        .await
}

// ---------------- Admin Models / Agent / Skills / MCP / Usage ----------------

async fn admin_model_providers() -> Json<Value> {
    Json(json!({ "providers": provider_presets() }))
}

#[derive(Debug, Deserialize)]
struct ResolveModelPreviewRequest {
    provider: String,
    #[serde(default = "def_chat")]
    model_type: String,
    #[serde(default = "def_wire")]
    wire_api: String,
    #[serde(default)]
    base_url: String,
    #[serde(default)]
    model_id: String,
    #[serde(default)]
    compat: Map<String, Value>,
    #[serde(default)]
    request_overrides: Map<String, Value>,
    #[serde(default)]
    thinking_prefill: bool,
}

fn def_chat() -> String {
    "chat".into()
}
fn def_wire() -> String {
    "chat_completions".into()
}

async fn admin_model_resolve(Json(req): Json<ResolveModelPreviewRequest>) -> Json<Value> {
    Json(build_call_preview(
        &req.provider,
        &req.model_type,
        &req.wire_api,
        &req.base_url,
        &req.model_id,
        &req.compat,
        &req.request_overrides,
        req.thinking_prefill,
    ))
}

async fn admin_model_probe_draft(
    State(state): State<AppState>,
    Json(req): Json<ProbeDraftRequest>,
) -> Json<Value> {
    let res = state.gateway.probe_draft(&req).await;
    Json(json!(res))
}

async fn admin_list_models(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let items = state.store.list_models().await.map_err(map_store_err)?;
    Ok(Json(json!({ "items": items })))
}

#[derive(Debug, Deserialize)]
struct UpsertModelRequest {
    pub name: String,
    #[serde(default = "def_custom")]
    pub provider: String,
    #[serde(default = "def_chat")]
    pub model_type: String,
    pub model_id: String,
    #[serde(default = "def_wire")]
    pub wire_api: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub clear_api_key: bool,
    #[serde(default)]
    pub endpoints: Vec<ModelEndpointConfig>,
    #[serde(default = "def_failover")]
    pub endpoint_strategy: String,
    #[serde(default)]
    pub compat: Map<String, Value>,
    #[serde(default)]
    pub request_overrides: Map<String, Value>,
    #[serde(default)]
    pub supports_images: bool,
    #[serde(default = "def_true")]
    pub supports_reasoning: bool,
    #[serde(default)]
    pub thinking_prefill: bool,
    #[serde(default)]
    pub thinking_levels: Option<Vec<String>>,
    #[serde(default)]
    pub default_thinking_level: Option<String>,
    #[serde(default = "def_ctx")]
    pub context_window: i32,
    #[serde(default = "def_max_tok")]
    pub max_tokens: i32,
    #[serde(default)]
    pub input_price_per_1m: f64,
    #[serde(default)]
    pub output_price_per_1m: f64,
    #[serde(default)]
    pub is_default: bool,
    #[serde(default = "def_true")]
    pub is_enabled: bool,
    #[serde(default)]
    pub max_concurrency: i32,
}

fn def_custom() -> String {
    "custom".into()
}
fn def_failover() -> String {
    "failover".into()
}
fn def_true() -> bool {
    true
}
fn def_ctx() -> i32 {
    128000
}
fn def_max_tok() -> i32 {
    8192
}

async fn save_model_inner(
    state: &AppState,
    existing: Option<AiModelRecord>,
    req: UpsertModelRequest,
) -> ApiResult<AiModelRecord> {
    if req.name.trim().is_empty() || req.model_id.trim().is_empty() {
        return Err(err_resp(StatusCode::BAD_REQUEST, "模型名称与模型标识不能为空"));
    }
    let (api_key_ct, api_key_nonce) = if req.clear_api_key {
        (String::new(), String::new())
    } else if let Some(plain) = req.api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        encrypt_secret(&state.secret_key, plain)
            .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    } else if let Some(ref ex) = existing {
        (ex.api_key_ciphertext.clone(), ex.api_key_nonce.clone())
    } else {
        (String::new(), String::new())
    };

    let mut endpoints = Vec::with_capacity(req.endpoints.len());
    for (idx, mut ep) in req.endpoints.into_iter().enumerate() {
        if let Some(plain) = ep.api_key.take().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            let (ct, nonce) = encrypt_secret(&state.secret_key, &plain)
                .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            ep.api_key_ciphertext = ct;
            ep.api_key_nonce = nonce;
            ep.has_api_key = true;
        } else if let Some(prev) = existing.as_ref().and_then(|ex| ex.endpoints.get(idx)) {
            if prev.url == ep.url {
                ep.api_key_ciphertext = prev.api_key_ciphertext.clone();
                ep.api_key_nonce = prev.api_key_nonce.clone();
                ep.has_api_key = !ep.api_key_ciphertext.is_empty();
            }
        }
        endpoints.push(ep);
    }

    let provider_key = req.provider.trim().to_ascii_lowercase();
    let preset = find_preset(&provider_key);
    let raw_levels = req
        .thinking_levels
        .or_else(|| existing.as_ref().map(|e| e.thinking_levels.clone()))
        .unwrap_or_else(|| {
            preset
                .thinking_levels
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        });
    let thinking_levels = normalize_thinking_levels(&raw_levels, req.supports_reasoning);
    let raw_default_thinking = req
        .default_thinking_level
        .as_deref()
        .or_else(|| existing.as_ref().map(|e| e.default_thinking_level.as_str()))
        .unwrap_or(preset.default_thinking_level);
    let default_thinking_level = normalize_default_thinking_level(
        raw_default_thinking,
        &thinking_levels,
        req.supports_reasoning,
    );

    let now = Utc::now();
    let rec = AiModelRecord {
        id: existing
            .as_ref()
            .map(|e| e.id.clone())
            .unwrap_or_else(|| Uuid::new_v4().to_string()),
        name: req.name.trim().to_string(),
        provider: provider_key,
        model_type: req.model_type.trim().to_ascii_lowercase(),
        model_id: req.model_id.trim().to_string(),
        wire_api: req.wire_api.trim().to_ascii_lowercase(),
        base_url: req.base_url.trim().trim_end_matches('/').to_string(),
        has_api_key: !api_key_ct.is_empty(),
        api_key_ciphertext: api_key_ct,
        api_key_nonce,
        endpoints,
        endpoint_strategy: req.endpoint_strategy,
        compat: req.compat,
        request_overrides: req.request_overrides,
        supports_images: req.supports_images,
        supports_reasoning: req.supports_reasoning,
        thinking_prefill: req.thinking_prefill,
        thinking_levels,
        default_thinking_level,
        context_window: req.context_window.max(2048),
        max_tokens: req.max_tokens.max(256),
        input_price_per_1m: req.input_price_per_1m.max(0.0),
        output_price_per_1m: req.output_price_per_1m.max(0.0),
        is_default: req.is_default,
        is_enabled: req.is_enabled,
        max_concurrency: req.max_concurrency.max(0),
        created_at: existing.as_ref().map(|e| e.created_at).unwrap_or(now),
        updated_at: now,
    };

    state.store.upsert_model(rec).await.map_err(map_store_err)
}

async fn admin_create_model(
    State(state): State<AppState>,
    Json(req): Json<UpsertModelRequest>,
) -> ApiResult<Json<AiModelRecord>> {
    Ok(Json(save_model_inner(&state, None, req).await?))
}

async fn admin_update_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<UpsertModelRequest>,
) -> ApiResult<Json<AiModelRecord>> {
    let existing = state.store.get_model(&id).await.map_err(map_store_err)?;
    Ok(Json(save_model_inner(&state, Some(existing), req).await?))
}

async fn admin_delete_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    state.store.delete_model(&id).await.map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn admin_get_agent(State(state): State<AppState>) -> ApiResult<Json<WorkspaceAgentConfig>> {
    let cfg = state.store.get_agent_config().await.map_err(map_store_err)?;
    Ok(Json(cfg))
}

async fn admin_save_agent(
    State(state): State<AppState>,
    Json(mut cfg): Json<WorkspaceAgentConfig>,
) -> ApiResult<Json<WorkspaceAgentConfig>> {
    cfg.default_permission_mode = normalize_permission_mode(&cfg.default_permission_mode);
    cfg.max_tool_turns = cfg.max_tool_turns.clamp(1, MAX_TOOL_TURNS_UPPER);
    cfg.tool_timeout_secs = cfg.tool_timeout_secs.clamp(10, MAX_TOOL_TIMEOUT_SECS_UPPER);
    let saved = state
        .store
        .save_agent_config(cfg)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

#[derive(Debug, Deserialize)]
struct UpsertSkillRequest {
    #[serde(default)]
    slug: String,
    name: String,
    #[serde(default)]
    description: String,
    content: String,
    #[serde(default)]
    files: BTreeMap<String, String>,
    #[serde(default = "def_true")]
    is_enabled: bool,
}

async fn admin_list_skills(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let items = state.store.list_global_skills().await.map_err(map_store_err)?;
    Ok(Json(json!({ "items": items })))
}

async fn admin_upsert_skill(
    State(state): State<AppState>,
    Json(req): Json<UpsertSkillRequest>,
) -> ApiResult<Json<SkillRecord>> {
    if req.name.trim().is_empty() || req.content.trim().is_empty() {
        return Err(err_resp(StatusCode::BAD_REQUEST, "技能名称与正文不能为空"));
    }
    let slug = sanitize_slug(if req.slug.trim().is_empty() {
        &req.name
    } else {
        &req.slug
    });
    let saved = state
        .store
        .upsert_global_skill(SkillRecord {
            id: Uuid::new_v4().to_string(),
            user_id: None,
            slug,
            name: req.name.trim().to_string(),
            description: req.description.trim().to_string(),
            content: req.content,
            files: req.files,
            is_builtin: false,
            is_enabled: req.is_enabled,
            scope: "global".into(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn admin_update_skill(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<UpsertSkillRequest>,
) -> ApiResult<Json<SkillRecord>> {
    let mut existing = state.store.get_global_skill(&id).await.map_err(map_store_err)?;
    existing.name = req.name.trim().to_string();
    existing.description = req.description.trim().to_string();
    existing.content = req.content;
    if !req.files.is_empty() {
        existing.files = req.files;
    }
    existing.is_enabled = req.is_enabled;
    let saved = state
        .store
        .upsert_global_skill(existing)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn admin_delete_skill(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let existing = state.store.get_global_skill(&id).await.map_err(map_store_err)?;
    if existing.is_builtin {
        return Err(err_resp(StatusCode::BAD_REQUEST, "内置核心技能不支持删除，可切换停用"));
    }
    state
        .store
        .delete_global_skill(&id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn read_first_multipart_bytes(mut mp: Multipart) -> Result<(String, String, Vec<u8>), String> {
    while let Some(field) = mp.next_field().await.map_err(|e| e.to_string())? {
        let filename = field
            .file_name()
            .map(str::to_string)
            .unwrap_or_else(|| "upload.bin".to_string());
        let mime = field
            .content_type()
            .map(str::to_string)
            .unwrap_or_else(|| "application/octet-stream".to_string());
        let data = field.bytes().await.map_err(|e| e.to_string())?;
        return Ok((filename, mime, data.to_vec()));
    }
    Err("请上传文件".to_string())
}

async fn admin_upload_skill_zip(
    State(state): State<AppState>,
    mp: Multipart,
) -> ApiResult<Json<SkillRecord>> {
    let (_, _, bytes) = read_first_multipart_bytes(mp)
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let (slug, name, desc, body, files) =
        parse_skill_zip(&bytes).map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let saved = state
        .store
        .upsert_global_skill(SkillRecord {
            id: Uuid::new_v4().to_string(),
            user_id: None,
            slug,
            name,
            description: desc,
            content: body,
            files,
            is_builtin: false,
            is_enabled: true,
            scope: "global".into(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

#[derive(Debug, Deserialize)]
struct UpsertMcpRequest {
    name: String,
    #[serde(default)]
    description: String,
    url: String,
    #[serde(default)]
    headers: Option<BTreeMap<String, String>>,
    #[serde(default = "def_timeout")]
    timeout_secs: i32,
    #[serde(default = "def_true")]
    is_enabled: bool,
}

fn def_timeout() -> i32 {
    30
}

fn encrypt_mcp_headers(
    secret_key: &str,
    headers: &Option<BTreeMap<String, String>>,
    existing: Option<&McpServerRecord>,
) -> ApiResult<(String, String, Vec<String>)> {
    if let Some(map) = headers {
        if map.is_empty() {
            return Ok((String::new(), String::new(), Vec::new()));
        }
        let keys: Vec<String> = map.keys().cloned().collect();
        let raw = serde_json::to_string(map).unwrap_or_default();
        let (ct, nonce) = encrypt_secret(secret_key, &raw)
            .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        return Ok((ct, nonce, keys));
    }
    if let Some(ex) = existing {
        return Ok((
            ex.headers_ciphertext.clone(),
            ex.headers_nonce.clone(),
            ex.header_keys.clone(),
        ));
    }
    Ok((String::new(), String::new(), Vec::new()))
}

async fn admin_list_mcp(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let items = state
        .store
        .list_global_mcp_servers()
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "items": items })))
}

async fn admin_upsert_mcp(
    State(state): State<AppState>,
    Json(req): Json<UpsertMcpRequest>,
) -> ApiResult<Json<McpServerRecord>> {
    validate_mcp_url(&req.url, &[], false).map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let (ct, nonce, keys) = encrypt_mcp_headers(&state.secret_key, &req.headers, None)?;
    let saved = state
        .store
        .upsert_global_mcp_server(McpServerRecord {
            id: Uuid::new_v4().to_string(),
            user_id: None,
            name: req.name.trim().to_string(),
            description: req.description.trim().to_string(),
            url: req.url.trim().to_string(),
            headers_ciphertext: ct,
            headers_nonce: nonce,
            header_keys: keys,
            timeout_secs: req.timeout_secs.clamp(5, MAX_TOOL_TIMEOUT_SECS_UPPER),
            is_enabled: req.is_enabled,
            scope: "global".into(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn admin_update_mcp(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<UpsertMcpRequest>,
) -> ApiResult<Json<McpServerRecord>> {
    validate_mcp_url(&req.url, &[], false).map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let mut existing = state
        .store
        .get_global_mcp_server(&id)
        .await
        .map_err(map_store_err)?;
    let (ct, nonce, keys) = encrypt_mcp_headers(&state.secret_key, &req.headers, Some(&existing))?;
    existing.name = req.name.trim().to_string();
    existing.description = req.description.trim().to_string();
    existing.url = req.url.trim().to_string();
    existing.headers_ciphertext = ct;
    existing.headers_nonce = nonce;
    existing.header_keys = keys;
    existing.timeout_secs = req.timeout_secs.clamp(5, MAX_TOOL_TIMEOUT_SECS_UPPER);
    existing.is_enabled = req.is_enabled;
    let saved = state
        .store
        .upsert_global_mcp_server(existing)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn admin_delete_mcp(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    state
        .store
        .delete_global_mcp_server(&id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Debug, Deserialize)]
struct ProbeMcpDraftRequest {
    #[serde(default)]
    name: String,
    url: String,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default = "def_timeout")]
    timeout_secs: i32,
}

async fn admin_probe_mcp_draft(
    State(state): State<AppState>,
    Json(req): Json<ProbeMcpDraftRequest>,
) -> ApiResult<Json<Value>> {
    validate_mcp_url(&req.url, &[], false).map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let res = state
        .mcp_client
        .probe_server(
            "draft",
            &req.name,
            &req.url,
            &req.headers,
            req.timeout_secs.clamp(5, 60) as u64,
        )
        .await;
    Ok(Json(json!(res)))
}

async fn admin_probe_mcp_saved(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let srv = state
        .store
        .get_global_mcp_server(&id)
        .await
        .map_err(map_store_err)?;
    let headers = decode_headers(&state.secret_key, &srv.headers_ciphertext, &srv.headers_nonce);
    let res = state
        .mcp_client
        .probe_server(&srv.id, &srv.name, &srv.url, &headers, srv.timeout_secs.clamp(5, 60) as u64)
        .await;
    Ok(Json(json!(res)))
}

#[derive(Debug, Default, Deserialize)]
struct UsageQuery {
    #[serde(default)]
    days: Option<i64>,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn admin_usage_summary(
    State(state): State<AppState>,
    Query(q): Query<UsageQuery>,
) -> ApiResult<Json<UsageSummaryResponse>> {
    let out = state
        .store
        .query_usage_summary(
            q.days.unwrap_or(14),
            q.user_id.as_deref().filter(|s| !s.trim().is_empty()),
            q.limit.unwrap_or(100).clamp(1, 100),
        )
        .await
        .map_err(map_store_err)?;
    Ok(Json(out))
}

// ---------------- Workspace APIs (/api/v1/ai/workspace/*) ----------------

async fn ws_bootstrap(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
) -> ApiResult<Json<Value>> {
    let models: Vec<AiModelRecord> = state
        .store
        .list_models()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|m| m.is_enabled && m.model_type == "chat")
        .collect();
    let agent = state.store.get_agent_config().await.unwrap_or_default();
    let projects = state
        .store
        .list_projects(&ident.user_id)
        .await
        .unwrap_or_default();
    let sessions = state
        .store
        .list_sessions(&ident.user_id, false)
        .await
        .unwrap_or_default();
    let prefs = state
        .store
        .get_user_prefs(&ident.user_id)
        .await
        .unwrap_or_default();
    let global_skills = state.store.list_global_skills().await.unwrap_or_default();
    let user_skills = state
        .store
        .list_user_skills(&ident.user_id)
        .await
        .unwrap_or_default();
    let global_mcp = state
        .store
        .list_global_mcp_servers()
        .await
        .unwrap_or_default();
    let user_mcp = state
        .store
        .list_user_mcp_servers(&ident.user_id)
        .await
        .unwrap_or_default();

    Ok(Json(json!({
        "agent": {
            "name": agent.name,
            "default_model_id": agent.default_model_id,
            "thinking_level": agent.thinking_level,
            "default_permission_mode": agent.default_permission_mode,
            "allow_user_mcp": agent.allow_user_mcp,
            "allow_user_skills": agent.allow_user_skills,
        },
        "models": models,
        "projects": projects,
        "sessions": sessions,
        "prefs": prefs,
        "skills": { "global": global_skills, "user": user_skills },
        "mcp_servers": { "global": global_mcp, "user": user_mcp },
    })))
}

async fn ws_get_prefs(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
) -> ApiResult<Json<UserWorkspacePrefs>> {
    let prefs = state
        .store
        .get_user_prefs(&ident.user_id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(prefs))
}

async fn ws_save_prefs(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Json(mut prefs): Json<UserWorkspacePrefs>,
) -> ApiResult<Json<UserWorkspacePrefs>> {
    prefs.user_id = ident.user_id;
    let saved = state
        .store
        .save_user_prefs(prefs)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

#[derive(Debug, Deserialize)]
struct UpsertProjectRequest {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    testx_project_id: String,
    #[serde(default)]
    system_prompt: String,
    #[serde(default)]
    default_model_id: Option<String>,
}

async fn ws_list_projects(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
) -> ApiResult<Json<Value>> {
    let items = state
        .store
        .list_projects(&ident.user_id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "items": items })))
}

async fn ws_create_project(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Json(req): Json<UpsertProjectRequest>,
) -> ApiResult<Json<WorkspaceProject>> {
    if req.name.trim().is_empty() {
        return Err(err_resp(StatusCode::BAD_REQUEST, "项目名称不能为空"));
    }
    let saved = state
        .store
        .upsert_project(WorkspaceProject {
            id: Uuid::new_v4().to_string(),
            user_id: ident.user_id,
            name: req.name.trim().to_string(),
            description: req.description.trim().to_string(),
            testx_project_id: req.testx_project_id.trim().to_string(),
            system_prompt: req.system_prompt,
            default_model_id: req.default_model_id,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_update_project(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<UpsertProjectRequest>,
) -> ApiResult<Json<WorkspaceProject>> {
    let mut existing = state.store.get_project(&id).await.map_err(map_store_err)?;
    if existing.user_id != ident.user_id && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权编辑他人的工作台项目"));
    }
    existing.name = req.name.trim().to_string();
    existing.description = req.description.trim().to_string();
    existing.testx_project_id = req.testx_project_id.trim().to_string();
    existing.system_prompt = req.system_prompt;
    existing.default_model_id = req.default_model_id;
    let saved = state
        .store
        .upsert_project(existing)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_delete_project(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let existing = state.store.get_project(&id).await.map_err(map_store_err)?;
    if existing.user_id != ident.user_id && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权删除他人的工作台项目"));
    }
    state.store.delete_project(&id).await.map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn load_owned_session(
    state: &AppState,
    id: &str,
    ident: &RequestIdentity,
) -> ApiResult<AiSessionRecord> {
    let sess = state.store.get_session(id).await.map_err(map_store_err)?;
    if sess.user_id != ident.user_id && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权访问他人的会话"));
    }
    Ok(sess)
}

#[derive(Debug, Default, Deserialize)]
struct ListSessionsQuery {
    #[serde(default)]
    include_archived: bool,
}

async fn ws_list_sessions(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Query(q): Query<ListSessionsQuery>,
) -> ApiResult<Json<Value>> {
    let items = state
        .store
        .list_sessions(&ident.user_id, q.include_archived)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "items": items })))
}

#[derive(Debug, Default, Deserialize)]
struct CreateSessionRequest {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    project_id: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    thinking_level: Option<String>,
    #[serde(default)]
    permission_mode: Option<String>,
}

async fn ws_create_session(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Json(req): Json<CreateSessionRequest>,
) -> ApiResult<Json<AiSessionRecord>> {
    let agent = state.store.get_agent_config().await.unwrap_or_default();
    let chosen_model_id = req.model_id.or(agent.default_model_id);
    let default_thinking = match chosen_model_id.as_deref() {
        Some(mid) => state
            .store
            .get_model(mid)
            .await
            .map(|m| m.default_thinking_level)
            .unwrap_or_else(|_| agent.thinking_level.clone()),
        None => agent.thinking_level.clone(),
    };
    let perm_mode = normalize_permission_mode(
        req.permission_mode
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&agent.default_permission_mode),
    );
    let saved = state
        .store
        .upsert_session(AiSessionRecord {
            id: Uuid::new_v4().to_string(),
            user_id: ident.user_id,
            username: ident.username,
            project_id: req.project_id.filter(|s| !s.trim().is_empty()),
            title: req
                .title
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "新对话".to_string()),
            model_id: chosen_model_id,
            thinking_level: req
                .thinking_level
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(default_thinking),
            permission_mode: perm_mode,
            parent_session_id: None,
            is_archived: false,
            share_token: None,
            shared_at: None,
            last_seq: 0,
            message_count: 0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_get_session(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let detail = state
        .orchestrator
        .get_session_detail(&sess, ident.delegated_auth.as_deref())
        .await
        .map_err(|m| err_resp(StatusCode::INTERNAL_SERVER_ERROR, m))?;
    Ok(Json(detail))
}

#[derive(Debug, Default, Deserialize)]
struct PatchSessionRequest {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    project_id: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    thinking_level: Option<String>,
    #[serde(default)]
    permission_mode: Option<String>,
    #[serde(default)]
    is_archived: Option<bool>,
}

async fn ws_patch_session(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<PatchSessionRequest>,
) -> ApiResult<Json<AiSessionRecord>> {
    let mut sess = load_owned_session(&state, &id, &ident).await?;
    if let Some(t) = req.title {
        if !t.trim().is_empty() {
            sess.title = t.trim().to_string();
        }
    }
    if let Some(pid) = req.project_id {
        sess.project_id = if pid.trim().is_empty() { None } else { Some(pid) };
    }
    if let Some(mid) = req.model_id {
        sess.model_id = if mid.trim().is_empty() { None } else { Some(mid) };
    }
    if let Some(tl) = req.thinking_level {
        if !tl.trim().is_empty() {
            sess.thinking_level = tl;
        }
    }
    if let Some(pm) = req.permission_mode {
        if !pm.trim().is_empty() {
            sess.permission_mode = normalize_permission_mode(&pm);
        }
    }
    if let Some(ar) = req.is_archived {
        sess.is_archived = ar;
    }
    let saved = state
        .store
        .upsert_session(sess)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_delete_session(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let _ = load_owned_session(&state, &id, &ident).await?;
    let _ = state.orchestrator.abort(&id).await;
    state.orchestrator.remove_hub(&id);
    state.store.delete_session(&id).await.map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Debug, Default, Deserialize)]
struct EventsQuery {
    #[serde(default)]
    after_seq: u64,
}

async fn ws_session_events(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Query(q): Query<EventsQuery>,
    headers: HeaderMap,
) -> ApiResult<Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>>> {
    let _ = load_owned_session(&state, &id, &ident).await?;
    let last_id = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let after = q.after_seq.max(last_id);
    let hub = state.orchestrator.hub_for(&id);
    let (replay, rx) = hub.subscribe(after);

    let replay_stream = stream::iter(replay.into_iter().map(|ev| {
        Ok::<Event, Infallible>(
            Event::default()
                .id(ev.seq.to_string())
                .event(ev.event)
                .data(ev.data.to_string()),
        )
    }));

    let live_stream = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(ev) => Some(Ok::<Event, Infallible>(
            Event::default()
                .id(ev.seq.to_string())
                .event(ev.event)
                .data(ev.data.to_string()),
        )),
        Err(_) => None,
    });

    Ok(Sse::new(replay_stream.chain(live_stream))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("ping")))
}

async fn ws_session_prompt(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<PromptRequest>,
) -> ApiResult<Json<Value>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .start_prompt(sess, ident, req)
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    Ok(Json(res))
}

#[derive(Debug, Deserialize)]
struct SteerRequest {
    text: String,
}

async fn ws_session_steer(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<SteerRequest>,
) -> ApiResult<Json<Value>> {
    let _ = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .steer(&id, &req.text)
        .await
        .map_err(|m| err_resp(StatusCode::CONFLICT, m))?;
    Ok(Json(res))
}

async fn ws_session_abort(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let _ = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .abort(&id)
        .await
        .map_err(|m| err_resp(StatusCode::INTERNAL_SERVER_ERROR, m))?;
    Ok(Json(res))
}

#[derive(Debug, Deserialize)]
struct UiResponseRequest {
    request_id: String,
    answer: Value,
}

async fn ws_session_ui_response(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<UiResponseRequest>,
) -> ApiResult<Json<Value>> {
    let _ = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .respond_ui(&id, &req.request_id, req.answer)
        .await
        .map_err(|m| err_resp(StatusCode::NOT_FOUND, m))?;
    Ok(Json(res))
}

#[derive(Debug, Default, Deserialize)]
struct RewindRequest {
    #[serde(default)]
    entry_id: Option<String>,
}

async fn ws_session_rewind(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<RewindRequest>,
) -> ApiResult<Json<Value>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .rewind_session(&sess, req.entry_id.as_deref())
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    Ok(Json(res))
}

#[derive(Debug, Default, Deserialize)]
struct ForkRequest {
    #[serde(default)]
    entry_id: Option<String>,
    #[serde(default)]
    title: Option<String>,
}

async fn ws_session_fork(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<ForkRequest>,
) -> ApiResult<Json<AiSessionRecord>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let forked = state
        .orchestrator
        .fork_session(&sess, req.entry_id, req.title)
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    Ok(Json(forked))
}

async fn ws_session_clone(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<AiSessionRecord>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let cloned = state
        .orchestrator
        .fork_session(&sess, None, Some(format!("{} (副本)", sess.title)))
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    Ok(Json(cloned))
}

#[derive(Debug, Default, Deserialize)]
struct CompactRequest {
    #[serde(default)]
    instructions: Option<String>,
}

async fn ws_session_compact(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    body: Option<Json<CompactRequest>>,
) -> ApiResult<Json<Value>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let instructions = body
        .and_then(|Json(r)| r.instructions)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let res = state
        .orchestrator
        .compact_session(&sess, &ident, instructions.as_deref())
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    Ok(Json(res))
}

async fn ws_session_export(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Response<Body>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let md = state
        .orchestrator
        .export_markdown(&sess)
        .await
        .map_err(|m| err_resp(StatusCode::INTERNAL_SERVER_ERROR, m))?;
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/markdown; charset=utf-8")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"session-{}.md\"", sess.id),
        )
        .body(Body::from(md))
        .unwrap())
}

#[derive(Debug, Default, Deserialize)]
struct CreateShareRequest {
    #[serde(default)]
    regenerate: bool,
}

async fn ws_session_share_create(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    body: Option<Json<CreateShareRequest>>,
) -> ApiResult<Json<Value>> {
    let mut sess = load_owned_session(&state, &id, &ident).await?;
    let regenerate = body.map(|Json(r)| r.regenerate).unwrap_or(false);
    let token = if !regenerate {
        if let Some(existing) = sess
            .share_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            existing.to_string()
        } else {
            let tok = Uuid::new_v4().simple().to_string();
            sess.share_token = Some(tok.clone());
            sess.shared_at = Some(Utc::now());
            let saved = state
                .store
                .upsert_session(sess)
                .await
                .map_err(map_store_err)?;
            sess = saved;
            tok
        }
    } else {
        let tok = Uuid::new_v4().simple().to_string();
        sess.share_token = Some(tok.clone());
        sess.shared_at = Some(Utc::now());
        let saved = state
            .store
            .upsert_session(sess)
            .await
            .map_err(map_store_err)?;
        sess = saved;
        tok
    };
    Ok(Json(json!({
        "ok": true,
        "session_id": sess.id,
        "share_token": token,
        "shared_at": sess.shared_at,
        "share_path": format!("/share/ai/{token}"),
    })))
}

async fn ws_session_share_revoke(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let mut sess = load_owned_session(&state, &id, &ident).await?;
    sess.share_token = None;
    sess.shared_at = None;
    let _ = state
        .store
        .upsert_session(sess)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn load_shared_session(state: &AppState, token: &str) -> ApiResult<AiSessionRecord> {
    let tok = token.trim();
    if tok.is_empty() {
        return Err(err_resp(StatusCode::NOT_FOUND, "分享链接不存在或已失效"));
    }
    state
        .store
        .get_session_by_share_token(tok)
        .await
        .map_err(|_| err_resp(StatusCode::NOT_FOUND, "分享链接不存在或已失效"))
}

async fn public_share_get(
    State(state): State<AppState>,
    Path(token): Path<String>,
) -> ApiResult<Json<Value>> {
    let sess = load_shared_session(&state, &token).await?;
    let view = state
        .orchestrator
        .get_shared_session_view(&sess, token.trim())
        .await
        .map_err(|m| err_resp(StatusCode::INTERNAL_SERVER_ERROR, m))?;
    Ok(Json(view))
}

async fn public_share_export(
    State(state): State<AppState>,
    Path(token): Path<String>,
) -> ApiResult<Response<Body>> {
    let sess = load_shared_session(&state, &token).await?;
    let md = state
        .orchestrator
        .export_markdown(&sess)
        .await
        .map_err(|m| err_resp(StatusCode::INTERNAL_SERVER_ERROR, m))?;
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/markdown; charset=utf-8");
    let fname = format!("{}.md", if sess.title.trim().is_empty() { "session" } else { sess.title.trim() });
    if let Some(cd) = build_content_disposition("attachment", &fname) {
        builder = builder.header(header::CONTENT_DISPOSITION, cd);
    }
    Ok(builder.body(Body::from(md)).unwrap())
}

async fn public_share_entry_image(
    State(state): State<AppState>,
    Path((token, entry_id, index)): Path<(String, String, usize)>,
) -> ApiResult<Response<Body>> {
    let sess = load_shared_session(&state, &token).await?;
    let (mime, bytes) = state
        .orchestrator
        .read_entry_image(&sess, &entry_id, index)
        .await
        .map_err(|m| err_resp(StatusCode::NOT_FOUND, m))?;
    let ct = HeaderValue::from_str(&mime)
        .unwrap_or_else(|_| HeaderValue::from_static("image/png"));
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ct)
        .header(header::CACHE_CONTROL, "public, max-age=3600")
        .body(Body::from(bytes))
        .unwrap())
}

async fn public_share_attachment_content(
    State(state): State<AppState>,
    Path((token, id)): Path<(String, String)>,
    Query(q): Query<AttachmentContentQuery>,
) -> ApiResult<Response<Body>> {
    let sess = load_shared_session(&state, &token).await?;
    let rec = state.store.get_attachment(&id).await.map_err(map_store_err)?;
    if rec.session_id != sess.id {
        return Err(err_resp(StatusCode::NOT_FOUND, "附件不存在或不属于该分享会话"));
    }
    serve_attachment_response(
        &state,
        &rec,
        query_flag_truthy(q.download.as_deref()),
        "public, max-age=3600",
    )
    .await
}

// --- 审批卡片联动（透传 testx-ng 并把结果记录为会话 `platform_action` 自定义条目） ---

async fn ws_action_get(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path((id, audit_id)): Path<(String, String)>,
) -> ApiResult<Json<Value>> {
    let _ = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .core_client
        .get_action_audit(ident.delegated_auth.as_deref(), &audit_id)
        .await
        .map_err(|(code, m)| {
            err_resp(
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
                m,
            )
        })?;
    Ok(Json(res))
}

async fn ws_action_resolve(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path((id, audit_id)): Path<(String, String)>,
    Json(body): Json<Value>,
) -> ApiResult<Json<Value>> {
    let _ = load_owned_session(&state, &id, &ident).await?;
    let vals = body.get("values").cloned().unwrap_or_else(|| json!({}));
    let res = state
        .orchestrator
        .core_client
        .resolve_action_form(ident.delegated_auth.as_deref(), &audit_id, &vals)
        .await
        .map_err(|(code, m)| {
            err_resp(
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
                m,
            )
        })?;
    Ok(Json(res))
}

fn format_action_confirm_summary(title: &str, msg: &str, res: &Value) -> String {
    let kind = res["audit"]["kind"].as_str().unwrap_or("single");
    if kind != "batch" && kind != "composite" {
        return format!("{title}：{msg}");
    }
    let mut lines = vec![msg.to_string()];
    if let Some(items) = res["audit"]["result_data"]["items"].as_array() {
        let failed: Vec<&Value> = items
            .iter()
            .filter(|it| it.get("status").and_then(Value::as_str) == Some("failed"))
            .collect();
        if !failed.is_empty() {
            lines.push("失败明细：".to_string());
            for item in failed.iter().take(15) {
                let label = item["key_label"]
                    .as_str()
                    .or_else(|| item["id"].as_str())
                    .unwrap_or("");
                let item_title = item["title"].as_str().unwrap_or("");
                let reason = item["message"].as_str().unwrap_or("执行失败");
                lines.push(format!("- {label} {item_title}：{reason}").trim().to_string());
            }
            if failed.len() > 15 {
                lines.push(format!(
                    "- 其余 {} 条失败明细请参考卡片结果",
                    failed.len() - 15
                ));
            }
        }
    }
    lines.join("\n")
}

async fn ws_action_confirm(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path((id, audit_id)): Path<(String, String)>,
    Json(body): Json<Value>,
) -> ApiResult<Json<Value>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .core_client
        .confirm_action_audit_with_errors(ident.delegated_auth.as_deref(), &audit_id, &body)
        .await
        .map_err(|(code, m, fe)| {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST);
            let mut payload = json!({ "ok": false, "detail": m });
            if let Some(errs) = fe {
                payload["field_errors"] = errs;
            }
            (status, Json(payload))
        })?;
    let status = res["audit"]["status"].as_str().unwrap_or("confirmed");
    let title = res["audit"]["title"].as_str().unwrap_or("写操作");
    let msg = res["message"].as_str().unwrap_or("已确认执行");
    let summary = format_action_confirm_summary(title, msg, &res);
    let _ = state
        .orchestrator
        .append_platform_action(
            &sess,
            json!({
                "audit_id": audit_id,
                "status": status,
                "title": title,
                "summary": summary,
                "outcomes": res["outcomes"],
            }),
        )
        .await;
    Ok(Json(res))
}

async fn ws_action_retry_failed(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path((id, audit_id)): Path<(String, String)>,
) -> ApiResult<Json<Value>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let view = state
        .orchestrator
        .core_client
        .retry_failed_action_audit(ident.delegated_auth.as_deref(), &audit_id)
        .await
        .map_err(|(code, m)| {
            err_resp(
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
                m,
            )
        })?;
    let hub = state.orchestrator.hub_for(&sess.id);
    hub.emit("action_card", view.clone());
    Ok(Json(view))
}

async fn ws_action_cancel(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path((id, audit_id)): Path<(String, String)>,
) -> ApiResult<Json<Value>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let res = state
        .orchestrator
        .core_client
        .cancel_action_audit(ident.delegated_auth.as_deref(), &audit_id)
        .await
        .map_err(|(code, m)| {
            err_resp(
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
                m,
            )
        })?;
    let title = res["title"].as_str().unwrap_or("写操作");
    let _ = state
        .orchestrator
        .append_platform_action(
            &sess,
            json!({
                "audit_id": audit_id,
                "status": "cancelled",
                "title": title,
                "summary": format!("用户取消了「{title}」审批操作"),
            }),
        )
        .await;
    Ok(Json(res))
}

// --- Personal Skills / Personal HTTP MCP / Attachments ---

async fn ws_list_skills(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
) -> ApiResult<Json<Value>> {
    let global = state.store.list_global_skills().await.map_err(map_store_err)?;
    let user = state
        .store
        .list_user_skills(&ident.user_id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "global": global, "user": user })))
}

async fn ws_upsert_user_skill(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Json(req): Json<UpsertSkillRequest>,
) -> ApiResult<Json<SkillRecord>> {
    let cfg = state.store.get_agent_config().await.unwrap_or_default();
    if !cfg.allow_user_skills && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "管理员未开放个人技能上传"));
    }
    let slug = sanitize_slug(if req.slug.trim().is_empty() {
        &req.name
    } else {
        &req.slug
    });
    let saved = state
        .store
        .upsert_user_skill(SkillRecord {
            id: Uuid::new_v4().to_string(),
            user_id: Some(ident.user_id),
            slug,
            name: req.name.trim().to_string(),
            description: req.description.trim().to_string(),
            content: req.content,
            files: req.files,
            is_builtin: false,
            is_enabled: req.is_enabled,
            scope: "user".into(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_update_user_skill(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<UpsertSkillRequest>,
) -> ApiResult<Json<SkillRecord>> {
    let mut existing = state.store.get_user_skill(&id).await.map_err(map_store_err)?;
    if existing.user_id.as_deref() != Some(ident.user_id.as_str()) && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权编辑他人的个人技能"));
    }
    existing.name = req.name.trim().to_string();
    existing.description = req.description.trim().to_string();
    existing.content = req.content;
    if !req.files.is_empty() {
        existing.files = req.files;
    }
    existing.is_enabled = req.is_enabled;
    let saved = state
        .store
        .upsert_user_skill(existing)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_delete_user_skill(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let existing = state.store.get_user_skill(&id).await.map_err(map_store_err)?;
    if existing.user_id.as_deref() != Some(ident.user_id.as_str()) && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权删除他人的个人技能"));
    }
    state
        .store
        .delete_user_skill(&id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn ws_upload_user_skill_zip(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    mp: Multipart,
) -> ApiResult<Json<SkillRecord>> {
    let cfg = state.store.get_agent_config().await.unwrap_or_default();
    if !cfg.allow_user_skills && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "管理员未开放个人技能上传"));
    }
    let (_, _, bytes) = read_first_multipart_bytes(mp)
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let (slug, name, desc, body, files) =
        parse_skill_zip(&bytes).map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let saved = state
        .store
        .upsert_user_skill(SkillRecord {
            id: Uuid::new_v4().to_string(),
            user_id: Some(ident.user_id),
            slug,
            name,
            description: desc,
            content: body,
            files,
            is_builtin: false,
            is_enabled: true,
            scope: "user".into(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_list_mcp(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
) -> ApiResult<Json<Value>> {
    let global = state
        .store
        .list_global_mcp_servers()
        .await
        .map_err(map_store_err)?;
    let user = state
        .store
        .list_user_mcp_servers(&ident.user_id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "global": global, "user": user })))
}

async fn ws_upsert_user_mcp(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Json(req): Json<UpsertMcpRequest>,
) -> ApiResult<Json<McpServerRecord>> {
    let cfg = state.store.get_agent_config().await.unwrap_or_default();
    if !cfg.allow_user_mcp && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "管理员未开放个人 MCP 配置"));
    }
    validate_mcp_url(&req.url, &cfg.mcp_allowed_hosts, true)
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let (ct, nonce, keys) = encrypt_mcp_headers(&state.secret_key, &req.headers, None)?;
    let saved = state
        .store
        .upsert_user_mcp_server(McpServerRecord {
            id: Uuid::new_v4().to_string(),
            user_id: Some(ident.user_id),
            name: req.name.trim().to_string(),
            description: req.description.trim().to_string(),
            url: req.url.trim().to_string(),
            headers_ciphertext: ct,
            headers_nonce: nonce,
            header_keys: keys,
            timeout_secs: req.timeout_secs.clamp(5, MAX_TOOL_TIMEOUT_SECS_UPPER),
            is_enabled: req.is_enabled,
            scope: "user".into(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_update_user_mcp(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Json(req): Json<UpsertMcpRequest>,
) -> ApiResult<Json<McpServerRecord>> {
    let cfg = state.store.get_agent_config().await.unwrap_or_default();
    validate_mcp_url(&req.url, &cfg.mcp_allowed_hosts, true)
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let mut existing = state
        .store
        .get_user_mcp_server(&id)
        .await
        .map_err(map_store_err)?;
    if existing.user_id.as_deref() != Some(ident.user_id.as_str()) && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权编辑他人的个人 MCP"));
    }
    let (ct, nonce, keys) = encrypt_mcp_headers(&state.secret_key, &req.headers, Some(&existing))?;
    existing.name = req.name.trim().to_string();
    existing.description = req.description.trim().to_string();
    existing.url = req.url.trim().to_string();
    existing.headers_ciphertext = ct;
    existing.headers_nonce = nonce;
    existing.header_keys = keys;
    existing.timeout_secs = req.timeout_secs.clamp(5, MAX_TOOL_TIMEOUT_SECS_UPPER);
    existing.is_enabled = req.is_enabled;
    let saved = state
        .store
        .upsert_user_mcp_server(existing)
        .await
        .map_err(map_store_err)?;
    Ok(Json(saved))
}

async fn ws_delete_user_mcp(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let existing = state
        .store
        .get_user_mcp_server(&id)
        .await
        .map_err(map_store_err)?;
    if existing.user_id.as_deref() != Some(ident.user_id.as_str()) && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权删除他人的个人 MCP"));
    }
    state
        .store
        .delete_user_mcp_server(&id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn ws_probe_user_mcp_draft(
    State(state): State<AppState>,
    Json(req): Json<ProbeMcpDraftRequest>,
) -> ApiResult<Json<Value>> {
    let cfg = state.store.get_agent_config().await.unwrap_or_default();
    validate_mcp_url(&req.url, &cfg.mcp_allowed_hosts, true)
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let res = state
        .mcp_client
        .probe_server(
            "user-draft",
            &req.name,
            &req.url,
            &req.headers,
            req.timeout_secs.clamp(5, 60) as u64,
        )
        .await;
    Ok(Json(json!(res)))
}

#[derive(Debug, Default, Deserialize)]
struct AttachmentQuery {
    #[serde(default)]
    session_id: String,
}

async fn ws_list_attachments(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Query(q): Query<AttachmentQuery>,
) -> ApiResult<Json<Value>> {
    let items = state
        .store
        .list_attachments(&ident.user_id, &q.session_id)
        .await
        .map_err(map_store_err)?;
    Ok(Json(json!({ "items": items })))
}

async fn ws_upload_attachment(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Query(q): Query<AttachmentQuery>,
    mp: Multipart,
) -> ApiResult<Json<AttachmentRecord>> {
    let (filename, mime, bytes) = read_first_multipart_bytes(mp)
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    let rec = state
        .attachments
        .save_upload(&ident.user_id, &q.session_id, &filename, &mime, &bytes)
        .await
        .map_err(|m| err_resp(StatusCode::BAD_REQUEST, m))?;
    Ok(Json(rec))
}

async fn ws_session_entry_image(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path((id, entry_id, index)): Path<(String, String, usize)>,
) -> ApiResult<Response<Body>> {
    let sess = load_owned_session(&state, &id, &ident).await?;
    let (mime, bytes) = state
        .orchestrator
        .read_entry_image(&sess, &entry_id, index)
        .await
        .map_err(|m| err_resp(StatusCode::NOT_FOUND, m))?;
    let ct = HeaderValue::from_str(&mime)
        .unwrap_or_else(|_| HeaderValue::from_static("image/png"));
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ct)
        .header(header::CACHE_CONTROL, "private, max-age=3600")
        .body(Body::from(bytes))
        .unwrap())
}

#[derive(Debug, Default, Deserialize)]
struct AttachmentContentQuery {
    #[serde(default)]
    download: Option<String>,
}

fn query_flag_truthy(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

fn build_content_disposition(disposition: &str, filename: &str) -> Option<HeaderValue> {
    let ascii_fallback: String = filename
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let fallback = if ascii_fallback.trim_matches('_').is_empty() {
        "download.txt".to_string()
    } else {
        ascii_fallback
    };
    let mut encoded = String::with_capacity(filename.len() * 3);
    for b in filename.as_bytes() {
        let ch = *b as char;
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '~') {
            encoded.push(ch);
        } else {
            encoded.push_str(&format!("%{:02X}", b));
        }
    }
    let val = format!("{disposition}; filename=\"{fallback}\"; filename*=UTF-8''{encoded}");
    HeaderValue::from_str(&val).ok()
}

async fn serve_attachment_response(
    state: &AppState,
    rec: &AttachmentRecord,
    download: bool,
    cache_control: &'static str,
) -> ApiResult<Response<Body>> {
    let bytes = state
        .attachments
        .read_bytes(rec)
        .await
        .map_err(|m| err_resp(StatusCode::NOT_FOUND, m))?;
    let ct_raw = if rec.kind == "text" && !rec.mime_type.to_ascii_lowercase().contains("charset=") {
        format!("{}; charset=utf-8", rec.mime_type)
    } else {
        rec.mime_type.clone()
    };
    let ct = HeaderValue::from_str(&ct_raw)
        .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ct)
        .header(header::CACHE_CONTROL, cache_control);
    let disp_kind = if download { "attachment" } else { "inline" };
    if let Some(cd) = build_content_disposition(disp_kind, &rec.filename) {
        builder = builder.header(header::CONTENT_DISPOSITION, cd);
    }
    Ok(builder.body(Body::from(bytes)).unwrap())
}

async fn ws_attachment_content(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
    Query(q): Query<AttachmentContentQuery>,
) -> ApiResult<Response<Body>> {
    let rec = state.store.get_attachment(&id).await.map_err(map_store_err)?;
    if rec.user_id != ident.user_id && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权访问他人附件"));
    }
    serve_attachment_response(
        &state,
        &rec,
        query_flag_truthy(q.download.as_deref()),
        "private, max-age=3600",
    )
    .await
}

async fn ws_delete_attachment(
    State(state): State<AppState>,
    Extension(ident): Extension<RequestIdentity>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let rec = state.store.get_attachment(&id).await.map_err(map_store_err)?;
    if rec.user_id != ident.user_id && !ident.is_superuser {
        return Err(err_resp(StatusCode::FORBIDDEN, "无权删除他人附件"));
    }
    state
        .attachments
        .delete_with_file(&rec)
        .await
        .map_err(|m| err_resp(StatusCode::INTERNAL_SERVER_ERROR, m))?;
    Ok(Json(json!({ "ok": true })))
}
