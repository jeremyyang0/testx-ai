use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// 从 `testx-ng` 反向代理注入的已认证用户上下文。
#[derive(Debug, Clone, Default)]
pub struct RequestIdentity {
    pub user_id: String,
    pub username: String,
    pub is_superuser: bool,
    /// `Bearer <short-lived-jwt>`，用于回调 `testx-ng` 时实时继承 Casbin RBAC
    pub delegated_auth: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelEndpointConfig {
    pub url: String,
    #[serde(default)]
    pub weight: u32,
    #[serde(default, skip_serializing)]
    pub api_key_ciphertext: String,
    #[serde(default, skip_serializing)]
    pub api_key_nonce: String,
    /// 创建/更新入参使用的明文（绝不回传前端）
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub has_api_key: bool,
    #[serde(default)]
    pub label: String,
}

pub const ALL_THINKING_LEVELS: &[&str] = &["off", "minimal", "low", "medium", "high", "xhigh"];

pub fn default_thinking_levels() -> Vec<String> {
    vec![
        "off".to_string(),
        "low".to_string(),
        "medium".to_string(),
        "high".to_string(),
    ]
}

pub fn default_thinking_level() -> String {
    "medium".to_string()
}

pub fn default_permission_mode() -> String {
    "request_review".to_string()
}

pub fn normalize_thinking_levels(raw: &[String], supports_reasoning: bool) -> Vec<String> {
    if !supports_reasoning {
        return vec!["off".to_string()];
    }
    let lowered: Vec<String> = raw
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut out = Vec::new();
    for &lvl in ALL_THINKING_LEVELS {
        if lowered.iter().any(|x| x == lvl) {
            out.push(lvl.to_string());
        }
    }
    if out.is_empty() {
        default_thinking_levels()
    } else {
        out
    }
}

pub fn normalize_default_thinking_level(
    raw: &str,
    allowed: &[String],
    supports_reasoning: bool,
) -> String {
    if !supports_reasoning {
        return "off".to_string();
    }
    let cand = raw.trim().to_ascii_lowercase();
    if allowed.iter().any(|x| x == &cand) {
        return cand;
    }
    if allowed.iter().any(|x| x == "medium") {
        return "medium".to_string();
    }
    allowed
        .first()
        .cloned()
        .unwrap_or_else(|| "off".to_string())
}

pub fn normalize_permission_mode(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bypass" => "bypass".to_string(),
        _ => "request_review".to_string(),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AiModelRecord {
    pub id: String,
    pub name: String,
    pub provider: String,
    pub model_type: String, // chat / embedding / rerank
    pub model_id: String,
    pub wire_api: String, // chat_completions / responses
    pub base_url: String,
    #[serde(skip_serializing)]
    pub api_key_ciphertext: String,
    #[serde(skip_serializing)]
    pub api_key_nonce: String,
    #[serde(default)]
    pub has_api_key: bool,
    #[serde(default)]
    pub endpoints: Vec<ModelEndpointConfig>,
    pub endpoint_strategy: String, // failover / balanced
    #[serde(default)]
    pub compat: Map<String, Value>,
    #[serde(default)]
    pub request_overrides: Map<String, Value>,
    pub supports_images: bool,
    pub supports_reasoning: bool,
    pub thinking_prefill: bool,
    #[serde(default = "default_thinking_levels")]
    pub thinking_levels: Vec<String>,
    #[serde(default = "default_thinking_level")]
    pub default_thinking_level: String,
    pub context_window: i32,
    pub max_tokens: i32,
    pub input_price_per_1m: f64,
    pub output_price_per_1m: f64,
    pub is_default: bool,
    pub is_enabled: bool,
    pub max_concurrency: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceAgentConfig {
    pub key: String,
    pub name: String,
    pub default_model_id: Option<String>,
    pub system_prompt: String,
    pub thinking_level: String,
    #[serde(default = "default_permission_mode")]
    pub default_permission_mode: String,
    pub max_tool_turns: i32,
    pub tool_timeout_secs: i32,
    pub allow_user_mcp: bool,
    pub allow_user_skills: bool,
    pub mcp_allowed_hosts: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

pub const DEFAULT_MAX_TOOL_TURNS: i32 = 500;
pub const MAX_TOOL_TURNS_UPPER: i32 = 500;
pub const DEFAULT_TOOL_TIMEOUT_SECS: i32 = 3600;
pub const MAX_TOOL_TIMEOUT_SECS_UPPER: i32 = 3600;

impl Default for WorkspaceAgentConfig {
    fn default() -> Self {
        Self {
            key: "default".to_string(),
            name: "小测".to_string(),
            default_model_id: None,
            system_prompt: String::new(),
            thinking_level: "medium".to_string(),
            default_permission_mode: default_permission_mode(),
            max_tool_turns: DEFAULT_MAX_TOOL_TURNS,
            tool_timeout_secs: DEFAULT_TOOL_TIMEOUT_SECS,
            allow_user_mcp: true,
            allow_user_skills: true,
            mcp_allowed_hosts: Vec::new(),
            updated_at: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceProject {
    pub id: String,
    pub user_id: String,
    pub name: String,
    pub description: String,
    pub testx_project_id: String,
    pub system_prompt: String,
    pub default_model_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AiSessionRecord {
    pub id: String,
    pub user_id: String,
    pub username: String,
    pub project_id: Option<String>,
    pub title: String,
    pub model_id: Option<String>,
    pub thinking_level: String,
    #[serde(default = "default_permission_mode")]
    pub permission_mode: String,
    pub parent_session_id: Option<String>,
    pub is_archived: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_at: Option<DateTime<Utc>>,
    pub last_seq: i64,
    pub message_count: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SkillRecord {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    pub slug: String,
    pub name: String,
    pub description: String,
    pub content: String,
    /// 同目录附加参考文档（如 `reference/workflows.md` -> 正文），用于渐进式加载
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    pub is_builtin: bool,
    pub is_enabled: bool,
    pub scope: String, // "global" | "user"
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpServerRecord {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    pub name: String,
    pub description: String,
    pub url: String,
    #[serde(skip_serializing)]
    pub headers_ciphertext: String,
    #[serde(skip_serializing)]
    pub headers_nonce: String,
    #[serde(default)]
    pub header_keys: Vec<String>,
    pub timeout_secs: i32,
    pub is_enabled: bool,
    pub scope: String, // "global" | "user"
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserWorkspacePrefs {
    pub user_id: String,
    pub preferred_model_id: Option<String>,
    #[serde(default)]
    pub disabled_skill_ids: Vec<String>,
    #[serde(default)]
    pub disabled_mcp_ids: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AttachmentRecord {
    pub id: String,
    pub user_id: String,
    pub session_id: String,
    pub filename: String,
    pub mime_type: String,
    pub kind: String, // image / text / document
    pub size_bytes: i64,
    #[serde(skip_serializing)]
    pub storage_path: String,
    pub text_preview: String,
    pub expires_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageLedgerEntry {
    pub id: i64,
    pub user_id: String,
    pub username: String,
    pub session_id: String,
    pub project_id: String,
    pub model_id: String,
    pub model_name: String,
    pub provider: String,
    pub endpoint_url: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cached_tokens: i64,
    pub estimated_cost_usd: f64,
    pub latency_ms: i64,
    pub status: String,
    pub error_message: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageSummaryResponse {
    pub total_requests: i64,
    pub error_requests: i64,
    pub total_input_tokens: i64,
    pub total_output_tokens: i64,
    pub total_cached_tokens: i64,
    pub total_cost_usd: f64,
    #[serde(default)]
    pub recent_limit: usize,
    pub recent: Vec<UsageLedgerEntry>,
}
