pub mod memory;
pub mod postgres;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::Value;
use thiserror::Error;

use crate::domain::*;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("resource not found")]
    NotFound,
    #[error("resource conflict: {0}")]
    Conflict(String),
    #[error("{0}")]
    Other(String),
}

pub type StoreResult<T> = Result<T, StoreError>;

pub const MIGRATIONS: &[(&str, &str)] = &[
    (
        "0001_init_ai_schema.sql",
        include_str!("../../migrations/0001_init_ai_schema.sql"),
    ),
    (
        "0002_thinking_and_permission_mode.sql",
        include_str!("../../migrations/0002_thinking_and_permission_mode.sql"),
    ),
    (
        "0003_knowledge_base.sql",
        include_str!("../../migrations/0003_knowledge_base.sql"),
    ),
    (
        "0004_kb_doc_path_aliases.sql",
        include_str!("../../migrations/0004_kb_doc_path_aliases.sql"),
    ),
    (
        "0005_kb_documents_pagination_idx.sql",
        include_str!("../../migrations/0005_kb_documents_pagination_idx.sql"),
    ),
    (
        "0006_raise_agent_tool_limits.sql",
        include_str!("../../migrations/0006_raise_agent_tool_limits.sql"),
    ),
    (
        "0007_session_sharing.sql",
        include_str!("../../migrations/0007_session_sharing.sql"),
    ),
];

#[async_trait]
pub trait AiStore: Send + Sync {
    // --- Models ---
    async fn list_models(&self) -> StoreResult<Vec<AiModelRecord>>;
    async fn get_model(&self, id: &str) -> StoreResult<AiModelRecord>;
    async fn get_model_by_name(&self, name: &str) -> StoreResult<AiModelRecord>;
    async fn upsert_model(&self, model: AiModelRecord) -> StoreResult<AiModelRecord>;
    async fn delete_model(&self, id: &str) -> StoreResult<()>;

    // --- Default Agent Config ---
    async fn get_agent_config(&self) -> StoreResult<WorkspaceAgentConfig>;
    async fn save_agent_config(
        &self,
        cfg: WorkspaceAgentConfig,
    ) -> StoreResult<WorkspaceAgentConfig>;

    // --- Workspace Projects ---
    async fn list_projects(&self, user_id: &str) -> StoreResult<Vec<WorkspaceProject>>;
    async fn get_project(&self, id: &str) -> StoreResult<WorkspaceProject>;
    async fn upsert_project(&self, project: WorkspaceProject) -> StoreResult<WorkspaceProject>;
    async fn delete_project(&self, id: &str) -> StoreResult<()>;

    // --- Sessions & SessionMutation Frames ---
    async fn list_sessions(
        &self,
        user_id: &str,
        include_archived: bool,
    ) -> StoreResult<Vec<AiSessionRecord>>;
    async fn get_session(&self, id: &str) -> StoreResult<AiSessionRecord>;
    async fn get_session_by_share_token(&self, token: &str) -> StoreResult<AiSessionRecord>;
    async fn upsert_session(&self, session: AiSessionRecord) -> StoreResult<AiSessionRecord>;
    async fn delete_session(&self, id: &str) -> StoreResult<()>;
    async fn append_session_mutations(
        &self,
        session_id: &str,
        mutations: &[Value],
    ) -> StoreResult<i64>;
    async fn load_session_mutations(&self, session_id: &str) -> StoreResult<Vec<(i64, Value)>>;
    async fn replace_session_mutations(
        &self,
        session_id: &str,
        mutations: &[Value],
    ) -> StoreResult<i64>;

    // --- Skills ---
    async fn list_global_skills(&self) -> StoreResult<Vec<SkillRecord>>;
    async fn get_global_skill(&self, id: &str) -> StoreResult<SkillRecord>;
    async fn upsert_global_skill(&self, skill: SkillRecord) -> StoreResult<SkillRecord>;
    async fn delete_global_skill(&self, id: &str) -> StoreResult<()>;

    async fn list_user_skills(&self, user_id: &str) -> StoreResult<Vec<SkillRecord>>;
    async fn get_user_skill(&self, id: &str) -> StoreResult<SkillRecord>;
    async fn upsert_user_skill(&self, skill: SkillRecord) -> StoreResult<SkillRecord>;
    async fn delete_user_skill(&self, id: &str) -> StoreResult<()>;

    // --- MCP Servers ---
    async fn list_global_mcp_servers(&self) -> StoreResult<Vec<McpServerRecord>>;
    async fn get_global_mcp_server(&self, id: &str) -> StoreResult<McpServerRecord>;
    async fn upsert_global_mcp_server(&self, srv: McpServerRecord)
        -> StoreResult<McpServerRecord>;
    async fn delete_global_mcp_server(&self, id: &str) -> StoreResult<()>;

    async fn list_user_mcp_servers(&self, user_id: &str) -> StoreResult<Vec<McpServerRecord>>;
    async fn get_user_mcp_server(&self, id: &str) -> StoreResult<McpServerRecord>;
    async fn upsert_user_mcp_server(&self, srv: McpServerRecord) -> StoreResult<McpServerRecord>;
    async fn delete_user_mcp_server(&self, id: &str) -> StoreResult<()>;

    // --- User Prefs ---
    async fn get_user_prefs(&self, user_id: &str) -> StoreResult<UserWorkspacePrefs>;
    async fn save_user_prefs(&self, prefs: UserWorkspacePrefs) -> StoreResult<UserWorkspacePrefs>;

    // --- Attachments ---
    async fn create_attachment(&self, rec: AttachmentRecord) -> StoreResult<AttachmentRecord>;
    async fn get_attachment(&self, id: &str) -> StoreResult<AttachmentRecord>;
    async fn list_attachments(
        &self,
        user_id: &str,
        session_id: &str,
    ) -> StoreResult<Vec<AttachmentRecord>>;
    async fn delete_attachment(&self, id: &str) -> StoreResult<()>;
    async fn delete_expired_attachments(
        &self,
        now: DateTime<Utc>,
    ) -> StoreResult<Vec<AttachmentRecord>>;

    // --- Usage Ledger ---
    async fn record_usage(&self, entry: UsageLedgerEntry) -> StoreResult<()>;
    async fn query_usage_summary(
        &self,
        days: i64,
        user_id: Option<&str>,
        limit: usize,
    ) -> StoreResult<UsageSummaryResponse>;
}
