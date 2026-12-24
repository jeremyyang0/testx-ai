use async_trait::async_trait;
use chrono::{DateTime, Duration, Utc};
use serde_json::{Map, Value};
use sqlx::postgres::{PgPoolOptions, PgRow};
use sqlx::types::Json;
use sqlx::{Executor, PgPool, Row};
use std::collections::BTreeMap;
use uuid::Uuid;

use crate::domain::*;
use crate::store::{AiStore, StoreError, StoreResult, MIGRATIONS};

pub struct PostgresAiStore {
    pool: PgPool,
}

impl PostgresAiStore {
    pub async fn connect(database_url: &str) -> anyhow::Result<Self> {
        Self::connect_with_pool_size(database_url, 24).await
    }

    pub async fn connect_with_pool_size(
        database_url: &str,
        max_connections: u32,
    ) -> anyhow::Result<Self> {
        let max_conns = max_connections.clamp(4, 128);
        let min_conns = (max_conns / 8).clamp(2, 8);
        let pool = PgPoolOptions::new()
            .max_connections(max_conns)
            .min_connections(min_conns)
            .idle_timeout(std::time::Duration::from_secs(300))
            .acquire_timeout(std::time::Duration::from_secs(10))
            .connect(database_url)
            .await?;
        let store = Self { pool };
        store.run_migrations().await?;
        Ok(store)
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    pub async fn run_migrations(&self) -> anyhow::Result<()> {
        for (name, sql) in MIGRATIONS {
            self.pool
                .execute(*sql)
                .await
                .map_err(|e| anyhow::anyhow!("AI 数据库迁移 {name} 执行失败: {e}"))?;
        }
        Ok(())
    }
}

fn map_pg_err(err: sqlx::Error) -> StoreError {
    match err {
        sqlx::Error::RowNotFound => StoreError::NotFound,
        sqlx::Error::Database(db) if db.code().as_deref() == Some("23505") => {
            StoreError::Conflict(db.message().to_string())
        }
        other => StoreError::Other(other.to_string()),
    }
}

fn scan_model(row: &PgRow) -> StoreResult<AiModelRecord> {
    let ep_json: Json<Vec<ModelEndpointConfig>> = row.try_get("endpoints").map_err(map_pg_err)?;
    let compat_json: Json<Map<String, Value>> = row.try_get("compat").map_err(map_pg_err)?;
    let ov_json: Json<Map<String, Value>> =
        row.try_get("request_overrides").map_err(map_pg_err)?;
    let ct: String = row.try_get("api_key_ciphertext").map_err(map_pg_err)?;
    let nonce: String = row.try_get("api_key_nonce").map_err(map_pg_err)?;
    let supports_reasoning: bool = row.try_get("supports_reasoning").map_err(map_pg_err)?;
    let raw_levels: Vec<String> = row
        .try_get::<Json<Vec<String>>, _>("thinking_levels")
        .map(|j| j.0)
        .unwrap_or_else(|_| default_thinking_levels());
    let thinking_levels = normalize_thinking_levels(&raw_levels, supports_reasoning);
    let raw_def_thinking: String = row
        .try_get("default_thinking_level")
        .unwrap_or_else(|_| default_thinking_level());
    let default_thinking_level =
        normalize_default_thinking_level(&raw_def_thinking, &thinking_levels, supports_reasoning);
    let mut endpoints = ep_json.0;
    for ep in &mut endpoints {
        ep.has_api_key = !ep.api_key_ciphertext.is_empty();
    }
    Ok(AiModelRecord {
        id: row.try_get("id").map_err(map_pg_err)?,
        name: row.try_get("name").map_err(map_pg_err)?,
        provider: row.try_get("provider").map_err(map_pg_err)?,
        model_type: row.try_get("model_type").map_err(map_pg_err)?,
        model_id: row.try_get("model_id").map_err(map_pg_err)?,
        wire_api: row.try_get("wire_api").map_err(map_pg_err)?,
        base_url: row.try_get("base_url").map_err(map_pg_err)?,
        has_api_key: !ct.is_empty(),
        api_key_ciphertext: ct,
        api_key_nonce: nonce,
        endpoints,
        endpoint_strategy: row.try_get("endpoint_strategy").map_err(map_pg_err)?,
        compat: compat_json.0,
        request_overrides: ov_json.0,
        supports_images: row.try_get("supports_images").map_err(map_pg_err)?,
        supports_reasoning,
        thinking_prefill: row.try_get("thinking_prefill").map_err(map_pg_err)?,
        thinking_levels,
        default_thinking_level,
        context_window: row.try_get("context_window").map_err(map_pg_err)?,
        max_tokens: row.try_get("max_tokens").map_err(map_pg_err)?,
        input_price_per_1m: row.try_get("input_price_per_1m").map_err(map_pg_err)?,
        output_price_per_1m: row.try_get("output_price_per_1m").map_err(map_pg_err)?,
        is_default: row.try_get("is_default").map_err(map_pg_err)?,
        is_enabled: row.try_get("is_enabled").map_err(map_pg_err)?,
        max_concurrency: row.try_get("max_concurrency").map_err(map_pg_err)?,
        created_at: row.try_get("created_at").map_err(map_pg_err)?,
        updated_at: row.try_get("updated_at").map_err(map_pg_err)?,
    })
}

fn scan_session(row: &PgRow) -> StoreResult<AiSessionRecord> {
    let raw_pm: String = row
        .try_get("permission_mode")
        .unwrap_or_else(|_| default_permission_mode());
    Ok(AiSessionRecord {
        id: row.try_get("id").map_err(map_pg_err)?,
        user_id: row.try_get("user_id").map_err(map_pg_err)?,
        username: row.try_get("username").map_err(map_pg_err)?,
        project_id: row.try_get("project_id").map_err(map_pg_err)?,
        title: row.try_get("title").map_err(map_pg_err)?,
        model_id: row.try_get("model_id").map_err(map_pg_err)?,
        thinking_level: row.try_get("thinking_level").map_err(map_pg_err)?,
        permission_mode: normalize_permission_mode(&raw_pm),
        parent_session_id: row.try_get("parent_session_id").map_err(map_pg_err)?,
        is_archived: row.try_get("is_archived").map_err(map_pg_err)?,
        share_token: row
            .try_get::<Option<String>, _>("share_token")
            .unwrap_or(None)
            .filter(|s| !s.trim().is_empty()),
        shared_at: row
            .try_get::<Option<DateTime<Utc>>, _>("shared_at")
            .unwrap_or(None),
        last_seq: row.try_get("last_seq").map_err(map_pg_err)?,
        message_count: row.try_get("message_count").map_err(map_pg_err)?,
        created_at: row.try_get("created_at").map_err(map_pg_err)?,
        updated_at: row.try_get("updated_at").map_err(map_pg_err)?,
    })
}

fn scan_skill(row: &PgRow, scope: &str) -> StoreResult<SkillRecord> {
    let files: Json<BTreeMap<String, String>> = row.try_get("files").map_err(map_pg_err)?;
    Ok(SkillRecord {
        id: row.try_get("id").map_err(map_pg_err)?,
        user_id: if scope == "user" {
            Some(row.try_get("user_id").map_err(map_pg_err)?)
        } else {
            None
        },
        slug: row.try_get("slug").map_err(map_pg_err)?,
        name: row.try_get("name").map_err(map_pg_err)?,
        description: row.try_get("description").map_err(map_pg_err)?,
        content: row.try_get("content").map_err(map_pg_err)?,
        files: files.0,
        is_builtin: if scope == "global" {
            row.try_get("is_builtin").map_err(map_pg_err)?
        } else {
            false
        },
        is_enabled: row.try_get("is_enabled").map_err(map_pg_err)?,
        scope: scope.to_string(),
        created_at: row.try_get("created_at").map_err(map_pg_err)?,
        updated_at: row.try_get("updated_at").map_err(map_pg_err)?,
    })
}

fn scan_mcp(row: &PgRow, scope: &str) -> StoreResult<McpServerRecord> {
    let keys: Json<Vec<String>> = row.try_get("header_keys").map_err(map_pg_err)?;
    Ok(McpServerRecord {
        id: row.try_get("id").map_err(map_pg_err)?,
        user_id: if scope == "user" {
            Some(row.try_get("user_id").map_err(map_pg_err)?)
        } else {
            None
        },
        name: row.try_get("name").map_err(map_pg_err)?,
        description: row.try_get("description").map_err(map_pg_err)?,
        url: row.try_get("url").map_err(map_pg_err)?,
        headers_ciphertext: row.try_get("headers_ciphertext").map_err(map_pg_err)?,
        headers_nonce: row.try_get("headers_nonce").map_err(map_pg_err)?,
        header_keys: keys.0,
        timeout_secs: row.try_get("timeout_secs").map_err(map_pg_err)?,
        is_enabled: row.try_get("is_enabled").map_err(map_pg_err)?,
        scope: scope.to_string(),
        created_at: row.try_get("created_at").map_err(map_pg_err)?,
        updated_at: row.try_get("updated_at").map_err(map_pg_err)?,
    })
}

#[async_trait]
impl AiStore for PostgresAiStore {
    async fn list_models(&self) -> StoreResult<Vec<AiModelRecord>> {
        let rows = sqlx::query(
            "SELECT * FROM ai.models ORDER BY is_default DESC, name ASC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg_err)?;
        rows.iter().map(scan_model).collect()
    }

    async fn get_model(&self, id: &str) -> StoreResult<AiModelRecord> {
        let row = sqlx::query("SELECT * FROM ai.models WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        scan_model(&row)
    }

    async fn get_model_by_name(&self, name: &str) -> StoreResult<AiModelRecord> {
        let row = sqlx::query(
            "SELECT * FROM ai.models WHERE id = $1 OR LOWER(name) = LOWER($1) LIMIT 1",
        )
        .bind(name.trim())
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg_err)?;
        scan_model(&row)
    }

    async fn upsert_model(&self, mut model: AiModelRecord) -> StoreResult<AiModelRecord> {
        if model.id.is_empty() {
            model.id = Uuid::new_v4().to_string();
        }
        let mut tx = self.pool.begin().await.map_err(map_pg_err)?;
        if model.is_default {
            sqlx::query("UPDATE ai.models SET is_default = FALSE WHERE model_type = $1 AND id <> $2")
                .bind(&model.model_type)
                .bind(&model.id)
                .execute(&mut *tx)
                .await
                .map_err(map_pg_err)?;
        }
        let row = sqlx::query(
            r#"
            INSERT INTO ai.models (
                id, name, provider, model_type, model_id, wire_api, base_url,
                api_key_ciphertext, api_key_nonce, endpoints, endpoint_strategy,
                compat, request_overrides, supports_images, supports_reasoning,
                thinking_prefill, thinking_levels, default_thinking_level,
                context_window, max_tokens,
                input_price_per_1m, output_price_per_1m,
                is_default, is_enabled, max_concurrency, updated_at
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,NOW()
            )
            ON CONFLICT (id) DO UPDATE SET
                name = EXCLUDED.name,
                provider = EXCLUDED.provider,
                model_type = EXCLUDED.model_type,
                model_id = EXCLUDED.model_id,
                wire_api = EXCLUDED.wire_api,
                base_url = EXCLUDED.base_url,
                api_key_ciphertext = EXCLUDED.api_key_ciphertext,
                api_key_nonce = EXCLUDED.api_key_nonce,
                endpoints = EXCLUDED.endpoints,
                endpoint_strategy = EXCLUDED.endpoint_strategy,
                compat = EXCLUDED.compat,
                request_overrides = EXCLUDED.request_overrides,
                supports_images = EXCLUDED.supports_images,
                supports_reasoning = EXCLUDED.supports_reasoning,
                thinking_prefill = EXCLUDED.thinking_prefill,
                thinking_levels = EXCLUDED.thinking_levels,
                default_thinking_level = EXCLUDED.default_thinking_level,
                context_window = EXCLUDED.context_window,
                max_tokens = EXCLUDED.max_tokens,
                input_price_per_1m = EXCLUDED.input_price_per_1m,
                output_price_per_1m = EXCLUDED.output_price_per_1m,
                is_default = EXCLUDED.is_default,
                is_enabled = EXCLUDED.is_enabled,
                max_concurrency = EXCLUDED.max_concurrency,
                updated_at = NOW()
            RETURNING *
            "#,
        )
        .bind(&model.id)
        .bind(&model.name)
        .bind(&model.provider)
        .bind(&model.model_type)
        .bind(&model.model_id)
        .bind(&model.wire_api)
        .bind(&model.base_url)
        .bind(&model.api_key_ciphertext)
        .bind(&model.api_key_nonce)
        .bind(Json(&model.endpoints))
        .bind(&model.endpoint_strategy)
        .bind(Json(&model.compat))
        .bind(Json(&model.request_overrides))
        .bind(model.supports_images)
        .bind(model.supports_reasoning)
        .bind(model.thinking_prefill)
        .bind(Json(&model.thinking_levels))
        .bind(&model.default_thinking_level)
        .bind(model.context_window)
        .bind(model.max_tokens)
        .bind(model.input_price_per_1m)
        .bind(model.output_price_per_1m)
        .bind(model.is_default)
        .bind(model.is_enabled)
        .bind(model.max_concurrency)
        .fetch_one(&mut *tx)
        .await
        .map_err(map_pg_err)?;
        tx.commit().await.map_err(map_pg_err)?;
        scan_model(&row)
    }

    async fn delete_model(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.models WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn get_agent_config(&self) -> StoreResult<WorkspaceAgentConfig> {
        let row_opt = sqlx::query("SELECT * FROM ai.workspace_agents WHERE key = 'default'")
            .fetch_optional(&self.pool)
            .await
            .map_err(map_pg_err)?;
        let Some(row) = row_opt else {
            return Ok(WorkspaceAgentConfig::default());
        };
        let hosts: Json<Vec<String>> = row.try_get("mcp_allowed_hosts").map_err(map_pg_err)?;
        let raw_pm: String = row
            .try_get("default_permission_mode")
            .unwrap_or_else(|_| default_permission_mode());
        Ok(WorkspaceAgentConfig {
            key: row.try_get("key").map_err(map_pg_err)?,
            name: row.try_get("name").map_err(map_pg_err)?,
            default_model_id: row.try_get("default_model_id").map_err(map_pg_err)?,
            system_prompt: row.try_get("system_prompt").map_err(map_pg_err)?,
            thinking_level: row.try_get("thinking_level").map_err(map_pg_err)?,
            default_permission_mode: normalize_permission_mode(&raw_pm),
            max_tool_turns: row.try_get("max_tool_turns").map_err(map_pg_err)?,
            tool_timeout_secs: row.try_get("tool_timeout_secs").map_err(map_pg_err)?,
            allow_user_mcp: row.try_get("allow_user_mcp").map_err(map_pg_err)?,
            allow_user_skills: row.try_get("allow_user_skills").map_err(map_pg_err)?,
            mcp_allowed_hosts: hosts.0,
            updated_at: row.try_get("updated_at").map_err(map_pg_err)?,
        })
    }

    async fn save_agent_config(
        &self,
        cfg: WorkspaceAgentConfig,
    ) -> StoreResult<WorkspaceAgentConfig> {
        let perm_mode = normalize_permission_mode(&cfg.default_permission_mode);
        sqlx::query(
            r#"
            INSERT INTO ai.workspace_agents (
                key, name, default_model_id, system_prompt, thinking_level, default_permission_mode,
                max_tool_turns, tool_timeout_secs, allow_user_mcp, allow_user_skills,
                mcp_allowed_hosts, updated_at
            ) VALUES ('default',$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,NOW())
            ON CONFLICT (key) DO UPDATE SET
                name = EXCLUDED.name,
                default_model_id = EXCLUDED.default_model_id,
                system_prompt = EXCLUDED.system_prompt,
                thinking_level = EXCLUDED.thinking_level,
                default_permission_mode = EXCLUDED.default_permission_mode,
                max_tool_turns = EXCLUDED.max_tool_turns,
                tool_timeout_secs = EXCLUDED.tool_timeout_secs,
                allow_user_mcp = EXCLUDED.allow_user_mcp,
                allow_user_skills = EXCLUDED.allow_user_skills,
                mcp_allowed_hosts = EXCLUDED.mcp_allowed_hosts,
                updated_at = NOW()
            "#,
        )
        .bind(&cfg.name)
        .bind(&cfg.default_model_id)
        .bind(&cfg.system_prompt)
        .bind(&cfg.thinking_level)
        .bind(&perm_mode)
        .bind(cfg.max_tool_turns)
        .bind(cfg.tool_timeout_secs)
        .bind(cfg.allow_user_mcp)
        .bind(cfg.allow_user_skills)
        .bind(Json(&cfg.mcp_allowed_hosts))
        .execute(&self.pool)
        .await
        .map_err(map_pg_err)?;
        self.get_agent_config().await
    }

    async fn list_projects(&self, user_id: &str) -> StoreResult<Vec<WorkspaceProject>> {
        let rows = sqlx::query(
            "SELECT * FROM ai.workspace_projects WHERE user_id = $1 ORDER BY updated_at DESC",
        )
        .bind(user_id)
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg_err)?;
        rows.iter()
            .map(|r| {
                Ok(WorkspaceProject {
                    id: r.try_get("id").map_err(map_pg_err)?,
                    user_id: r.try_get("user_id").map_err(map_pg_err)?,
                    name: r.try_get("name").map_err(map_pg_err)?,
                    description: r.try_get("description").map_err(map_pg_err)?,
                    testx_project_id: r.try_get("testx_project_id").map_err(map_pg_err)?,
                    system_prompt: r.try_get("system_prompt").map_err(map_pg_err)?,
                    default_model_id: r.try_get("default_model_id").map_err(map_pg_err)?,
                    created_at: r.try_get("created_at").map_err(map_pg_err)?,
                    updated_at: r.try_get("updated_at").map_err(map_pg_err)?,
                })
            })
            .collect()
    }

    async fn get_project(&self, id: &str) -> StoreResult<WorkspaceProject> {
        let r = sqlx::query("SELECT * FROM ai.workspace_projects WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        Ok(WorkspaceProject {
            id: r.try_get("id").map_err(map_pg_err)?,
            user_id: r.try_get("user_id").map_err(map_pg_err)?,
            name: r.try_get("name").map_err(map_pg_err)?,
            description: r.try_get("description").map_err(map_pg_err)?,
            testx_project_id: r.try_get("testx_project_id").map_err(map_pg_err)?,
            system_prompt: r.try_get("system_prompt").map_err(map_pg_err)?,
            default_model_id: r.try_get("default_model_id").map_err(map_pg_err)?,
            created_at: r.try_get("created_at").map_err(map_pg_err)?,
            updated_at: r.try_get("updated_at").map_err(map_pg_err)?,
        })
    }

    async fn upsert_project(&self, mut project: WorkspaceProject) -> StoreResult<WorkspaceProject> {
        if project.id.is_empty() {
            project.id = Uuid::new_v4().to_string();
        }
        sqlx::query(
            r#"
            INSERT INTO ai.workspace_projects (
                id, user_id, name, description, testx_project_id, system_prompt, default_model_id, updated_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,NOW())
            ON CONFLICT (id) DO UPDATE SET
                name = EXCLUDED.name,
                description = EXCLUDED.description,
                testx_project_id = EXCLUDED.testx_project_id,
                system_prompt = EXCLUDED.system_prompt,
                default_model_id = EXCLUDED.default_model_id,
                updated_at = NOW()
            "#,
        )
        .bind(&project.id)
        .bind(&project.user_id)
        .bind(&project.name)
        .bind(&project.description)
        .bind(&project.testx_project_id)
        .bind(&project.system_prompt)
        .bind(&project.default_model_id)
        .execute(&self.pool)
        .await
        .map_err(map_pg_err)?;
        self.get_project(&project.id).await
    }

    async fn delete_project(&self, id: &str) -> StoreResult<()> {
        let mut tx = self.pool.begin().await.map_err(map_pg_err)?;
        sqlx::query("UPDATE ai.sessions SET project_id = NULL WHERE project_id = $1")
            .bind(id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg_err)?;
        let res = sqlx::query("DELETE FROM ai.workspace_projects WHERE id = $1")
            .bind(id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg_err)?;
        tx.commit().await.map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn list_sessions(
        &self,
        user_id: &str,
        include_archived: bool,
    ) -> StoreResult<Vec<AiSessionRecord>> {
        let sql = if include_archived {
            "SELECT * FROM ai.sessions WHERE user_id = $1 ORDER BY updated_at DESC LIMIT 200"
        } else {
            "SELECT * FROM ai.sessions WHERE user_id = $1 AND is_archived = FALSE ORDER BY updated_at DESC LIMIT 200"
        };
        let rows = sqlx::query(sql)
            .bind(user_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?;
        rows.iter().map(scan_session).collect()
    }

    async fn get_session(&self, id: &str) -> StoreResult<AiSessionRecord> {
        let row = sqlx::query("SELECT * FROM ai.sessions WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        scan_session(&row)
    }

    async fn get_session_by_share_token(&self, token: &str) -> StoreResult<AiSessionRecord> {
        let tok = token.trim();
        if tok.is_empty() {
            return Err(StoreError::NotFound);
        }
        let row = sqlx::query(
            "SELECT * FROM ai.sessions WHERE share_token = $1 AND share_token IS NOT NULL AND share_token <> ''",
        )
        .bind(tok)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg_err)?;
        scan_session(&row)
    }

    async fn upsert_session(&self, mut session: AiSessionRecord) -> StoreResult<AiSessionRecord> {
        if session.id.is_empty() {
            session.id = Uuid::new_v4().to_string();
        }
        let perm_mode = normalize_permission_mode(&session.permission_mode);
        let share_token = session
            .share_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let row = sqlx::query(
            r#"
            INSERT INTO ai.sessions (
                id, user_id, username, project_id, title, model_id, thinking_level,
                permission_mode, parent_session_id, is_archived, share_token, shared_at,
                last_seq, message_count, updated_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,NOW())
            ON CONFLICT (id) DO UPDATE SET
                project_id = EXCLUDED.project_id,
                title = EXCLUDED.title,
                model_id = EXCLUDED.model_id,
                thinking_level = EXCLUDED.thinking_level,
                permission_mode = EXCLUDED.permission_mode,
                is_archived = EXCLUDED.is_archived,
                share_token = EXCLUDED.share_token,
                shared_at = EXCLUDED.shared_at,
                last_seq = GREATEST(ai.sessions.last_seq, EXCLUDED.last_seq),
                message_count = EXCLUDED.message_count,
                updated_at = NOW()
            RETURNING *
            "#,
        )
        .bind(&session.id)
        .bind(&session.user_id)
        .bind(&session.username)
        .bind(&session.project_id)
        .bind(&session.title)
        .bind(&session.model_id)
        .bind(&session.thinking_level)
        .bind(&perm_mode)
        .bind(&session.parent_session_id)
        .bind(session.is_archived)
        .bind(&share_token)
        .bind(session.shared_at)
        .bind(session.last_seq)
        .bind(session.message_count)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg_err)?;
        scan_session(&row)
    }

    async fn delete_session(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.sessions WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn append_session_mutations(
        &self,
        session_id: &str,
        mutations: &[Value],
    ) -> StoreResult<i64> {
        if mutations.is_empty() {
            let s = self.get_session(session_id).await?;
            return Ok(s.last_seq);
        }
        let mut tx = self.pool.begin().await.map_err(map_pg_err)?;
        // 按 session 行级加锁，避免并发工具调用同时写入同一会话触发 uq_ai_session_mutations_seq 冲突
        sqlx::query("SELECT id FROM ai.sessions WHERE id = $1 FOR UPDATE")
            .bind(session_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(map_pg_err)?;
        let cur: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(seq), 0) FROM ai.session_mutations WHERE session_id = $1",
        )
        .bind(session_id)
        .fetch_one(&mut *tx)
        .await
        .map_err(map_pg_err)?;
        let mut seq = cur;
        for m in mutations {
            seq += 1;
            sqlx::query(
                "INSERT INTO ai.session_mutations (session_id, seq, mutation) VALUES ($1, $2, $3)",
            )
            .bind(session_id)
            .bind(seq)
            .bind(Json(m))
            .execute(&mut *tx)
            .await
            .map_err(map_pg_err)?;
        }
        sqlx::query(
            "UPDATE ai.sessions SET last_seq = $2, updated_at = NOW() WHERE id = $1",
        )
        .bind(session_id)
        .bind(seq)
        .execute(&mut *tx)
        .await
        .map_err(map_pg_err)?;
        tx.commit().await.map_err(map_pg_err)?;
        Ok(seq)
    }

    async fn load_session_mutations(&self, session_id: &str) -> StoreResult<Vec<(i64, Value)>> {
        let rows = sqlx::query(
            "SELECT seq, mutation FROM ai.session_mutations WHERE session_id = $1 ORDER BY seq ASC",
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let seq: i64 = r.try_get("seq").map_err(map_pg_err)?;
            let mut_json: Json<Value> = r.try_get("mutation").map_err(map_pg_err)?;
            out.push((seq, mut_json.0));
        }
        Ok(out)
    }

    async fn replace_session_mutations(
        &self,
        session_id: &str,
        mutations: &[Value],
    ) -> StoreResult<i64> {
        let mut tx = self.pool.begin().await.map_err(map_pg_err)?;
        // 按 session 行级加锁，串行化同一会话的快照覆盖，杜绝并发工具落库冲突
        sqlx::query("SELECT id FROM ai.sessions WHERE id = $1 FOR UPDATE")
            .bind(session_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(map_pg_err)?;
        sqlx::query("DELETE FROM ai.session_mutations WHERE session_id = $1")
            .bind(session_id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg_err)?;
        let mut seq = 0i64;
        for m in mutations {
            seq += 1;
            sqlx::query(
                "INSERT INTO ai.session_mutations (session_id, seq, mutation) VALUES ($1, $2, $3)",
            )
            .bind(session_id)
            .bind(seq)
            .bind(Json(m))
            .execute(&mut *tx)
            .await
            .map_err(map_pg_err)?;
        }
        sqlx::query(
            "UPDATE ai.sessions SET last_seq = $2, updated_at = NOW() WHERE id = $1",
        )
        .bind(session_id)
        .bind(seq)
        .execute(&mut *tx)
        .await
        .map_err(map_pg_err)?;
        tx.commit().await.map_err(map_pg_err)?;
        Ok(seq)
    }

    async fn list_global_skills(&self) -> StoreResult<Vec<SkillRecord>> {
        let rows =
            sqlx::query("SELECT * FROM ai.skills ORDER BY is_builtin DESC, slug ASC")
                .fetch_all(&self.pool)
                .await
                .map_err(map_pg_err)?;
        rows.iter().map(|r| scan_skill(r, "global")).collect()
    }

    async fn get_global_skill(&self, id: &str) -> StoreResult<SkillRecord> {
        let row = sqlx::query("SELECT * FROM ai.skills WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        scan_skill(&row, "global")
    }

    async fn upsert_global_skill(&self, mut skill: SkillRecord) -> StoreResult<SkillRecord> {
        if skill.id.is_empty() {
            skill.id = Uuid::new_v4().to_string();
        }
        let row = sqlx::query(
            r#"
            INSERT INTO ai.skills (id, slug, name, description, content, files, is_builtin, is_enabled, updated_at)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,NOW())
            ON CONFLICT (slug) DO UPDATE SET
                name = EXCLUDED.name,
                description = EXCLUDED.description,
                content = EXCLUDED.content,
                files = EXCLUDED.files,
                is_enabled = EXCLUDED.is_enabled,
                updated_at = NOW()
            RETURNING *
            "#,
        )
        .bind(&skill.id)
        .bind(&skill.slug)
        .bind(&skill.name)
        .bind(&skill.description)
        .bind(&skill.content)
        .bind(Json(&skill.files))
        .bind(skill.is_builtin)
        .bind(skill.is_enabled)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg_err)?;
        scan_skill(&row, "global")
    }

    async fn delete_global_skill(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.skills WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn list_user_skills(&self, user_id: &str) -> StoreResult<Vec<SkillRecord>> {
        let rows = sqlx::query("SELECT * FROM ai.user_skills WHERE user_id = $1 ORDER BY slug ASC")
            .bind(user_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?;
        rows.iter().map(|r| scan_skill(r, "user")).collect()
    }

    async fn get_user_skill(&self, id: &str) -> StoreResult<SkillRecord> {
        let row = sqlx::query("SELECT * FROM ai.user_skills WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        scan_skill(&row, "user")
    }

    async fn upsert_user_skill(&self, mut skill: SkillRecord) -> StoreResult<SkillRecord> {
        if skill.id.is_empty() {
            skill.id = Uuid::new_v4().to_string();
        }
        let uid = skill.user_id.clone().unwrap_or_default();
        let row = sqlx::query(
            r#"
            INSERT INTO ai.user_skills (id, user_id, slug, name, description, content, files, is_enabled, updated_at)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,NOW())
            ON CONFLICT (user_id, slug) DO UPDATE SET
                name = EXCLUDED.name,
                description = EXCLUDED.description,
                content = EXCLUDED.content,
                files = EXCLUDED.files,
                is_enabled = EXCLUDED.is_enabled,
                updated_at = NOW()
            RETURNING *
            "#,
        )
        .bind(&skill.id)
        .bind(&uid)
        .bind(&skill.slug)
        .bind(&skill.name)
        .bind(&skill.description)
        .bind(&skill.content)
        .bind(Json(&skill.files))
        .bind(skill.is_enabled)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg_err)?;
        scan_skill(&row, "user")
    }

    async fn delete_user_skill(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.user_skills WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn list_global_mcp_servers(&self) -> StoreResult<Vec<McpServerRecord>> {
        let rows = sqlx::query("SELECT * FROM ai.mcp_servers ORDER BY name ASC")
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?;
        rows.iter().map(|r| scan_mcp(r, "global")).collect()
    }

    async fn get_global_mcp_server(&self, id: &str) -> StoreResult<McpServerRecord> {
        let row = sqlx::query("SELECT * FROM ai.mcp_servers WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        scan_mcp(&row, "global")
    }

    async fn upsert_global_mcp_server(
        &self,
        mut srv: McpServerRecord,
    ) -> StoreResult<McpServerRecord> {
        if srv.id.is_empty() {
            srv.id = Uuid::new_v4().to_string();
        }
        let row = sqlx::query(
            r#"
            INSERT INTO ai.mcp_servers (
                id, name, description, url, headers_ciphertext, headers_nonce, header_keys, timeout_secs, is_enabled, updated_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,NOW())
            ON CONFLICT (id) DO UPDATE SET
                name = EXCLUDED.name,
                description = EXCLUDED.description,
                url = EXCLUDED.url,
                headers_ciphertext = EXCLUDED.headers_ciphertext,
                headers_nonce = EXCLUDED.headers_nonce,
                header_keys = EXCLUDED.header_keys,
                timeout_secs = EXCLUDED.timeout_secs,
                is_enabled = EXCLUDED.is_enabled,
                updated_at = NOW()
            RETURNING *
            "#,
        )
        .bind(&srv.id)
        .bind(&srv.name)
        .bind(&srv.description)
        .bind(&srv.url)
        .bind(&srv.headers_ciphertext)
        .bind(&srv.headers_nonce)
        .bind(Json(&srv.header_keys))
        .bind(srv.timeout_secs)
        .bind(srv.is_enabled)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg_err)?;
        scan_mcp(&row, "global")
    }

    async fn delete_global_mcp_server(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.mcp_servers WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn list_user_mcp_servers(&self, user_id: &str) -> StoreResult<Vec<McpServerRecord>> {
        let rows =
            sqlx::query("SELECT * FROM ai.user_mcp_servers WHERE user_id = $1 ORDER BY name ASC")
                .bind(user_id)
                .fetch_all(&self.pool)
                .await
                .map_err(map_pg_err)?;
        rows.iter().map(|r| scan_mcp(r, "user")).collect()
    }

    async fn get_user_mcp_server(&self, id: &str) -> StoreResult<McpServerRecord> {
        let row = sqlx::query("SELECT * FROM ai.user_mcp_servers WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        scan_mcp(&row, "user")
    }

    async fn upsert_user_mcp_server(
        &self,
        mut srv: McpServerRecord,
    ) -> StoreResult<McpServerRecord> {
        if srv.id.is_empty() {
            srv.id = Uuid::new_v4().to_string();
        }
        let uid = srv.user_id.clone().unwrap_or_default();
        let row = sqlx::query(
            r#"
            INSERT INTO ai.user_mcp_servers (
                id, user_id, name, description, url, headers_ciphertext, headers_nonce, header_keys, timeout_secs, is_enabled, updated_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,NOW())
            ON CONFLICT (id) DO UPDATE SET
                name = EXCLUDED.name,
                description = EXCLUDED.description,
                url = EXCLUDED.url,
                headers_ciphertext = EXCLUDED.headers_ciphertext,
                headers_nonce = EXCLUDED.headers_nonce,
                header_keys = EXCLUDED.header_keys,
                timeout_secs = EXCLUDED.timeout_secs,
                is_enabled = EXCLUDED.is_enabled,
                updated_at = NOW()
            RETURNING *
            "#,
        )
        .bind(&srv.id)
        .bind(&uid)
        .bind(&srv.name)
        .bind(&srv.description)
        .bind(&srv.url)
        .bind(&srv.headers_ciphertext)
        .bind(&srv.headers_nonce)
        .bind(Json(&srv.header_keys))
        .bind(srv.timeout_secs)
        .bind(srv.is_enabled)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg_err)?;
        scan_mcp(&row, "user")
    }

    async fn delete_user_mcp_server(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.user_mcp_servers WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn get_user_prefs(&self, user_id: &str) -> StoreResult<UserWorkspacePrefs> {
        let row_opt = sqlx::query("SELECT * FROM ai.user_workspaces WHERE user_id = $1")
            .bind(user_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(map_pg_err)?;
        let Some(r) = row_opt else {
            return Ok(UserWorkspacePrefs {
                user_id: user_id.to_string(),
                updated_at: Utc::now(),
                ..Default::default()
            });
        };
        let ds: Json<Vec<String>> = r.try_get("disabled_skill_ids").map_err(map_pg_err)?;
        let dm: Json<Vec<String>> = r.try_get("disabled_mcp_ids").map_err(map_pg_err)?;
        Ok(UserWorkspacePrefs {
            user_id: r.try_get("user_id").map_err(map_pg_err)?,
            preferred_model_id: r.try_get("preferred_model_id").map_err(map_pg_err)?,
            disabled_skill_ids: ds.0,
            disabled_mcp_ids: dm.0,
            updated_at: r.try_get("updated_at").map_err(map_pg_err)?,
        })
    }

    async fn save_user_prefs(&self, prefs: UserWorkspacePrefs) -> StoreResult<UserWorkspacePrefs> {
        sqlx::query(
            r#"
            INSERT INTO ai.user_workspaces (user_id, preferred_model_id, disabled_skill_ids, disabled_mcp_ids, updated_at)
            VALUES ($1,$2,$3,$4,NOW())
            ON CONFLICT (user_id) DO UPDATE SET
                preferred_model_id = EXCLUDED.preferred_model_id,
                disabled_skill_ids = EXCLUDED.disabled_skill_ids,
                disabled_mcp_ids = EXCLUDED.disabled_mcp_ids,
                updated_at = NOW()
            "#,
        )
        .bind(&prefs.user_id)
        .bind(&prefs.preferred_model_id)
        .bind(Json(&prefs.disabled_skill_ids))
        .bind(Json(&prefs.disabled_mcp_ids))
        .execute(&self.pool)
        .await
        .map_err(map_pg_err)?;
        self.get_user_prefs(&prefs.user_id).await
    }

    async fn create_attachment(&self, mut rec: AttachmentRecord) -> StoreResult<AttachmentRecord> {
        if rec.id.is_empty() {
            rec.id = Uuid::new_v4().to_string();
        }
        sqlx::query(
            r#"
            INSERT INTO ai.attachments (
                id, user_id, session_id, filename, mime_type, kind, size_bytes, storage_path, text_preview, expires_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
            "#,
        )
        .bind(&rec.id)
        .bind(&rec.user_id)
        .bind(&rec.session_id)
        .bind(&rec.filename)
        .bind(&rec.mime_type)
        .bind(&rec.kind)
        .bind(rec.size_bytes)
        .bind(&rec.storage_path)
        .bind(&rec.text_preview)
        .bind(rec.expires_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg_err)?;
        self.get_attachment(&rec.id).await
    }

    async fn get_attachment(&self, id: &str) -> StoreResult<AttachmentRecord> {
        let r = sqlx::query("SELECT * FROM ai.attachments WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?;
        Ok(AttachmentRecord {
            id: r.try_get("id").map_err(map_pg_err)?,
            user_id: r.try_get("user_id").map_err(map_pg_err)?,
            session_id: r.try_get("session_id").map_err(map_pg_err)?,
            filename: r.try_get("filename").map_err(map_pg_err)?,
            mime_type: r.try_get("mime_type").map_err(map_pg_err)?,
            kind: r.try_get("kind").map_err(map_pg_err)?,
            size_bytes: r.try_get("size_bytes").map_err(map_pg_err)?,
            storage_path: r.try_get("storage_path").map_err(map_pg_err)?,
            text_preview: r.try_get("text_preview").map_err(map_pg_err)?,
            expires_at: r.try_get("expires_at").map_err(map_pg_err)?,
            created_at: r.try_get("created_at").map_err(map_pg_err)?,
        })
    }

    async fn list_attachments(
        &self,
        user_id: &str,
        session_id: &str,
    ) -> StoreResult<Vec<AttachmentRecord>> {
        let rows = if session_id.is_empty() {
            sqlx::query(
                "SELECT * FROM ai.attachments WHERE user_id = $1 ORDER BY created_at DESC LIMIT 100",
            )
            .bind(user_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?
        } else {
            sqlx::query(
                "SELECT * FROM ai.attachments WHERE user_id = $1 AND session_id = $2 ORDER BY created_at DESC LIMIT 100",
            )
            .bind(user_id)
            .bind(session_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?
        };
        rows.iter()
            .map(|r| {
                Ok(AttachmentRecord {
                    id: r.try_get("id").map_err(map_pg_err)?,
                    user_id: r.try_get("user_id").map_err(map_pg_err)?,
                    session_id: r.try_get("session_id").map_err(map_pg_err)?,
                    filename: r.try_get("filename").map_err(map_pg_err)?,
                    mime_type: r.try_get("mime_type").map_err(map_pg_err)?,
                    kind: r.try_get("kind").map_err(map_pg_err)?,
                    size_bytes: r.try_get("size_bytes").map_err(map_pg_err)?,
                    storage_path: r.try_get("storage_path").map_err(map_pg_err)?,
                    text_preview: r.try_get("text_preview").map_err(map_pg_err)?,
                    expires_at: r.try_get("expires_at").map_err(map_pg_err)?,
                    created_at: r.try_get("created_at").map_err(map_pg_err)?,
                })
            })
            .collect()
    }

    async fn delete_attachment(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.attachments WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg_err)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn delete_expired_attachments(
        &self,
        now: DateTime<Utc>,
    ) -> StoreResult<Vec<AttachmentRecord>> {
        let rows = sqlx::query("DELETE FROM ai.attachments WHERE expires_at < $1 RETURNING *")
            .bind(now)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?;
        rows.iter()
            .map(|r| {
                Ok(AttachmentRecord {
                    id: r.try_get("id").map_err(map_pg_err)?,
                    user_id: r.try_get("user_id").map_err(map_pg_err)?,
                    session_id: r.try_get("session_id").map_err(map_pg_err)?,
                    filename: r.try_get("filename").map_err(map_pg_err)?,
                    mime_type: r.try_get("mime_type").map_err(map_pg_err)?,
                    kind: r.try_get("kind").map_err(map_pg_err)?,
                    size_bytes: r.try_get("size_bytes").map_err(map_pg_err)?,
                    storage_path: r.try_get("storage_path").map_err(map_pg_err)?,
                    text_preview: r.try_get("text_preview").map_err(map_pg_err)?,
                    expires_at: r.try_get("expires_at").map_err(map_pg_err)?,
                    created_at: r.try_get("created_at").map_err(map_pg_err)?,
                })
            })
            .collect()
    }

    async fn record_usage(&self, entry: UsageLedgerEntry) -> StoreResult<()> {
        sqlx::query(
            r#"
            INSERT INTO ai.usage_ledger (
                user_id, username, session_id, project_id, model_id, model_name,
                provider, endpoint_url, input_tokens, output_tokens, cached_tokens,
                estimated_cost_usd, latency_ms, status, error_message
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
            "#,
        )
        .bind(&entry.user_id)
        .bind(&entry.username)
        .bind(&entry.session_id)
        .bind(&entry.project_id)
        .bind(&entry.model_id)
        .bind(&entry.model_name)
        .bind(&entry.provider)
        .bind(&entry.endpoint_url)
        .bind(entry.input_tokens)
        .bind(entry.output_tokens)
        .bind(entry.cached_tokens)
        .bind(entry.estimated_cost_usd)
        .bind(entry.latency_ms)
        .bind(&entry.status)
        .bind(&entry.error_message)
        .execute(&self.pool)
        .await
        .map_err(map_pg_err)?;
        Ok(())
    }

    async fn query_usage_summary(
        &self,
        days: i64,
        user_id: Option<&str>,
        limit: usize,
    ) -> StoreResult<UsageSummaryResponse> {
        let cutoff = Utc::now() - Duration::days(days.clamp(1, 365));
        let agg = if let Some(uid) = user_id {
            sqlx::query(
                r#"
                SELECT
                    COUNT(*)::bigint AS total_requests,
                    COUNT(*) FILTER (WHERE status <> 'ok')::bigint AS error_requests,
                    COALESCE(SUM(input_tokens), 0)::bigint AS total_input_tokens,
                    COALESCE(SUM(output_tokens), 0)::bigint AS total_output_tokens,
                    COALESCE(SUM(cached_tokens), 0)::bigint AS total_cached_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0)::double precision AS total_cost_usd
                FROM ai.usage_ledger
                WHERE created_at >= $1 AND user_id = $2
                "#,
            )
            .bind(cutoff)
            .bind(uid)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?
        } else {
            sqlx::query(
                r#"
                SELECT
                    COUNT(*)::bigint AS total_requests,
                    COUNT(*) FILTER (WHERE status <> 'ok')::bigint AS error_requests,
                    COALESCE(SUM(input_tokens), 0)::bigint AS total_input_tokens,
                    COALESCE(SUM(output_tokens), 0)::bigint AS total_output_tokens,
                    COALESCE(SUM(cached_tokens), 0)::bigint AS total_cached_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0)::double precision AS total_cost_usd
                FROM ai.usage_ledger
                WHERE created_at >= $1
                "#,
            )
            .bind(cutoff)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg_err)?
        };

        let effective_limit = limit.clamp(1, 100);
        let recent_rows = if let Some(uid) = user_id {
            sqlx::query(
                "SELECT * FROM ai.usage_ledger WHERE created_at >= $1 AND user_id = $2 ORDER BY created_at DESC LIMIT $3",
            )
            .bind(cutoff)
            .bind(uid)
            .bind(effective_limit as i64)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?
        } else {
            sqlx::query(
                "SELECT * FROM ai.usage_ledger WHERE created_at >= $1 ORDER BY created_at DESC LIMIT $2",
            )
            .bind(cutoff)
            .bind(effective_limit as i64)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg_err)?
        };

        let recent = recent_rows
            .iter()
            .map(|r| {
                Ok(UsageLedgerEntry {
                    id: r.try_get("id").map_err(map_pg_err)?,
                    user_id: r.try_get("user_id").map_err(map_pg_err)?,
                    username: r.try_get("username").map_err(map_pg_err)?,
                    session_id: r.try_get("session_id").map_err(map_pg_err)?,
                    project_id: r.try_get("project_id").map_err(map_pg_err)?,
                    model_id: r.try_get("model_id").map_err(map_pg_err)?,
                    model_name: r.try_get("model_name").map_err(map_pg_err)?,
                    provider: r.try_get("provider").map_err(map_pg_err)?,
                    endpoint_url: r.try_get("endpoint_url").map_err(map_pg_err)?,
                    input_tokens: r.try_get("input_tokens").map_err(map_pg_err)?,
                    output_tokens: r.try_get("output_tokens").map_err(map_pg_err)?,
                    cached_tokens: r.try_get("cached_tokens").map_err(map_pg_err)?,
                    estimated_cost_usd: r.try_get("estimated_cost_usd").map_err(map_pg_err)?,
                    latency_ms: r.try_get("latency_ms").map_err(map_pg_err)?,
                    status: r.try_get("status").map_err(map_pg_err)?,
                    error_message: r.try_get("error_message").map_err(map_pg_err)?,
                    created_at: r.try_get("created_at").map_err(map_pg_err)?,
                })
            })
            .collect::<StoreResult<Vec<_>>>()?;

        Ok(UsageSummaryResponse {
            total_requests: agg.try_get("total_requests").map_err(map_pg_err)?,
            error_requests: agg.try_get("error_requests").map_err(map_pg_err)?,
            total_input_tokens: agg.try_get("total_input_tokens").map_err(map_pg_err)?,
            total_output_tokens: agg.try_get("total_output_tokens").map_err(map_pg_err)?,
            total_cached_tokens: agg.try_get("total_cached_tokens").map_err(map_pg_err)?,
            total_cost_usd: agg.try_get("total_cost_usd").map_err(map_pg_err)?,
            recent_limit: effective_limit,
            recent,
        })
    }
}
