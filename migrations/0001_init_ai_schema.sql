-- TestX AI Sidecar 独立 PostgreSQL Schema（与 testx-ng 共享 PG 16 实例，隔离在 ai schema）

CREATE SCHEMA IF NOT EXISTS ai;

-- 1. 模型目录与多端点配置（API Key 仅以 AES-256-GCM 密文落库）
CREATE TABLE IF NOT EXISTS ai.models (
    id                      VARCHAR(36) PRIMARY KEY,
    name                    VARCHAR(150) NOT NULL UNIQUE,
    provider                VARCHAR(40) NOT NULL DEFAULT 'custom',
    model_type              VARCHAR(20) NOT NULL DEFAULT 'chat', -- chat / embedding / rerank
    model_id                VARCHAR(200) NOT NULL,
    wire_api                VARCHAR(32) NOT NULL DEFAULT 'chat_completions', -- chat_completions / responses
    base_url                VARCHAR(500) NOT NULL DEFAULT '',
    api_key_ciphertext      TEXT NOT NULL DEFAULT '',
    api_key_nonce           VARCHAR(64) NOT NULL DEFAULT '',
    endpoints               JSONB NOT NULL DEFAULT '[]'::jsonb,
    endpoint_strategy       VARCHAR(20) NOT NULL DEFAULT 'failover', -- failover / balanced
    compat                  JSONB NOT NULL DEFAULT '{}'::jsonb,
    request_overrides       JSONB NOT NULL DEFAULT '{}'::jsonb,
    supports_images         BOOLEAN NOT NULL DEFAULT FALSE,
    supports_reasoning      BOOLEAN NOT NULL DEFAULT TRUE,
    thinking_prefill        BOOLEAN NOT NULL DEFAULT FALSE,
    context_window          INTEGER NOT NULL DEFAULT 128000,
    max_tokens              INTEGER NOT NULL DEFAULT 8192,
    input_price_per_1m      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    output_price_per_1m     DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    is_default              BOOLEAN NOT NULL DEFAULT FALSE,
    is_enabled              BOOLEAN NOT NULL DEFAULT TRUE,
    max_concurrency         INTEGER NOT NULL DEFAULT 0,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_models_type_enabled ON ai.models (model_type, is_enabled);

-- 2. 智能体全局默认配置（单行 key='default'）
CREATE TABLE IF NOT EXISTS ai.workspace_agents (
    key                     VARCHAR(64) PRIMARY KEY,
    name                    VARCHAR(120) NOT NULL DEFAULT '小测',
    default_model_id        VARCHAR(36),
    system_prompt           TEXT NOT NULL DEFAULT '',
    thinking_level          VARCHAR(20) NOT NULL DEFAULT 'medium',
    max_tool_turns          INTEGER NOT NULL DEFAULT 24,
    tool_timeout_secs       INTEGER NOT NULL DEFAULT 90,
    allow_user_mcp          BOOLEAN NOT NULL DEFAULT TRUE,
    allow_user_skills       BOOLEAN NOT NULL DEFAULT TRUE,
    mcp_allowed_hosts       JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. 工作台会话分组项目
CREATE TABLE IF NOT EXISTS ai.workspace_projects (
    id                      VARCHAR(36) PRIMARY KEY,
    user_id                 VARCHAR(64) NOT NULL,
    name                    VARCHAR(120) NOT NULL,
    description             TEXT NOT NULL DEFAULT '',
    testx_project_id        VARCHAR(64) NOT NULL DEFAULT '',
    system_prompt           TEXT NOT NULL DEFAULT '',
    default_model_id        VARCHAR(36),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_workspace_projects_user ON ai.workspace_projects (user_id, updated_at DESC);

-- 4. 会话主表
CREATE TABLE IF NOT EXISTS ai.sessions (
    id                      VARCHAR(64) PRIMARY KEY,
    user_id                 VARCHAR(64) NOT NULL,
    username                VARCHAR(120) NOT NULL DEFAULT '',
    project_id              VARCHAR(36),
    title                   VARCHAR(200) NOT NULL DEFAULT '新对话',
    model_id                VARCHAR(36),
    thinking_level          VARCHAR(20) NOT NULL DEFAULT 'medium',
    parent_session_id       VARCHAR(64),
    is_archived             BOOLEAN NOT NULL DEFAULT FALSE,
    last_seq                BIGINT NOT NULL DEFAULT 0,
    message_count           INTEGER NOT NULL DEFAULT 0,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_sessions_user_updated ON ai.sessions (user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_sessions_project ON ai.sessions (project_id);

-- 5. rpi-harness SessionMutation 帧持久化表（唯一索引保序，无磁盘 JSONL 依赖）
CREATE TABLE IF NOT EXISTS ai.session_mutations (
    id                      BIGSERIAL PRIMARY KEY,
    session_id              VARCHAR(64) NOT NULL REFERENCES ai.sessions(id) ON DELETE CASCADE,
    seq                     BIGINT NOT NULL,
    mutation                JSONB NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ai_session_mutations_seq UNIQUE (session_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_ai_session_mutations_sid ON ai.session_mutations (session_id, seq ASC);

-- 6. 管理员共享技能目录（纯 Markdown，支持渐进式加载）
CREATE TABLE IF NOT EXISTS ai.skills (
    id                      VARCHAR(36) PRIMARY KEY,
    slug                    VARCHAR(120) NOT NULL UNIQUE,
    name                    VARCHAR(150) NOT NULL,
    description             TEXT NOT NULL DEFAULT '',
    content                 TEXT NOT NULL DEFAULT '',
    files                   JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_builtin              BOOLEAN NOT NULL DEFAULT FALSE,
    is_enabled              BOOLEAN NOT NULL DEFAULT TRUE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. 个人技能目录（仅当前用户可见）
CREATE TABLE IF NOT EXISTS ai.user_skills (
    id                      VARCHAR(36) PRIMARY KEY,
    user_id                 VARCHAR(64) NOT NULL,
    slug                    VARCHAR(120) NOT NULL,
    name                    VARCHAR(150) NOT NULL,
    description             TEXT NOT NULL DEFAULT '',
    content                 TEXT NOT NULL DEFAULT '',
    files                   JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_enabled              BOOLEAN NOT NULL DEFAULT TRUE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ai_user_skills_slug UNIQUE (user_id, slug)
);

-- 8. 管理员共享远程 Streamable HTTP MCP 目录（零本地 stdio）
CREATE TABLE IF NOT EXISTS ai.mcp_servers (
    id                      VARCHAR(36) PRIMARY KEY,
    name                    VARCHAR(120) NOT NULL UNIQUE,
    description             TEXT NOT NULL DEFAULT '',
    url                     VARCHAR(500) NOT NULL,
    headers_ciphertext      TEXT NOT NULL DEFAULT '',
    headers_nonce           VARCHAR(64) NOT NULL DEFAULT '',
    header_keys             JSONB NOT NULL DEFAULT '[]'::jsonb,
    timeout_secs            INTEGER NOT NULL DEFAULT 30,
    is_enabled              BOOLEAN NOT NULL DEFAULT TRUE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 9. 个人远程 Streamable HTTP MCP 目录
CREATE TABLE IF NOT EXISTS ai.user_mcp_servers (
    id                      VARCHAR(36) PRIMARY KEY,
    user_id                 VARCHAR(64) NOT NULL,
    name                    VARCHAR(120) NOT NULL,
    description             TEXT NOT NULL DEFAULT '',
    url                     VARCHAR(500) NOT NULL,
    headers_ciphertext      TEXT NOT NULL DEFAULT '',
    headers_nonce           VARCHAR(64) NOT NULL DEFAULT '',
    header_keys             JSONB NOT NULL DEFAULT '[]'::jsonb,
    timeout_secs            INTEGER NOT NULL DEFAULT 30,
    is_enabled              BOOLEAN NOT NULL DEFAULT TRUE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ai_user_mcp_name UNIQUE (user_id, name)
);

-- 10. 用户个人工作台偏好（启用技能/MCP 白名单、默认模型）
CREATE TABLE IF NOT EXISTS ai.user_workspaces (
    user_id                 VARCHAR(64) PRIMARY KEY,
    preferred_model_id      VARCHAR(36),
    disabled_skill_ids      JSONB NOT NULL DEFAULT '[]'::jsonb,
    disabled_mcp_ids        JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 11. 附件元数据（图片/日志/文档解析结果；原始文件落在附件目录，带 TTL 清理）
CREATE TABLE IF NOT EXISTS ai.attachments (
    id                      VARCHAR(36) PRIMARY KEY,
    user_id                 VARCHAR(64) NOT NULL,
    session_id              VARCHAR(64) NOT NULL DEFAULT '',
    filename                VARCHAR(255) NOT NULL,
    mime_type               VARCHAR(120) NOT NULL,
    kind                    VARCHAR(24) NOT NULL, -- image / text / document
    size_bytes              BIGINT NOT NULL DEFAULT 0,
    storage_path            VARCHAR(500) NOT NULL,
    text_preview            TEXT NOT NULL DEFAULT '',
    expires_at              TIMESTAMPTZ NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_attachments_user_session ON ai.attachments (user_id, session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_attachments_expires ON ai.attachments (expires_at);

-- 12. 模型网关用量与成本台账
CREATE TABLE IF NOT EXISTS ai.usage_ledger (
    id                      BIGSERIAL PRIMARY KEY,
    user_id                 VARCHAR(64) NOT NULL DEFAULT '',
    username                VARCHAR(120) NOT NULL DEFAULT '',
    session_id              VARCHAR(64) NOT NULL DEFAULT '',
    project_id              VARCHAR(36) NOT NULL DEFAULT '',
    model_id                VARCHAR(36) NOT NULL DEFAULT '',
    model_name              VARCHAR(150) NOT NULL DEFAULT '',
    provider                VARCHAR(40) NOT NULL DEFAULT '',
    endpoint_url            VARCHAR(500) NOT NULL DEFAULT '',
    input_tokens            BIGINT NOT NULL DEFAULT 0,
    output_tokens           BIGINT NOT NULL DEFAULT 0,
    cached_tokens           BIGINT NOT NULL DEFAULT 0,
    estimated_cost_usd      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms              BIGINT NOT NULL DEFAULT 0,
    status                  VARCHAR(24) NOT NULL DEFAULT 'ok', -- ok / error
    error_message           TEXT NOT NULL DEFAULT '',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_usage_ledger_created ON ai.usage_ledger (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_usage_ledger_user ON ai.usage_ledger (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_usage_ledger_model ON ai.usage_ledger (model_id, created_at DESC);
