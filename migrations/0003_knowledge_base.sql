-- TestX NG 原生知识库表结构（ai schema + pgvector 向量存储）

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. 平台级知识库默认配置（单例 id = 1）
CREATE TABLE IF NOT EXISTS ai.kb_platform_settings (
    id                          INTEGER PRIMARY KEY CHECK (id = 1),
    embedding_model_id          VARCHAR(36) NOT NULL DEFAULT '',
    rerank_model_id             VARCHAR(36) NOT NULL DEFAULT '',
    vlm_model_id                VARCHAR(36) NOT NULL DEFAULT '',
    summary_model_id            VARCHAR(36) NOT NULL DEFAULT '',
    chat_model_id               VARCHAR(36) NOT NULL DEFAULT '',
    default_config              JSONB NOT NULL DEFAULT '{}'::jsonb,
    ocr_parser_url              VARCHAR(500) NOT NULL DEFAULT '',
    ocr_parser_token_ciphertext TEXT NOT NULL DEFAULT '',
    ocr_parser_token_nonce      VARCHAR(64) NOT NULL DEFAULT '',
    vlm_pdf_fallback_enabled    BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. 知识空间（一级组织容器）
CREATE TABLE IF NOT EXISTS ai.kb_spaces (
    id                          VARCHAR(36) PRIMARY KEY,
    name                        VARCHAR(150) NOT NULL UNIQUE,
    description                 TEXT NOT NULL DEFAULT '',
    created_by                  VARCHAR(64) NOT NULL DEFAULT '',
    created_by_name             VARCHAR(120) NOT NULL DEFAULT '',
    retrieval_config            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. 知识空间成员（admin / viewer；空间角色自动向下继承至空间内所有知识库）
CREATE TABLE IF NOT EXISTS ai.kb_space_members (
    space_id                    VARCHAR(36) NOT NULL REFERENCES ai.kb_spaces(id) ON DELETE CASCADE,
    user_id                     VARCHAR(64) NOT NULL,
    username                    VARCHAR(120) NOT NULL DEFAULT '',
    display_name                VARCHAR(120) NOT NULL DEFAULT '',
    role                        VARCHAR(20) NOT NULL DEFAULT 'viewer',
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (space_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_ai_kb_space_members_user ON ai.kb_space_members (user_id);

-- 4. 知识库（二级容器，隶属于某个知识空间）
CREATE TABLE IF NOT EXISTS ai.kb_bases (
    id                          VARCHAR(36) PRIMARY KEY,
    space_id                    VARCHAR(36) NOT NULL REFERENCES ai.kb_spaces(id) ON DELETE CASCADE,
    name                        VARCHAR(150) NOT NULL,
    description                 TEXT NOT NULL DEFAULT '',
    embedding_model_id          VARCHAR(36) NOT NULL DEFAULT '',
    embedding_dim               INTEGER NOT NULL DEFAULT 0,
    vlm_model_id                VARCHAR(36) NOT NULL DEFAULT '',
    summary_model_id            VARCHAR(36) NOT NULL DEFAULT '',
    config                      JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_by                  VARCHAR(64) NOT NULL DEFAULT '',
    created_by_name             VARCHAR(120) NOT NULL DEFAULT '',
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ai_kb_bases_space_name UNIQUE (space_id, name)
);

CREATE INDEX IF NOT EXISTS idx_ai_kb_bases_space ON ai.kb_bases (space_id, updated_at DESC);

-- 5. 知识库级成员（可额外授予 viewer 或提升为 admin）
CREATE TABLE IF NOT EXISTS ai.kb_base_members (
    kb_id                       VARCHAR(36) NOT NULL REFERENCES ai.kb_bases(id) ON DELETE CASCADE,
    user_id                     VARCHAR(64) NOT NULL,
    username                    VARCHAR(120) NOT NULL DEFAULT '',
    display_name                VARCHAR(120) NOT NULL DEFAULT '',
    role                        VARCHAR(20) NOT NULL DEFAULT 'viewer',
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (kb_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_ai_kb_base_members_user ON ai.kb_base_members (user_id);

-- 6. 知识库文档（支持目录树 relative_path 与解析状态机）
CREATE TABLE IF NOT EXISTS ai.kb_documents (
    id                          VARCHAR(36) PRIMARY KEY,
    kb_id                       VARCHAR(36) NOT NULL REFERENCES ai.kb_bases(id) ON DELETE CASCADE,
    file_name                   VARCHAR(255) NOT NULL,
    relative_path               TEXT NOT NULL DEFAULT '',
    file_ext                    VARCHAR(32) NOT NULL DEFAULT '',
    mime_type                   VARCHAR(150) NOT NULL DEFAULT 'application/octet-stream',
    file_size                   BIGINT NOT NULL DEFAULT 0,
    file_hash                   VARCHAR(64) NOT NULL DEFAULT '',
    storage_path                TEXT NOT NULL DEFAULT '',
    parsed_markdown             TEXT NOT NULL DEFAULT '',
    parse_status                VARCHAR(24) NOT NULL DEFAULT 'pending',
    parse_stage                 VARCHAR(120) NOT NULL DEFAULT '',
    error_message               TEXT NOT NULL DEFAULT '',
    summary                     TEXT NOT NULL DEFAULT '',
    chunk_count                 INTEGER NOT NULL DEFAULT 0,
    image_count                 INTEGER NOT NULL DEFAULT 0,
    uploaded_by                 VARCHAR(64) NOT NULL DEFAULT '',
    uploaded_by_name            VARCHAR(120) NOT NULL DEFAULT '',
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_kb_documents_kb ON ai.kb_documents (kb_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_kb_documents_hash ON ai.kb_documents (kb_id, file_hash);
CREATE INDEX IF NOT EXISTS idx_ai_kb_documents_status ON ai.kb_documents (parse_status);

-- 7. 文档内嵌/独立图片资产
CREATE TABLE IF NOT EXISTS ai.kb_document_assets (
    id                          VARCHAR(36) PRIMARY KEY,
    doc_id                      VARCHAR(36) NOT NULL REFERENCES ai.kb_documents(id) ON DELETE CASCADE,
    kb_id                       VARCHAR(36) NOT NULL REFERENCES ai.kb_bases(id) ON DELETE CASCADE,
    asset_index                 INTEGER NOT NULL,
    origin_part                 TEXT NOT NULL DEFAULT '',
    mime_type                   VARCHAR(120) NOT NULL DEFAULT 'image/png',
    storage_path                TEXT NOT NULL DEFAULT '',
    width                       INTEGER NOT NULL DEFAULT 0,
    height                      INTEGER NOT NULL DEFAULT 0,
    vlm_caption                 TEXT NOT NULL DEFAULT '',
    page_no                     INTEGER,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ai_kb_doc_assets_idx UNIQUE (doc_id, asset_index)
);

CREATE INDEX IF NOT EXISTS idx_ai_kb_doc_assets_doc ON ai.kb_document_assets (doc_id, asset_index ASC);

-- 8. 父子分块与 pgvector 变长向量表（动态按 (kb_id, embedding_dim) 创建部分 HNSW 索引）
CREATE TABLE IF NOT EXISTS ai.kb_chunks (
    id                          VARCHAR(36) PRIMARY KEY,
    doc_id                      VARCHAR(36) NOT NULL REFERENCES ai.kb_documents(id) ON DELETE CASCADE,
    kb_id                       VARCHAR(36) NOT NULL REFERENCES ai.kb_bases(id) ON DELETE CASCADE,
    space_id                    VARCHAR(36) NOT NULL REFERENCES ai.kb_spaces(id) ON DELETE CASCADE,
    parent_id                   VARCHAR(36) REFERENCES ai.kb_chunks(id) ON DELETE CASCADE,
    chunk_kind                  VARCHAR(16) NOT NULL DEFAULT 'flat',
    chunk_index                 INTEGER NOT NULL,
    heading_path                TEXT NOT NULL DEFAULT '',
    page_no                     INTEGER,
    char_start                  INTEGER NOT NULL DEFAULT 0,
    char_end                    INTEGER NOT NULL DEFAULT 0,
    content                     TEXT NOT NULL DEFAULT '',
    search_text                 TEXT NOT NULL DEFAULT '',
    asset_ids                   JSONB NOT NULL DEFAULT '[]'::jsonb,
    token_count                 INTEGER NOT NULL DEFAULT 0,
    is_enabled                  BOOLEAN NOT NULL DEFAULT TRUE,
    embedding                   vector,
    embedding_dim               INTEGER NOT NULL DEFAULT 0,
    version                     INTEGER NOT NULL DEFAULT 1,
    updated_by                  VARCHAR(64) NOT NULL DEFAULT '',
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_kb_chunks_doc ON ai.kb_chunks (doc_id, chunk_index ASC);
CREATE INDEX IF NOT EXISTS idx_ai_kb_chunks_kb_enabled ON ai.kb_chunks (kb_id, is_enabled, chunk_kind);
CREATE INDEX IF NOT EXISTS idx_ai_kb_chunks_parent ON ai.kb_chunks (parent_id);

-- 9. 分块在线编辑修订历史（支持一键回滚）
CREATE TABLE IF NOT EXISTS ai.kb_chunk_revisions (
    id                          VARCHAR(36) PRIMARY KEY,
    chunk_id                    VARCHAR(36) NOT NULL REFERENCES ai.kb_chunks(id) ON DELETE CASCADE,
    version                     INTEGER NOT NULL,
    content                     TEXT NOT NULL DEFAULT '',
    edited_by                   VARCHAR(64) NOT NULL DEFAULT '',
    edited_by_name              VARCHAR(120) NOT NULL DEFAULT '',
    change_note                 TEXT NOT NULL DEFAULT '',
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_kb_chunk_revisions_chunk ON ai.kb_chunk_revisions (chunk_id, version DESC);
