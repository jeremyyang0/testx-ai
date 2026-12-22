//! 知识库统一持久化仓储：PostgreSQL (+ pgvector 变长向量与动态部分 HNSW 索引) 与内存双实现。

use async_trait::async_trait;
use chrono::Utc;
use pgvector::Vector;
use sqlx::postgres::PgRow;
use sqlx::types::Json;
use sqlx::{Executor, PgPool, Postgres, QueryBuilder, Row};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::RwLock;

use crate::knowledge::domain::*;
use crate::store::{StoreError, StoreResult};

#[derive(Debug, Clone)]
pub struct VectorSearchHit {
    pub chunk: KbChunkRecord,
    pub score: f64, // 余弦相似度 [0, 1]
}

#[async_trait]
pub trait KbStore: Send + Sync {
    // --- Platform Settings ---
    async fn get_settings(&self) -> StoreResult<KbPlatformSettings>;
    async fn save_settings(&self, s: KbPlatformSettings) -> StoreResult<KbPlatformSettings>;

    // --- Spaces & Members ---
    async fn list_spaces(&self) -> StoreResult<Vec<KbSpaceRecord>>;
    async fn get_space(&self, id: &str) -> StoreResult<KbSpaceRecord>;
    async fn create_space(&self, space: KbSpaceRecord) -> StoreResult<KbSpaceRecord>;
    async fn update_space(&self, space: KbSpaceRecord) -> StoreResult<KbSpaceRecord>;
    async fn delete_space(&self, id: &str) -> StoreResult<()>;
    async fn list_space_members(&self, space_id: &str) -> StoreResult<Vec<KbMemberRecord>>;
    async fn replace_space_members(
        &self,
        space_id: &str,
        members: &[KbMemberRecord],
    ) -> StoreResult<Vec<KbMemberRecord>>;
    async fn list_user_space_roles(&self, user_id: &str) -> StoreResult<HashMap<String, KbRole>>;

    // --- Bases & Members ---
    async fn list_bases(&self) -> StoreResult<Vec<KbBaseRecord>>;
    async fn list_bases_by_space(&self, space_id: &str) -> StoreResult<Vec<KbBaseRecord>>;
    async fn get_base(&self, id: &str) -> StoreResult<KbBaseRecord>;
    async fn create_base(&self, base: KbBaseRecord) -> StoreResult<KbBaseRecord>;
    async fn update_base(&self, base: KbBaseRecord) -> StoreResult<KbBaseRecord>;
    async fn move_base(&self, kb_id: &str, target_space_id: &str) -> StoreResult<KbBaseRecord>;
    async fn delete_base(&self, id: &str) -> StoreResult<()>;
    async fn list_base_members(&self, kb_id: &str) -> StoreResult<Vec<KbMemberRecord>>;
    async fn replace_base_members(
        &self,
        kb_id: &str,
        members: &[KbMemberRecord],
    ) -> StoreResult<Vec<KbMemberRecord>>;
    async fn list_user_base_roles(&self, user_id: &str) -> StoreResult<HashMap<String, KbRole>>;
    async fn update_base_embedding_dim(&self, kb_id: &str, dim: i32) -> StoreResult<()>;

    // --- Documents ---
    async fn list_documents(&self, kb_id: &str) -> StoreResult<Vec<KbDocumentRecord>>;
    async fn list_documents_page(
        &self,
        kb_id: &str,
        query: &KbDocumentQuery,
    ) -> StoreResult<KbDocumentPage>;
    async fn summarize_document_folders(&self, kb_id: &str) -> StoreResult<KbFolderSummary>;
    async fn list_document_ids(
        &self,
        kb_id: &str,
        query: &KbDocumentQuery,
    ) -> StoreResult<Vec<String>>;
    async fn get_document(&self, id: &str) -> StoreResult<KbDocumentRecord>;
    /// 读取文档元数据与 `parsed_markdown` 字符数（跳过 TOAST 大正文解压，秒开大文件预览）。
    async fn get_document_meta(&self, id: &str) -> StoreResult<(KbDocumentRecord, i64)>;
    /// 按字符偏移分段读取 `parsed_markdown`，返回 `(片段文本, 总字符数)`。
    async fn get_document_markdown_slice(
        &self,
        id: &str,
        offset_chars: i64,
        limit_chars: i64,
    ) -> StoreResult<(String, i64)>;
    /// 追加文档的路径别名（相同内容以新相对路径上传时复用已有文档并保留跨文件链接目标）。
    async fn add_document_path_alias(&self, doc_id: &str, alias: &str) -> StoreResult<KbDocumentRecord>;
    async fn find_document_by_hash(
        &self,
        kb_id: &str,
        file_hash: &str,
    ) -> StoreResult<Option<KbDocumentRecord>>;
    async fn create_document(&self, doc: KbDocumentRecord) -> StoreResult<KbDocumentRecord>;
    async fn update_document_status(
        &self,
        doc_id: &str,
        parse_status: &str,
        parse_stage: &str,
        error_message: &str,
    ) -> StoreResult<()>;
    async fn update_document_completed(
        &self,
        doc_id: &str,
        parsed_markdown: &str,
        summary: &str,
        chunk_count: i32,
        image_count: i32,
    ) -> StoreResult<()>;
    async fn move_documents(
        &self,
        doc_ids: &[String],
        target_kb_id: &str,
        target_space_id: &str,
    ) -> StoreResult<usize>;
    async fn delete_document(&self, id: &str) -> StoreResult<()>;

    // --- Document Assets ---
    async fn replace_document_assets(
        &self,
        doc_id: &str,
        assets: &[KbDocumentAsset],
    ) -> StoreResult<()>;
    async fn list_document_assets(&self, doc_id: &str) -> StoreResult<Vec<KbDocumentAsset>>;
    async fn get_document_asset_by_index(
        &self,
        doc_id: &str,
        asset_index: i32,
    ) -> StoreResult<KbDocumentAsset>;

    // --- Chunks & Vectors ---
    async fn replace_document_chunks(
        &self,
        doc_id: &str,
        chunks: &[KbChunkRecord],
    ) -> StoreResult<()>;
    async fn delete_document_chunks(&self, doc_id: &str) -> StoreResult<()>;
    async fn list_document_chunks(&self, doc_id: &str) -> StoreResult<Vec<KbChunkRecord>>;
    /// 分页查询文档分块（支持关键字筛选），返回 `(当前页分块, 总数)`。
    async fn list_document_chunks_page(
        &self,
        doc_id: &str,
        keyword: &str,
        offset: i64,
        limit: i64,
    ) -> StoreResult<(Vec<KbChunkRecord>, i64)>;
    /// 查找目标 `chunk_index` 在按 `chunk_index ASC` 排序中的 0-based 位置，用于证据跳转精准翻页。
    async fn find_chunk_position(&self, doc_id: &str, chunk_index: i32) -> StoreResult<Option<i64>>;
    async fn get_chunk(&self, chunk_id: &str) -> StoreResult<KbChunkRecord>;
    async fn get_chunks_by_ids(&self, chunk_ids: &[String]) -> StoreResult<Vec<KbChunkRecord>>;
    async fn update_chunk_content(
        &self,
        chunk_id: &str,
        content: &str,
        search_text: &str,
        token_count: i32,
        embedding: Option<Vec<f32>>,
        updated_by: &str,
    ) -> StoreResult<KbChunkRecord>;
    async fn set_chunk_enabled(&self, chunk_id: &str, is_enabled: bool) -> StoreResult<KbChunkRecord>;
    async fn list_all_searchable_chunks(&self) -> StoreResult<Vec<KbChunkRecord>>;
    async fn ensure_kb_vector_index(&self, kb_id: &str, dim: i32) -> StoreResult<()>;
    async fn vector_search_chunks(
        &self,
        kb_ids: &[String],
        doc_ids: &[String],
        query_vec: &[f32],
        top_k: usize,
    ) -> StoreResult<Vec<VectorSearchHit>>;

    // --- Chunk Revisions ---
    async fn add_chunk_revision(&self, rev: KbChunkRevision) -> StoreResult<()>;
    async fn list_chunk_revisions(&self, chunk_id: &str) -> StoreResult<Vec<KbChunkRevision>>;
    async fn get_chunk_revision(&self, revision_id: &str) -> StoreResult<KbChunkRevision>;

    // --- Aggregate Counts ---
    async fn count_docs_and_chunks_by_kb(&self) -> StoreResult<HashMap<String, (i64, i64)>>;
    async fn count_members_by_space(&self) -> StoreResult<HashMap<String, i64>>;
    async fn count_members_by_kb(&self) -> StoreResult<HashMap<String, i64>>;
}

// ============================================================================
// PostgreSQL + pgvector Implementation
// ============================================================================

pub struct PostgresKbStore {
    pool: PgPool,
}

impl PostgresKbStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

fn map_pg(err: sqlx::Error) -> StoreError {
    match err {
        sqlx::Error::RowNotFound => StoreError::NotFound,
        sqlx::Error::Database(db) if db.code().as_deref() == Some("23505") => {
            StoreError::Conflict(db.message().to_string())
        }
        other => StoreError::Other(other.to_string()),
    }
}

fn scan_space(row: &PgRow) -> StoreResult<KbSpaceRecord> {
    let rc: Json<KbSpaceRetrievalConfig> = row
        .try_get("retrieval_config")
        .unwrap_or_else(|_| Json(KbSpaceRetrievalConfig::default()));
    Ok(KbSpaceRecord {
        id: row.try_get("id").map_err(map_pg)?,
        name: row.try_get("name").map_err(map_pg)?,
        description: row.try_get("description").map_err(map_pg)?,
        created_by: row.try_get("created_by").map_err(map_pg)?,
        created_by_name: row.try_get("created_by_name").map_err(map_pg)?,
        retrieval_config: rc.0,
        created_at: row.try_get("created_at").map_err(map_pg)?,
        updated_at: row.try_get("updated_at").map_err(map_pg)?,
    })
}

fn scan_member(row: &PgRow) -> StoreResult<KbMemberRecord> {
    let role_str: String = row.try_get("role").map_err(map_pg)?;
    Ok(KbMemberRecord {
        user_id: row.try_get("user_id").map_err(map_pg)?,
        username: row.try_get("username").map_err(map_pg)?,
        display_name: row.try_get("display_name").map_err(map_pg)?,
        role: KbRole::parse(&role_str),
        created_at: row.try_get("created_at").map_err(map_pg)?,
        updated_at: row.try_get("updated_at").map_err(map_pg)?,
    })
}

fn scan_base(row: &PgRow) -> StoreResult<KbBaseRecord> {
    let cfg: Json<KbBaseConfig> = row
        .try_get("config")
        .unwrap_or_else(|_| Json(KbBaseConfig::default()));
    Ok(KbBaseRecord {
        id: row.try_get("id").map_err(map_pg)?,
        space_id: row.try_get("space_id").map_err(map_pg)?,
        name: row.try_get("name").map_err(map_pg)?,
        description: row.try_get("description").map_err(map_pg)?,
        embedding_model_id: row.try_get("embedding_model_id").map_err(map_pg)?,
        embedding_dim: row.try_get("embedding_dim").map_err(map_pg)?,
        vlm_model_id: row.try_get("vlm_model_id").map_err(map_pg)?,
        summary_model_id: row.try_get("summary_model_id").map_err(map_pg)?,
        config: cfg.0,
        created_by: row.try_get("created_by").map_err(map_pg)?,
        created_by_name: row.try_get("created_by_name").map_err(map_pg)?,
        created_at: row.try_get("created_at").map_err(map_pg)?,
        updated_at: row.try_get("updated_at").map_err(map_pg)?,
    })
}

fn scan_doc(row: &PgRow) -> StoreResult<KbDocumentRecord> {
    let aliases: Json<Vec<String>> = row
        .try_get("path_aliases")
        .unwrap_or_else(|_| Json(Vec::new()));
    Ok(KbDocumentRecord {
        id: row.try_get("id").map_err(map_pg)?,
        kb_id: row.try_get("kb_id").map_err(map_pg)?,
        file_name: row.try_get("file_name").map_err(map_pg)?,
        relative_path: row.try_get("relative_path").map_err(map_pg)?,
        path_aliases: aliases.0,
        file_ext: row.try_get("file_ext").map_err(map_pg)?,
        mime_type: row.try_get("mime_type").map_err(map_pg)?,
        file_size: row.try_get("file_size").map_err(map_pg)?,
        file_hash: row.try_get("file_hash").map_err(map_pg)?,
        storage_path: row.try_get("storage_path").map_err(map_pg)?,
        parsed_markdown: row.try_get("parsed_markdown").map_err(map_pg)?,
        parse_status: row.try_get("parse_status").map_err(map_pg)?,
        parse_stage: row.try_get("parse_stage").map_err(map_pg)?,
        error_message: row.try_get("error_message").map_err(map_pg)?,
        summary: row.try_get("summary").map_err(map_pg)?,
        chunk_count: row.try_get("chunk_count").map_err(map_pg)?,
        image_count: row.try_get("image_count").map_err(map_pg)?,
        uploaded_by: row.try_get("uploaded_by").map_err(map_pg)?,
        uploaded_by_name: row.try_get("uploaded_by_name").map_err(map_pg)?,
        created_at: row.try_get("created_at").map_err(map_pg)?,
        updated_at: row.try_get("updated_at").map_err(map_pg)?,
    })
}

fn scan_asset(row: &PgRow) -> StoreResult<KbDocumentAsset> {
    Ok(KbDocumentAsset {
        id: row.try_get("id").map_err(map_pg)?,
        doc_id: row.try_get("doc_id").map_err(map_pg)?,
        kb_id: row.try_get("kb_id").map_err(map_pg)?,
        asset_index: row.try_get("asset_index").map_err(map_pg)?,
        origin_part: row.try_get("origin_part").map_err(map_pg)?,
        mime_type: row.try_get("mime_type").map_err(map_pg)?,
        storage_path: row.try_get("storage_path").map_err(map_pg)?,
        width: row.try_get("width").map_err(map_pg)?,
        height: row.try_get("height").map_err(map_pg)?,
        vlm_caption: row.try_get("vlm_caption").map_err(map_pg)?,
        page_no: row.try_get("page_no").map_err(map_pg)?,
        created_at: row.try_get("created_at").map_err(map_pg)?,
    })
}

fn scan_chunk(row: &PgRow) -> StoreResult<KbChunkRecord> {
    let assets: Json<Vec<i32>> = row
        .try_get("asset_ids")
        .unwrap_or_else(|_| Json(Vec::new()));
    Ok(KbChunkRecord {
        id: row.try_get("id").map_err(map_pg)?,
        doc_id: row.try_get("doc_id").map_err(map_pg)?,
        kb_id: row.try_get("kb_id").map_err(map_pg)?,
        space_id: row.try_get("space_id").map_err(map_pg)?,
        parent_id: row.try_get("parent_id").map_err(map_pg)?,
        chunk_kind: row.try_get("chunk_kind").map_err(map_pg)?,
        chunk_index: row.try_get("chunk_index").map_err(map_pg)?,
        heading_path: row.try_get("heading_path").map_err(map_pg)?,
        page_no: row.try_get("page_no").map_err(map_pg)?,
        char_start: row.try_get("char_start").map_err(map_pg)?,
        char_end: row.try_get("char_end").map_err(map_pg)?,
        content: row.try_get("content").map_err(map_pg)?,
        search_text: row.try_get("search_text").map_err(map_pg)?,
        asset_ids: assets.0,
        token_count: row.try_get("token_count").map_err(map_pg)?,
        is_enabled: row.try_get("is_enabled").map_err(map_pg)?,
        embedding: None,
        embedding_dim: row.try_get("embedding_dim").map_err(map_pg)?,
        version: row.try_get("version").map_err(map_pg)?,
        updated_by: row.try_get("updated_by").map_err(map_pg)?,
        created_at: row.try_get("created_at").map_err(map_pg)?,
        updated_at: row.try_get("updated_at").map_err(map_pg)?,
    })
}

fn scan_revision(row: &PgRow) -> StoreResult<KbChunkRevision> {
    Ok(KbChunkRevision {
        id: row.try_get("id").map_err(map_pg)?,
        chunk_id: row.try_get("chunk_id").map_err(map_pg)?,
        version: row.try_get("version").map_err(map_pg)?,
        content: row.try_get("content").map_err(map_pg)?,
        edited_by: row.try_get("edited_by").map_err(map_pg)?,
        edited_by_name: row.try_get("edited_by_name").map_err(map_pg)?,
        change_note: row.try_get("change_note").map_err(map_pg)?,
        created_at: row.try_get("created_at").map_err(map_pg)?,
    })
}

const CHUNK_SELECT_COLS: &str = "id, doc_id, kb_id, space_id, parent_id, chunk_kind, chunk_index, heading_path, page_no, char_start, char_end, content, search_text, asset_ids, token_count, is_enabled, embedding_dim, version, updated_by, created_at, updated_at";
const DOC_META_SELECT_COLS: &str = "id, kb_id, file_name, relative_path, path_aliases, file_ext, mime_type, file_size, file_hash, storage_path, ''::text AS parsed_markdown, parse_status, parse_stage, error_message, summary, chunk_count, image_count, uploaded_by, uploaded_by_name, created_at, updated_at";

const DOC_NORM_PATH_SQL: &str = r#"btrim(regexp_replace(replace(COALESCE(NULLIF(relative_path, ''), file_name), '\', '/'), '/+', '/', 'g'), '/')"#;
const DOC_FOLDER_PATH_SQL: &str = r#"CASE WHEN strpos(btrim(regexp_replace(replace(COALESCE(NULLIF(relative_path, ''), file_name), '\', '/'), '/+', '/', 'g'), '/'), '/') > 0 THEN regexp_replace(btrim(regexp_replace(replace(COALESCE(NULLIF(relative_path, ''), file_name), '\', '/'), '/+', '/', 'g'), '/'), '/[^/]+$', '') ELSE '' END"#;

pub fn is_active_parse_status(status: &str) -> bool {
    matches!(status, "pending" | "processing" | "finalizing")
}

pub fn normalize_folder_path(raw: &str) -> String {
    let replaced = raw.replace('\\', "/");
    replaced
        .split('/')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .collect::<Vec<_>>()
        .join("/")
}

pub fn doc_folder_path(relative_path: &str, file_name: &str) -> String {
    let src = if relative_path.trim().is_empty() {
        file_name
    } else {
        relative_path
    };
    let normalized = normalize_folder_path(src);
    match normalized.rfind('/') {
        Some(idx) => normalized[..idx].to_string(),
        None => String::new(),
    }
}

fn escape_like_pattern(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '\\' | '%' | '_') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

pub fn build_folder_summary_from_counts(
    raw_counts: impl IntoIterator<Item = (String, usize, usize)>,
) -> KbFolderSummary {
    let mut root_count = 0usize;
    let mut root_active_count = 0usize;
    let mut kb_total = 0usize;
    let mut active_count = 0usize;
    // path -> (direct_count, file_count, active_count)
    let mut map: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();

    for (raw_path, direct, active) in raw_counts {
        kb_total = kb_total.saturating_add(direct);
        active_count = active_count.saturating_add(active);
        let path = normalize_folder_path(&raw_path);
        if path.is_empty() {
            root_count = root_count.saturating_add(direct);
            root_active_count = root_active_count.saturating_add(active);
            continue;
        }
        let parts: Vec<&str> = path.split('/').collect();
        let mut cur = String::new();
        for (i, seg) in parts.iter().enumerate() {
            if i > 0 {
                cur.push('/');
            }
            cur.push_str(seg);
            let entry = map.entry(cur.clone()).or_insert((0, 0, 0));
            if i + 1 == parts.len() {
                entry.0 = entry.0.saturating_add(direct);
            }
            entry.1 = entry.1.saturating_add(direct);
            entry.2 = entry.2.saturating_add(active);
        }
    }

    let folders = map
        .into_iter()
        .map(|(path, (direct_count, file_count, active_count))| {
            let (parent_path, name) = match path.rfind('/') {
                Some(idx) => (path[..idx].to_string(), path[idx + 1..].to_string()),
                None => (String::new(), path.clone()),
            };
            KbFolderNodeSummary {
                path,
                name,
                parent_path,
                direct_count,
                file_count,
                active_count,
            }
        })
        .collect();

    KbFolderSummary {
        kb_total,
        root_count,
        root_active_count,
        active_count,
        folders,
    }
}

fn push_doc_filter_clauses<'a>(
    qb: &mut QueryBuilder<'a, Postgres>,
    kb_id: &'a str,
    query: &'a KbDocumentQuery,
    normalized_folder: &'a Option<String>,
    q_like: &'a Option<String>,
    folder_prefix_like: &'a Option<String>,
) {
    qb.push(" WHERE kb_id = ").push_bind(kb_id);
    if !query.status.trim().is_empty() {
        qb.push(" AND parse_status = ")
            .push_bind(query.status.trim());
    }
    if let Some(ref like) = q_like {
        qb.push(" AND (file_name ILIKE ")
            .push_bind(like.as_str())
            .push(r#" ESCAPE '\' OR relative_path ILIKE "#)
            .push_bind(like.as_str())
            .push(r#" ESCAPE '\' OR parse_status ILIKE "#)
            .push_bind(like.as_str())
            .push(r#" ESCAPE '\')"#);
    }
    if let Some(ref folder) = normalized_folder {
        if folder.is_empty() {
            if !query.recursive {
                qb.push(" AND ")
                    .push(DOC_FOLDER_PATH_SQL)
                    .push(" = ''");
            }
        } else if query.recursive {
            let prefix = folder_prefix_like.as_deref().unwrap_or("");
            qb.push(" AND (")
                .push(DOC_FOLDER_PATH_SQL)
                .push(" = ")
                .push_bind(folder.as_str())
                .push(" OR ")
                .push(DOC_FOLDER_PATH_SQL)
                .push(" LIKE ")
                .push_bind(prefix)
                .push(r#" ESCAPE '\')"#);
        } else {
            qb.push(" AND ")
                .push(DOC_FOLDER_PATH_SQL)
                .push(" = ")
                .push_bind(folder.as_str());
        }
    }
}

fn doc_matches_query(doc: &KbDocumentRecord, query: &KbDocumentQuery, normalized_folder: &Option<String>, q_lower: &str) -> bool {
    let status = query.status.trim();
    if !status.is_empty() && doc.parse_status != status {
        return false;
    }
    if !q_lower.is_empty() {
        let hit = doc.file_name.to_lowercase().contains(q_lower)
            || doc.relative_path.to_lowercase().contains(q_lower)
            || doc.parse_status.to_lowercase().contains(q_lower);
        if !hit {
            return false;
        }
    }
    if let Some(ref folder) = normalized_folder {
        let df = doc_folder_path(&doc.relative_path, &doc.file_name);
        if folder.is_empty() {
            if !query.recursive && !df.is_empty() {
                return false;
            }
        } else if query.recursive {
            if df != *folder && !df.starts_with(&format!("{folder}/")) {
                return false;
            }
        } else if df != *folder {
            return false;
        }
    }
    true
}

#[async_trait]
impl KbStore for PostgresKbStore {
    async fn get_settings(&self) -> StoreResult<KbPlatformSettings> {
        let row = sqlx::query("SELECT * FROM ai.kb_platform_settings WHERE id = 1")
            .fetch_optional(&self.pool)
            .await
            .map_err(map_pg)?;
        let Some(r) = row else {
            return Ok(KbPlatformSettings::default());
        };
        let def_cfg: Json<KbDefaultConfig> = r
            .try_get("default_config")
            .unwrap_or_else(|_| Json(KbDefaultConfig::default()));
        let ct: String = r.try_get("ocr_parser_token_ciphertext").map_err(map_pg)?;
        let nonce: String = r.try_get("ocr_parser_token_nonce").map_err(map_pg)?;
        Ok(KbPlatformSettings {
            embedding_model_id: r.try_get("embedding_model_id").map_err(map_pg)?,
            rerank_model_id: r.try_get("rerank_model_id").map_err(map_pg)?,
            vlm_model_id: r.try_get("vlm_model_id").map_err(map_pg)?,
            summary_model_id: r.try_get("summary_model_id").map_err(map_pg)?,
            chat_model_id: r.try_get("chat_model_id").map_err(map_pg)?,
            default_config: def_cfg.0,
            ocr_parser_url: r.try_get("ocr_parser_url").map_err(map_pg)?,
            has_ocr_parser_token: !ct.is_empty(),
            ocr_parser_token_ciphertext: ct,
            ocr_parser_token_nonce: nonce,
            vlm_pdf_fallback_enabled: r.try_get("vlm_pdf_fallback_enabled").map_err(map_pg)?,
            updated_at: r.try_get("updated_at").map_err(map_pg)?,
        })
    }

    async fn save_settings(&self, mut s: KbPlatformSettings) -> StoreResult<KbPlatformSettings> {
        s.default_config.sanitize();
        s.updated_at = Utc::now();
        s.has_ocr_parser_token = !s.ocr_parser_token_ciphertext.is_empty();
        sqlx::query(
            r#"
            INSERT INTO ai.kb_platform_settings (
                id, embedding_model_id, rerank_model_id, vlm_model_id, summary_model_id, chat_model_id,
                default_config, ocr_parser_url, ocr_parser_token_ciphertext, ocr_parser_token_nonce,
                vlm_pdf_fallback_enabled, updated_at
            ) VALUES (1, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            ON CONFLICT (id) DO UPDATE SET
                embedding_model_id = EXCLUDED.embedding_model_id,
                rerank_model_id = EXCLUDED.rerank_model_id,
                vlm_model_id = EXCLUDED.vlm_model_id,
                summary_model_id = EXCLUDED.summary_model_id,
                chat_model_id = EXCLUDED.chat_model_id,
                default_config = EXCLUDED.default_config,
                ocr_parser_url = EXCLUDED.ocr_parser_url,
                ocr_parser_token_ciphertext = EXCLUDED.ocr_parser_token_ciphertext,
                ocr_parser_token_nonce = EXCLUDED.ocr_parser_token_nonce,
                vlm_pdf_fallback_enabled = EXCLUDED.vlm_pdf_fallback_enabled,
                updated_at = EXCLUDED.updated_at
            "#,
        )
        .bind(&s.embedding_model_id)
        .bind(&s.rerank_model_id)
        .bind(&s.vlm_model_id)
        .bind(&s.summary_model_id)
        .bind(&s.chat_model_id)
        .bind(Json(&s.default_config))
        .bind(&s.ocr_parser_url)
        .bind(&s.ocr_parser_token_ciphertext)
        .bind(&s.ocr_parser_token_nonce)
        .bind(s.vlm_pdf_fallback_enabled)
        .bind(s.updated_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(s)
    }

    async fn list_spaces(&self) -> StoreResult<Vec<KbSpaceRecord>> {
        let rows = sqlx::query("SELECT * FROM ai.kb_spaces ORDER BY created_at ASC")
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        rows.iter().map(scan_space).collect()
    }

    async fn get_space(&self, id: &str) -> StoreResult<KbSpaceRecord> {
        let row = sqlx::query("SELECT * FROM ai.kb_spaces WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
        scan_space(&row)
    }

    async fn create_space(&self, space: KbSpaceRecord) -> StoreResult<KbSpaceRecord> {
        sqlx::query(
            r#"
            INSERT INTO ai.kb_spaces (id, name, description, created_by, created_by_name, retrieval_config, created_at, updated_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            "#,
        )
        .bind(&space.id)
        .bind(&space.name)
        .bind(&space.description)
        .bind(&space.created_by)
        .bind(&space.created_by_name)
        .bind(Json(&space.retrieval_config))
        .bind(space.created_at)
        .bind(space.updated_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(space)
    }

    async fn update_space(&self, mut space: KbSpaceRecord) -> StoreResult<KbSpaceRecord> {
        space.updated_at = Utc::now();
        let res = sqlx::query(
            "UPDATE ai.kb_spaces SET name = $2, description = $3, retrieval_config = $4, updated_at = $5 WHERE id = $1",
        )
        .bind(&space.id)
        .bind(&space.name)
        .bind(&space.description)
        .bind(Json(&space.retrieval_config))
        .bind(space.updated_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(space)
    }

    async fn delete_space(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.kb_spaces WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn list_space_members(&self, space_id: &str) -> StoreResult<Vec<KbMemberRecord>> {
        let rows = sqlx::query(
            "SELECT user_id, username, display_name, role, created_at, updated_at FROM ai.kb_space_members WHERE space_id = $1 ORDER BY role ASC, username ASC",
        )
        .bind(space_id)
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg)?;
        rows.iter().map(scan_member).collect()
    }

    async fn replace_space_members(
        &self,
        space_id: &str,
        members: &[KbMemberRecord],
    ) -> StoreResult<Vec<KbMemberRecord>> {
        let mut tx = self.pool.begin().await.map_err(map_pg)?;
        sqlx::query("DELETE FROM ai.kb_space_members WHERE space_id = $1")
            .bind(space_id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        for m in members {
            sqlx::query(
                r#"
                INSERT INTO ai.kb_space_members (space_id, user_id, username, display_name, role, created_at, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (space_id, user_id) DO UPDATE SET
                    username = EXCLUDED.username,
                    display_name = EXCLUDED.display_name,
                    role = EXCLUDED.role,
                    updated_at = EXCLUDED.updated_at
                "#,
            )
            .bind(space_id)
            .bind(&m.user_id)
            .bind(&m.username)
            .bind(&m.display_name)
            .bind(m.role.as_str())
            .bind(m.created_at)
            .bind(m.updated_at)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        }
        tx.commit().await.map_err(map_pg)?;
        self.list_space_members(space_id).await
    }

    async fn list_user_space_roles(&self, user_id: &str) -> StoreResult<HashMap<String, KbRole>> {
        let rows = sqlx::query("SELECT space_id, role FROM ai.kb_space_members WHERE user_id = $1")
            .bind(user_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        let mut out = HashMap::new();
        for r in rows {
            let sid: String = r.try_get("space_id").map_err(map_pg)?;
            let role: String = r.try_get("role").map_err(map_pg)?;
            out.insert(sid, KbRole::parse(&role));
        }
        Ok(out)
    }

    async fn list_bases(&self) -> StoreResult<Vec<KbBaseRecord>> {
        let rows = sqlx::query("SELECT * FROM ai.kb_bases ORDER BY created_at ASC")
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        rows.iter().map(scan_base).collect()
    }

    async fn list_bases_by_space(&self, space_id: &str) -> StoreResult<Vec<KbBaseRecord>> {
        let rows =
            sqlx::query("SELECT * FROM ai.kb_bases WHERE space_id = $1 ORDER BY created_at ASC")
                .bind(space_id)
                .fetch_all(&self.pool)
                .await
                .map_err(map_pg)?;
        rows.iter().map(scan_base).collect()
    }

    async fn get_base(&self, id: &str) -> StoreResult<KbBaseRecord> {
        let row = sqlx::query("SELECT * FROM ai.kb_bases WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
        scan_base(&row)
    }

    async fn create_base(&self, base: KbBaseRecord) -> StoreResult<KbBaseRecord> {
        sqlx::query(
            r#"
            INSERT INTO ai.kb_bases (
                id, space_id, name, description, embedding_model_id, embedding_dim,
                vlm_model_id, summary_model_id, config, created_by, created_by_name, created_at, updated_at
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
            "#,
        )
        .bind(&base.id)
        .bind(&base.space_id)
        .bind(&base.name)
        .bind(&base.description)
        .bind(&base.embedding_model_id)
        .bind(base.embedding_dim)
        .bind(&base.vlm_model_id)
        .bind(&base.summary_model_id)
        .bind(Json(&base.config))
        .bind(&base.created_by)
        .bind(&base.created_by_name)
        .bind(base.created_at)
        .bind(base.updated_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(base)
    }

    async fn update_base(&self, mut base: KbBaseRecord) -> StoreResult<KbBaseRecord> {
        base.updated_at = Utc::now();
        let res = sqlx::query(
            r#"
            UPDATE ai.kb_bases
            SET name = $2, description = $3, embedding_model_id = $4, embedding_dim = $5,
                vlm_model_id = $6, summary_model_id = $7, config = $8, updated_at = $9
            WHERE id = $1
            "#,
        )
        .bind(&base.id)
        .bind(&base.name)
        .bind(&base.description)
        .bind(&base.embedding_model_id)
        .bind(base.embedding_dim)
        .bind(&base.vlm_model_id)
        .bind(&base.summary_model_id)
        .bind(Json(&base.config))
        .bind(base.updated_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(base)
    }

    async fn move_base(&self, kb_id: &str, target_space_id: &str) -> StoreResult<KbBaseRecord> {
        let mut tx = self.pool.begin().await.map_err(map_pg)?;
        let now = Utc::now();
        let res = sqlx::query("UPDATE ai.kb_bases SET space_id = $2, updated_at = $3 WHERE id = $1")
            .bind(kb_id)
            .bind(target_space_id)
            .bind(now)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        sqlx::query("UPDATE ai.kb_chunks SET space_id = $2 WHERE kb_id = $1")
            .bind(kb_id)
            .bind(target_space_id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        tx.commit().await.map_err(map_pg)?;
        self.get_base(kb_id).await
    }

    async fn delete_base(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.kb_bases WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn list_base_members(&self, kb_id: &str) -> StoreResult<Vec<KbMemberRecord>> {
        let rows = sqlx::query(
            "SELECT user_id, username, display_name, role, created_at, updated_at FROM ai.kb_base_members WHERE kb_id = $1 ORDER BY role ASC, username ASC",
        )
        .bind(kb_id)
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg)?;
        rows.iter().map(scan_member).collect()
    }

    async fn replace_base_members(
        &self,
        kb_id: &str,
        members: &[KbMemberRecord],
    ) -> StoreResult<Vec<KbMemberRecord>> {
        let mut tx = self.pool.begin().await.map_err(map_pg)?;
        sqlx::query("DELETE FROM ai.kb_base_members WHERE kb_id = $1")
            .bind(kb_id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        for m in members {
            sqlx::query(
                r#"
                INSERT INTO ai.kb_base_members (kb_id, user_id, username, display_name, role, created_at, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (kb_id, user_id) DO UPDATE SET
                    username = EXCLUDED.username,
                    display_name = EXCLUDED.display_name,
                    role = EXCLUDED.role,
                    updated_at = EXCLUDED.updated_at
                "#,
            )
            .bind(kb_id)
            .bind(&m.user_id)
            .bind(&m.username)
            .bind(&m.display_name)
            .bind(m.role.as_str())
            .bind(m.created_at)
            .bind(m.updated_at)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        }
        tx.commit().await.map_err(map_pg)?;
        self.list_base_members(kb_id).await
    }

    async fn list_user_base_roles(&self, user_id: &str) -> StoreResult<HashMap<String, KbRole>> {
        let rows = sqlx::query("SELECT kb_id, role FROM ai.kb_base_members WHERE user_id = $1")
            .bind(user_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        let mut out = HashMap::new();
        for r in rows {
            let kid: String = r.try_get("kb_id").map_err(map_pg)?;
            let role: String = r.try_get("role").map_err(map_pg)?;
            out.insert(kid, KbRole::parse(&role));
        }
        Ok(out)
    }

    async fn update_base_embedding_dim(&self, kb_id: &str, dim: i32) -> StoreResult<()> {
        sqlx::query("UPDATE ai.kb_bases SET embedding_dim = $2, updated_at = NOW() WHERE id = $1")
            .bind(kb_id)
            .bind(dim)
            .execute(&self.pool)
            .await
            .map_err(map_pg)?;
        Ok(())
    }

    async fn list_documents(&self, kb_id: &str) -> StoreResult<Vec<KbDocumentRecord>> {
        let sql = format!(
            "SELECT {DOC_META_SELECT_COLS} FROM ai.kb_documents WHERE kb_id = $1 ORDER BY relative_path ASC, created_at DESC, id ASC"
        );
        let rows = sqlx::query(&sql)
            .bind(kb_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        rows.iter().map(scan_doc).collect()
    }

    async fn list_documents_page(
        &self,
        kb_id: &str,
        query: &KbDocumentQuery,
    ) -> StoreResult<KbDocumentPage> {
        let meta_sql = format!(
            r#"
            SELECT
                COUNT(*)::bigint AS kb_total,
                COUNT(*) FILTER (WHERE parse_status IN ('pending', 'processing', 'finalizing'))::bigint AS active_count,
                COALESCE(BOOL_OR(strpos({DOC_NORM_PATH_SQL}, '/') > 0), FALSE) AS has_folders
            FROM ai.kb_documents
            WHERE kb_id = $1
            "#
        );
        let meta_row = sqlx::query(&meta_sql)
            .bind(kb_id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
        let kb_total: i64 = meta_row.try_get("kb_total").unwrap_or(0);
        let active_count: i64 = meta_row.try_get("active_count").unwrap_or(0);
        let has_folders: bool = meta_row.try_get("has_folders").unwrap_or(false);

        let normalized_folder = query.folder.as_deref().map(normalize_folder_path);
        let q_trim = query.q.trim();
        let q_like = if q_trim.is_empty() {
            None
        } else {
            Some(format!("%{}%", escape_like_pattern(q_trim)))
        };
        let folder_prefix_like = normalized_folder
            .as_deref()
            .filter(|f| !f.is_empty() && query.recursive)
            .map(|f| format!("{}/%", escape_like_pattern(f)));
        let has_filter = !query.status.trim().is_empty()
            || q_like.is_some()
            || normalized_folder
                .as_deref()
                .is_some_and(|f| !f.is_empty() || !query.recursive);

        let total: usize = if has_filter {
            let mut count_qb: QueryBuilder<'_, Postgres> =
                QueryBuilder::new("SELECT COUNT(*)::bigint AS cnt FROM ai.kb_documents");
            push_doc_filter_clauses(
                &mut count_qb,
                kb_id,
                query,
                &normalized_folder,
                &q_like,
                &folder_prefix_like,
            );
            let row = count_qb
                .build()
                .fetch_one(&self.pool)
                .await
                .map_err(map_pg)?;
            row.try_get::<i64, _>("cnt").unwrap_or(0).max(0) as usize
        } else {
            kb_total.max(0) as usize
        };

        let page = query.page.unwrap_or(1).max(1);
        let page_size = query.page_size.unwrap_or(100).clamp(1, 200);
        let offset = page.saturating_sub(1).saturating_mul(page_size);

        let mut list_qb: QueryBuilder<'_, Postgres> =
            QueryBuilder::new(format!("SELECT {DOC_META_SELECT_COLS} FROM ai.kb_documents"));
        push_doc_filter_clauses(
            &mut list_qb,
            kb_id,
            query,
            &normalized_folder,
            &q_like,
            &folder_prefix_like,
        );
        list_qb
            .push(" ORDER BY relative_path ASC, created_at DESC, id ASC LIMIT ")
            .push_bind(page_size as i64)
            .push(" OFFSET ")
            .push_bind(offset as i64);
        let rows = list_qb
            .build()
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        let items: Vec<KbDocumentRecord> = rows.iter().map(scan_doc).collect::<StoreResult<_>>()?;
        let has_more = offset.saturating_add(items.len()) < total;

        Ok(KbDocumentPage {
            items,
            total,
            kb_total: kb_total.max(0) as usize,
            active_count: active_count.max(0) as usize,
            has_folders,
            page,
            page_size,
            has_more,
        })
    }

    async fn summarize_document_folders(&self, kb_id: &str) -> StoreResult<KbFolderSummary> {
        let sql = format!(
            r#"
            SELECT
                CASE WHEN strpos(norm, '/') > 0 THEN regexp_replace(norm, '/[^/]+$', '') ELSE '' END AS folder_path,
                COUNT(*)::bigint AS direct_count,
                COUNT(*) FILTER (WHERE parse_status IN ('pending', 'processing', 'finalizing'))::bigint AS active_count
            FROM (
                SELECT {DOC_NORM_PATH_SQL} AS norm, parse_status
                FROM ai.kb_documents
                WHERE kb_id = $1
            ) t
            GROUP BY folder_path
            ORDER BY folder_path ASC
            "#
        );
        let rows = sqlx::query(&sql)
            .bind(kb_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        let counts = rows.into_iter().map(|r| {
            let path: String = r.try_get("folder_path").unwrap_or_default();
            let direct: i64 = r.try_get("direct_count").unwrap_or(0);
            let active: i64 = r.try_get("active_count").unwrap_or(0);
            (path, direct.max(0) as usize, active.max(0) as usize)
        });
        Ok(build_folder_summary_from_counts(counts))
    }

    async fn list_document_ids(
        &self,
        kb_id: &str,
        query: &KbDocumentQuery,
    ) -> StoreResult<Vec<String>> {
        let normalized_folder = query.folder.as_deref().map(normalize_folder_path);
        let q_trim = query.q.trim();
        let q_like = if q_trim.is_empty() {
            None
        } else {
            Some(format!("%{}%", escape_like_pattern(q_trim)))
        };
        let folder_prefix_like = normalized_folder
            .as_deref()
            .filter(|f| !f.is_empty() && query.recursive)
            .map(|f| format!("{}/%", escape_like_pattern(f)));
        let mut qb: QueryBuilder<'_, Postgres> =
            QueryBuilder::new("SELECT id FROM ai.kb_documents");
        push_doc_filter_clauses(
            &mut qb,
            kb_id,
            query,
            &normalized_folder,
            &q_like,
            &folder_prefix_like,
        );
        qb.push(" ORDER BY relative_path ASC, created_at DESC, id ASC LIMIT 20001");
        let rows = qb.build().fetch_all(&self.pool).await.map_err(map_pg)?;
        Ok(rows
            .into_iter()
            .filter_map(|r| r.try_get::<String, _>("id").ok())
            .collect())
    }

    async fn get_document(&self, id: &str) -> StoreResult<KbDocumentRecord> {
        let row = sqlx::query("SELECT * FROM ai.kb_documents WHERE id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
        scan_doc(&row)
    }

    async fn get_document_meta(&self, id: &str) -> StoreResult<(KbDocumentRecord, i64)> {
        let sql = format!(
            "SELECT {DOC_META_SELECT_COLS}, COALESCE(char_length(parsed_markdown), 0)::bigint AS parsed_markdown_len FROM ai.kb_documents WHERE id = $1"
        );
        let row = sqlx::query(&sql)
            .bind(id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
        let doc = scan_doc(&row)?;
        let md_len: i64 = row.try_get("parsed_markdown_len").unwrap_or(0);
        Ok((doc, md_len))
    }

    async fn get_document_markdown_slice(
        &self,
        id: &str,
        offset_chars: i64,
        limit_chars: i64,
    ) -> StoreResult<(String, i64)> {
        // PostgreSQL substring() 位置参数是 1-based 字符偏移（天然 UTF-8 安全）
        let pg_start = offset_chars.max(0) + 1;
        let pg_len = limit_chars.clamp(1, 1_000_000);
        let row = sqlx::query(
            r#"
            SELECT
                COALESCE(substring(parsed_markdown FROM $2::integer FOR $3::integer), '') AS slice,
                COALESCE(char_length(parsed_markdown), 0)::bigint AS total_len
            FROM ai.kb_documents
            WHERE id = $1
            "#,
        )
        .bind(id)
        .bind(pg_start as i32)
        .bind(pg_len as i32)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg)?;
        let slice: String = row.try_get("slice").map_err(map_pg)?;
        let total: i64 = row.try_get("total_len").map_err(map_pg)?;
        Ok((slice, total))
    }

    async fn add_document_path_alias(&self, doc_id: &str, alias: &str) -> StoreResult<KbDocumentRecord> {
        let (mut doc, _) = self.get_document_meta(doc_id).await?;
        let trimmed = alias.trim();
        if !trimmed.is_empty()
            && trimmed != doc.relative_path
            && !doc.path_aliases.iter().any(|a| a == trimmed)
        {
            doc.path_aliases.push(trimmed.to_string());
            doc.updated_at = Utc::now();
            sqlx::query(
                "UPDATE ai.kb_documents SET path_aliases = $2, updated_at = $3 WHERE id = $1",
            )
            .bind(doc_id)
            .bind(Json(&doc.path_aliases))
            .bind(doc.updated_at)
            .execute(&self.pool)
            .await
            .map_err(map_pg)?;
        }
        Ok(doc)
    }

    async fn find_document_by_hash(
        &self,
        kb_id: &str,
        file_hash: &str,
    ) -> StoreResult<Option<KbDocumentRecord>> {
        if file_hash.is_empty() {
            return Ok(None);
        }
        let row = sqlx::query(
            "SELECT * FROM ai.kb_documents WHERE kb_id = $1 AND file_hash = $2 LIMIT 1",
        )
        .bind(kb_id)
        .bind(file_hash)
        .fetch_optional(&self.pool)
        .await
        .map_err(map_pg)?;
        row.as_ref().map(scan_doc).transpose()
    }

    async fn create_document(&self, doc: KbDocumentRecord) -> StoreResult<KbDocumentRecord> {
        sqlx::query(
            r#"
            INSERT INTO ai.kb_documents (
                id, kb_id, file_name, relative_path, path_aliases, file_ext, mime_type, file_size, file_hash,
                storage_path, parsed_markdown, parse_status, parse_stage, error_message, summary,
                chunk_count, image_count, uploaded_by, uploaded_by_name, created_at, updated_at
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9,
                $10, $11, $12, $13, $14, $15,
                $16, $17, $18, $19, $20, $21
            )
            "#,
        )
        .bind(&doc.id)
        .bind(&doc.kb_id)
        .bind(&doc.file_name)
        .bind(&doc.relative_path)
        .bind(Json(&doc.path_aliases))
        .bind(&doc.file_ext)
        .bind(&doc.mime_type)
        .bind(doc.file_size)
        .bind(&doc.file_hash)
        .bind(&doc.storage_path)
        .bind(&doc.parsed_markdown)
        .bind(&doc.parse_status)
        .bind(&doc.parse_stage)
        .bind(&doc.error_message)
        .bind(&doc.summary)
        .bind(doc.chunk_count)
        .bind(doc.image_count)
        .bind(&doc.uploaded_by)
        .bind(&doc.uploaded_by_name)
        .bind(doc.created_at)
        .bind(doc.updated_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(doc)
    }

    async fn update_document_status(
        &self,
        doc_id: &str,
        parse_status: &str,
        parse_stage: &str,
        error_message: &str,
    ) -> StoreResult<()> {
        sqlx::query(
            "UPDATE ai.kb_documents SET parse_status = $2, parse_stage = $3, error_message = $4, updated_at = NOW() WHERE id = $1",
        )
        .bind(doc_id)
        .bind(parse_status)
        .bind(parse_stage)
        .bind(error_message)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(())
    }

    async fn update_document_completed(
        &self,
        doc_id: &str,
        parsed_markdown: &str,
        summary: &str,
        chunk_count: i32,
        image_count: i32,
    ) -> StoreResult<()> {
        sqlx::query(
            r#"
            UPDATE ai.kb_documents
            SET parsed_markdown = $2, summary = $3, chunk_count = $4, image_count = $5,
                parse_status = 'completed', parse_stage = '已完成', error_message = '', updated_at = NOW()
            WHERE id = $1
            "#,
        )
        .bind(doc_id)
        .bind(parsed_markdown)
        .bind(summary)
        .bind(chunk_count)
        .bind(image_count)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(())
    }

    async fn move_documents(
        &self,
        doc_ids: &[String],
        target_kb_id: &str,
        target_space_id: &str,
    ) -> StoreResult<usize> {
        if doc_ids.is_empty() {
            return Ok(0);
        }
        let mut tx = self.pool.begin().await.map_err(map_pg)?;
        let res = sqlx::query(
            "UPDATE ai.kb_documents SET kb_id = $2, updated_at = NOW() WHERE id = ANY($1)",
        )
        .bind(doc_ids)
        .bind(target_kb_id)
        .execute(&mut *tx)
        .await
        .map_err(map_pg)?;
        sqlx::query("UPDATE ai.kb_document_assets SET kb_id = $2 WHERE doc_id = ANY($1)")
            .bind(doc_ids)
            .bind(target_kb_id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        sqlx::query(
            "UPDATE ai.kb_chunks SET kb_id = $2, space_id = $3, updated_at = NOW() WHERE doc_id = ANY($1)",
        )
        .bind(doc_ids)
        .bind(target_kb_id)
        .bind(target_space_id)
        .execute(&mut *tx)
        .await
        .map_err(map_pg)?;
        tx.commit().await.map_err(map_pg)?;
        Ok(res.rows_affected() as usize)
    }

    async fn delete_document(&self, id: &str) -> StoreResult<()> {
        let res = sqlx::query("DELETE FROM ai.kb_documents WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    async fn replace_document_assets(
        &self,
        doc_id: &str,
        assets: &[KbDocumentAsset],
    ) -> StoreResult<()> {
        let mut tx = self.pool.begin().await.map_err(map_pg)?;
        sqlx::query("DELETE FROM ai.kb_document_assets WHERE doc_id = $1")
            .bind(doc_id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        for a in assets {
            sqlx::query(
                r#"
                INSERT INTO ai.kb_document_assets (
                    id, doc_id, kb_id, asset_index, origin_part, mime_type, storage_path,
                    width, height, vlm_caption, page_no, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                "#,
            )
            .bind(&a.id)
            .bind(&a.doc_id)
            .bind(&a.kb_id)
            .bind(a.asset_index)
            .bind(&a.origin_part)
            .bind(&a.mime_type)
            .bind(&a.storage_path)
            .bind(a.width)
            .bind(a.height)
            .bind(&a.vlm_caption)
            .bind(a.page_no)
            .bind(a.created_at)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        }
        tx.commit().await.map_err(map_pg)?;
        Ok(())
    }

    async fn list_document_assets(&self, doc_id: &str) -> StoreResult<Vec<KbDocumentAsset>> {
        let rows = sqlx::query(
            "SELECT * FROM ai.kb_document_assets WHERE doc_id = $1 ORDER BY asset_index ASC",
        )
        .bind(doc_id)
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg)?;
        rows.iter().map(scan_asset).collect()
    }

    async fn get_document_asset_by_index(
        &self,
        doc_id: &str,
        asset_index: i32,
    ) -> StoreResult<KbDocumentAsset> {
        let row = sqlx::query(
            "SELECT * FROM ai.kb_document_assets WHERE doc_id = $1 AND asset_index = $2",
        )
        .bind(doc_id)
        .bind(asset_index)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg)?;
        scan_asset(&row)
    }

    async fn replace_document_chunks(
        &self,
        doc_id: &str,
        chunks: &[KbChunkRecord],
    ) -> StoreResult<()> {
        let mut tx = self.pool.begin().await.map_err(map_pg)?;
        sqlx::query("DELETE FROM ai.kb_chunks WHERE doc_id = $1")
            .bind(doc_id)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;

        // 先插入 parent / flat（无 parent_id），再插入 child，避免外键顺序违例
        let (parents, children): (Vec<&KbChunkRecord>, Vec<&KbChunkRecord>) =
            chunks.iter().partition(|c| c.parent_id.is_none());

        for c in parents.into_iter().chain(children.into_iter()) {
            let emb: Option<Vector> = c.embedding.as_ref().map(|v| Vector::from(v.clone()));
            let emb_dim = c.embedding.as_ref().map(|v| v.len() as i32).unwrap_or(0);
            sqlx::query(
                r#"
                INSERT INTO ai.kb_chunks (
                    id, doc_id, kb_id, space_id, parent_id, chunk_kind, chunk_index, heading_path,
                    page_no, char_start, char_end, content, search_text, asset_ids, token_count,
                    is_enabled, embedding, embedding_dim, version, updated_by, created_at, updated_at
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8,
                    $9, $10, $11, $12, $13, $14, $15,
                    $16, $17, $18, $19, $20, $21, $22
                )
                "#,
            )
            .bind(&c.id)
            .bind(&c.doc_id)
            .bind(&c.kb_id)
            .bind(&c.space_id)
            .bind(&c.parent_id)
            .bind(&c.chunk_kind)
            .bind(c.chunk_index)
            .bind(&c.heading_path)
            .bind(c.page_no)
            .bind(c.char_start)
            .bind(c.char_end)
            .bind(&c.content)
            .bind(&c.search_text)
            .bind(Json(&c.asset_ids))
            .bind(c.token_count)
            .bind(c.is_enabled)
            .bind(emb)
            .bind(emb_dim)
            .bind(c.version)
            .bind(&c.updated_by)
            .bind(c.created_at)
            .bind(c.updated_at)
            .execute(&mut *tx)
            .await
            .map_err(map_pg)?;
        }
        tx.commit().await.map_err(map_pg)?;
        Ok(())
    }

    async fn delete_document_chunks(&self, doc_id: &str) -> StoreResult<()> {
        sqlx::query("DELETE FROM ai.kb_chunks WHERE doc_id = $1")
            .bind(doc_id)
            .execute(&self.pool)
            .await
            .map_err(map_pg)?;
        Ok(())
    }

    async fn list_document_chunks(&self, doc_id: &str) -> StoreResult<Vec<KbChunkRecord>> {
        let sql = format!(
            "SELECT {CHUNK_SELECT_COLS} FROM ai.kb_chunks WHERE doc_id = $1 ORDER BY chunk_index ASC"
        );
        let rows = sqlx::query(&sql)
            .bind(doc_id)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        rows.iter().map(scan_chunk).collect()
    }

    async fn list_document_chunks_page(
        &self,
        doc_id: &str,
        keyword: &str,
        offset: i64,
        limit: i64,
    ) -> StoreResult<(Vec<KbChunkRecord>, i64)> {
        let kw = keyword.trim();
        let off = offset.max(0);
        let lim = limit.clamp(1, 500);
        if kw.is_empty() {
            let total: i64 =
                sqlx::query_scalar("SELECT COUNT(*)::bigint FROM ai.kb_chunks WHERE doc_id = $1")
                    .bind(doc_id)
                    .fetch_one(&self.pool)
                    .await
                    .map_err(map_pg)?;
            let sql = format!(
                "SELECT {CHUNK_SELECT_COLS} FROM ai.kb_chunks WHERE doc_id = $1 ORDER BY chunk_index ASC LIMIT $2 OFFSET $3"
            );
            let rows = sqlx::query(&sql)
                .bind(doc_id)
                .bind(lim)
                .bind(off)
                .fetch_all(&self.pool)
                .await
                .map_err(map_pg)?;
            let items = rows
                .iter()
                .map(scan_chunk)
                .collect::<StoreResult<Vec<_>>>()?;
            Ok((items, total))
        } else {
            let pattern = format!("%{}%", kw.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_"));
            let total: i64 = sqlx::query_scalar(
                "SELECT COUNT(*)::bigint FROM ai.kb_chunks WHERE doc_id = $1 AND (content ILIKE $2 ESCAPE '\\' OR heading_path ILIKE $2 ESCAPE '\\')",
            )
            .bind(doc_id)
            .bind(&pattern)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
            let sql = format!(
                "SELECT {CHUNK_SELECT_COLS} FROM ai.kb_chunks WHERE doc_id = $1 AND (content ILIKE $2 ESCAPE '\\' OR heading_path ILIKE $2 ESCAPE '\\') ORDER BY chunk_index ASC LIMIT $3 OFFSET $4"
            );
            let rows = sqlx::query(&sql)
                .bind(doc_id)
                .bind(&pattern)
                .bind(lim)
                .bind(off)
                .fetch_all(&self.pool)
                .await
                .map_err(map_pg)?;
            let items = rows
                .iter()
                .map(scan_chunk)
                .collect::<StoreResult<Vec<_>>>()?;
            Ok((items, total))
        }
    }

    async fn find_chunk_position(&self, doc_id: &str, chunk_index: i32) -> StoreResult<Option<i64>> {
        let exists: Option<i32> = sqlx::query_scalar(
            "SELECT chunk_index FROM ai.kb_chunks WHERE doc_id = $1 AND chunk_index = $2 LIMIT 1",
        )
        .bind(doc_id)
        .bind(chunk_index)
        .fetch_optional(&self.pool)
        .await
        .map_err(map_pg)?;
        if exists.is_none() {
            return Ok(None);
        }
        let pos: i64 = sqlx::query_scalar(
            "SELECT COUNT(*)::bigint FROM ai.kb_chunks WHERE doc_id = $1 AND chunk_index < $2",
        )
        .bind(doc_id)
        .bind(chunk_index)
        .fetch_one(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(Some(pos))
    }

    async fn get_chunk(&self, chunk_id: &str) -> StoreResult<KbChunkRecord> {
        let sql = format!("SELECT {CHUNK_SELECT_COLS} FROM ai.kb_chunks WHERE id = $1");
        let row = sqlx::query(&sql)
            .bind(chunk_id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
        scan_chunk(&row)
    }

    async fn get_chunks_by_ids(&self, chunk_ids: &[String]) -> StoreResult<Vec<KbChunkRecord>> {
        if chunk_ids.is_empty() {
            return Ok(Vec::new());
        }
        let sql = format!("SELECT {CHUNK_SELECT_COLS} FROM ai.kb_chunks WHERE id = ANY($1)");
        let rows = sqlx::query(&sql)
            .bind(chunk_ids)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        rows.iter().map(scan_chunk).collect()
    }

    async fn update_chunk_content(
        &self,
        chunk_id: &str,
        content: &str,
        search_text: &str,
        token_count: i32,
        embedding: Option<Vec<f32>>,
        updated_by: &str,
    ) -> StoreResult<KbChunkRecord> {
        let emb: Option<Vector> = embedding.as_ref().map(|v| Vector::from(v.clone()));
        let emb_dim = embedding.as_ref().map(|v| v.len() as i32).unwrap_or(0);
        let res = sqlx::query(
            r#"
            UPDATE ai.kb_chunks
            SET content = $2, search_text = $3, token_count = $4,
                embedding = $5, embedding_dim = $6,
                version = version + 1, updated_by = $7, updated_at = NOW()
            WHERE id = $1
            "#,
        )
        .bind(chunk_id)
        .bind(content)
        .bind(search_text)
        .bind(token_count)
        .bind(emb)
        .bind(emb_dim)
        .bind(updated_by)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        self.get_chunk(chunk_id).await
    }

    async fn set_chunk_enabled(&self, chunk_id: &str, is_enabled: bool) -> StoreResult<KbChunkRecord> {
        let res = sqlx::query(
            "UPDATE ai.kb_chunks SET is_enabled = $2, updated_at = NOW() WHERE id = $1",
        )
        .bind(chunk_id)
        .bind(is_enabled)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        if res.rows_affected() == 0 {
            return Err(StoreError::NotFound);
        }
        self.get_chunk(chunk_id).await
    }

    async fn list_all_searchable_chunks(&self) -> StoreResult<Vec<KbChunkRecord>> {
        let sql = format!(
            "SELECT {CHUNK_SELECT_COLS} FROM ai.kb_chunks WHERE is_enabled = TRUE AND chunk_kind <> 'parent' ORDER BY doc_id, chunk_index ASC"
        );
        let rows = sqlx::query(&sql)
            .fetch_all(&self.pool)
            .await
            .map_err(map_pg)?;
        rows.iter().map(scan_chunk).collect()
    }

    async fn ensure_kb_vector_index(&self, kb_id: &str, dim: i32) -> StoreResult<()> {
        if dim <= 0 || dim > 2000 {
            return Ok(());
        }
        if !kb_id.chars().all(|c| c.is_ascii_hexdigit() || c == '-') || kb_id.len() > 36 {
            return Ok(());
        }
        let safe_name = kb_id.replace('-', "_");
        let idx_name = format!("idx_kb_vec_{safe_name}_{dim}");
        let ddl = format!(
            "CREATE INDEX IF NOT EXISTS {idx_name} ON ai.kb_chunks USING hnsw ((embedding::vector({dim})) vector_cosine_ops) WHERE kb_id = '{kb_id}' AND embedding_dim = {dim}"
        );
        if let Err(err) = self.pool.execute(ddl.as_str()).await {
            tracing::warn!(kb_id, dim, error = %err, "创建动态部分 HNSW 索引失败（不影响精确向量检索）");
        }
        Ok(())
    }

    async fn vector_search_chunks(
        &self,
        kb_ids: &[String],
        doc_ids: &[String],
        query_vec: &[f32],
        top_k: usize,
    ) -> StoreResult<Vec<VectorSearchHit>> {
        if kb_ids.is_empty() || query_vec.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let dim = query_vec.len() as i32;
        let qv = Vector::from(query_vec.to_vec());
        let rows = if doc_ids.is_empty() {
            let sql = format!(
                r#"
                SELECT {CHUNK_SELECT_COLS},
                       GREATEST(0.0, 1.0 - ((embedding::vector({dim})) <=> ($1::vector({dim})))) AS sim_score
                FROM ai.kb_chunks
                WHERE kb_id = ANY($2)
                  AND is_enabled = TRUE
                  AND chunk_kind <> 'parent'
                  AND embedding IS NOT NULL
                  AND embedding_dim = $3
                ORDER BY (embedding::vector({dim})) <=> ($1::vector({dim})) ASC
                LIMIT $4
                "#
            );
            sqlx::query(&sql)
                .bind(qv)
                .bind(kb_ids)
                .bind(dim)
                .bind(top_k as i64)
                .fetch_all(&self.pool)
                .await
                .map_err(map_pg)?
        } else {
            let sql = format!(
                r#"
                SELECT {CHUNK_SELECT_COLS},
                       GREATEST(0.0, 1.0 - ((embedding::vector({dim})) <=> ($1::vector({dim})))) AS sim_score
                FROM ai.kb_chunks
                WHERE kb_id = ANY($2)
                  AND doc_id = ANY($3)
                  AND is_enabled = TRUE
                  AND chunk_kind <> 'parent'
                  AND embedding IS NOT NULL
                  AND embedding_dim = $4
                ORDER BY (embedding::vector({dim})) <=> ($1::vector({dim})) ASC
                LIMIT $5
                "#
            );
            sqlx::query(&sql)
                .bind(qv)
                .bind(kb_ids)
                .bind(doc_ids)
                .bind(dim)
                .bind(top_k as i64)
                .fetch_all(&self.pool)
                .await
                .map_err(map_pg)?
        };
        let mut hits = Vec::with_capacity(rows.len());
        for r in &rows {
            let chunk = scan_chunk(r)?;
            let score: f64 = r.try_get("sim_score").unwrap_or(0.0);
            hits.push(VectorSearchHit { chunk, score });
        }
        Ok(hits)
    }

    async fn add_chunk_revision(&self, rev: KbChunkRevision) -> StoreResult<()> {
        sqlx::query(
            r#"
            INSERT INTO ai.kb_chunk_revisions (id, chunk_id, version, content, edited_by, edited_by_name, change_note, created_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            "#,
        )
        .bind(&rev.id)
        .bind(&rev.chunk_id)
        .bind(rev.version)
        .bind(&rev.content)
        .bind(&rev.edited_by)
        .bind(&rev.edited_by_name)
        .bind(&rev.change_note)
        .bind(rev.created_at)
        .execute(&self.pool)
        .await
        .map_err(map_pg)?;
        Ok(())
    }

    async fn list_chunk_revisions(&self, chunk_id: &str) -> StoreResult<Vec<KbChunkRevision>> {
        let rows = sqlx::query(
            "SELECT * FROM ai.kb_chunk_revisions WHERE chunk_id = $1 ORDER BY version DESC, created_at DESC",
        )
        .bind(chunk_id)
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg)?;
        rows.iter().map(scan_revision).collect()
    }

    async fn get_chunk_revision(&self, revision_id: &str) -> StoreResult<KbChunkRevision> {
        let row = sqlx::query("SELECT * FROM ai.kb_chunk_revisions WHERE id = $1")
            .bind(revision_id)
            .fetch_one(&self.pool)
            .await
            .map_err(map_pg)?;
        scan_revision(&row)
    }

    async fn count_docs_and_chunks_by_kb(&self) -> StoreResult<HashMap<String, (i64, i64)>> {
        let rows = sqlx::query(
            "SELECT kb_id, COUNT(*)::bigint AS doc_cnt, COALESCE(SUM(chunk_count), 0)::bigint AS chunk_cnt FROM ai.kb_documents GROUP BY kb_id",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg)?;
        let mut out = HashMap::new();
        for r in rows {
            let kid: String = r.try_get("kb_id").map_err(map_pg)?;
            let dc: i64 = r.try_get("doc_cnt").unwrap_or(0);
            let cc: i64 = r.try_get("chunk_cnt").unwrap_or(0);
            out.insert(kid, (dc, cc));
        }
        Ok(out)
    }

    async fn count_members_by_space(&self) -> StoreResult<HashMap<String, i64>> {
        let rows = sqlx::query(
            "SELECT space_id, COUNT(*)::bigint AS cnt FROM ai.kb_space_members GROUP BY space_id",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg)?;
        let mut out = HashMap::new();
        for r in rows {
            let sid: String = r.try_get("space_id").map_err(map_pg)?;
            let cnt: i64 = r.try_get("cnt").unwrap_or(0);
            out.insert(sid, cnt);
        }
        Ok(out)
    }

    async fn count_members_by_kb(&self) -> StoreResult<HashMap<String, i64>> {
        let rows = sqlx::query(
            "SELECT kb_id, COUNT(*)::bigint AS cnt FROM ai.kb_base_members GROUP BY kb_id",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(map_pg)?;
        let mut out = HashMap::new();
        for r in rows {
            let kid: String = r.try_get("kb_id").map_err(map_pg)?;
            let cnt: i64 = r.try_get("cnt").unwrap_or(0);
            out.insert(kid, cnt);
        }
        Ok(out)
    }
}

// ============================================================================
// In-Memory Implementation (Tests & Local Dev Without PG)
// ============================================================================

#[derive(Default)]
struct MemState {
    settings: KbPlatformSettings,
    spaces: HashMap<String, KbSpaceRecord>,
    space_members: HashMap<String, Vec<KbMemberRecord>>,
    bases: HashMap<String, KbBaseRecord>,
    base_members: HashMap<String, Vec<KbMemberRecord>>,
    documents: HashMap<String, KbDocumentRecord>,
    assets: HashMap<String, Vec<KbDocumentAsset>>,
    chunks: HashMap<String, KbChunkRecord>,
    revisions: HashMap<String, Vec<KbChunkRevision>>,
}

pub struct MemoryKbStore {
    inner: RwLock<MemState>,
}

impl MemoryKbStore {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(MemState::default()),
        }
    }
}

impl Default for MemoryKbStore {
    fn default() -> Self {
        Self::new()
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= f64::EPSILON {
        0.0
    } else {
        (dot / denom).clamp(0.0, 1.0)
    }
}

#[async_trait]
impl KbStore for MemoryKbStore {
    async fn get_settings(&self) -> StoreResult<KbPlatformSettings> {
        Ok(self.inner.read().unwrap().settings.clone())
    }

    async fn save_settings(&self, mut s: KbPlatformSettings) -> StoreResult<KbPlatformSettings> {
        s.default_config.sanitize();
        s.updated_at = Utc::now();
        s.has_ocr_parser_token = !s.ocr_parser_token_ciphertext.is_empty();
        self.inner.write().unwrap().settings = s.clone();
        Ok(s)
    }

    async fn list_spaces(&self) -> StoreResult<Vec<KbSpaceRecord>> {
        let mut list: Vec<KbSpaceRecord> = self
            .inner
            .read()
            .unwrap()
            .spaces
            .values()
            .cloned()
            .collect();
        list.sort_by_key(|s| s.created_at);
        Ok(list)
    }

    async fn get_space(&self, id: &str) -> StoreResult<KbSpaceRecord> {
        self.inner
            .read()
            .unwrap()
            .spaces
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn create_space(&self, space: KbSpaceRecord) -> StoreResult<KbSpaceRecord> {
        let mut g = self.inner.write().unwrap();
        if g.spaces.values().any(|s| s.name == space.name) {
            return Err(StoreError::Conflict(format!("知识空间 `{}` 已存在", space.name)));
        }
        g.spaces.insert(space.id.clone(), space.clone());
        Ok(space)
    }

    async fn update_space(&self, mut space: KbSpaceRecord) -> StoreResult<KbSpaceRecord> {
        let mut g = self.inner.write().unwrap();
        if !g.spaces.contains_key(&space.id) {
            return Err(StoreError::NotFound);
        }
        if g.spaces
            .values()
            .any(|s| s.id != space.id && s.name == space.name)
        {
            return Err(StoreError::Conflict(format!("知识空间 `{}` 已存在", space.name)));
        }
        space.updated_at = Utc::now();
        g.spaces.insert(space.id.clone(), space.clone());
        Ok(space)
    }

    async fn delete_space(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        if g.spaces.remove(id).is_none() {
            return Err(StoreError::NotFound);
        }
        g.space_members.remove(id);
        let kb_ids: Vec<String> = g
            .bases
            .values()
            .filter(|b| b.space_id == id)
            .map(|b| b.id.clone())
            .collect();
        for kid in kb_ids {
            g.bases.remove(&kid);
            g.base_members.remove(&kid);
            let doc_ids: Vec<String> = g
                .documents
                .values()
                .filter(|d| d.kb_id == kid)
                .map(|d| d.id.clone())
                .collect();
            for did in doc_ids {
                g.documents.remove(&did);
                g.assets.remove(&did);
            }
            g.chunks.retain(|_, c| c.kb_id != kid);
        }
        Ok(())
    }

    async fn list_space_members(&self, space_id: &str) -> StoreResult<Vec<KbMemberRecord>> {
        Ok(self
            .inner
            .read()
            .unwrap()
            .space_members
            .get(space_id)
            .cloned()
            .unwrap_or_default())
    }

    async fn replace_space_members(
        &self,
        space_id: &str,
        members: &[KbMemberRecord],
    ) -> StoreResult<Vec<KbMemberRecord>> {
        let mut g = self.inner.write().unwrap();
        g.space_members
            .insert(space_id.to_string(), members.to_vec());
        Ok(members.to_vec())
    }

    async fn list_user_space_roles(&self, user_id: &str) -> StoreResult<HashMap<String, KbRole>> {
        let g = self.inner.read().unwrap();
        let mut out = HashMap::new();
        for (sid, list) in &g.space_members {
            if let Some(m) = list.iter().find(|m| m.user_id == user_id) {
                out.insert(sid.clone(), m.role);
            }
        }
        Ok(out)
    }

    async fn list_bases(&self) -> StoreResult<Vec<KbBaseRecord>> {
        let mut list: Vec<KbBaseRecord> = self
            .inner
            .read()
            .unwrap()
            .bases
            .values()
            .cloned()
            .collect();
        list.sort_by_key(|b| b.created_at);
        Ok(list)
    }

    async fn list_bases_by_space(&self, space_id: &str) -> StoreResult<Vec<KbBaseRecord>> {
        let mut list: Vec<KbBaseRecord> = self
            .inner
            .read()
            .unwrap()
            .bases
            .values()
            .filter(|b| b.space_id == space_id)
            .cloned()
            .collect();
        list.sort_by_key(|b| b.created_at);
        Ok(list)
    }

    async fn get_base(&self, id: &str) -> StoreResult<KbBaseRecord> {
        self.inner
            .read()
            .unwrap()
            .bases
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn create_base(&self, base: KbBaseRecord) -> StoreResult<KbBaseRecord> {
        let mut g = self.inner.write().unwrap();
        if g.bases
            .values()
            .any(|b| b.space_id == base.space_id && b.name == base.name)
        {
            return Err(StoreError::Conflict(format!(
                "同空间下知识库 `{}` 已存在",
                base.name
            )));
        }
        g.bases.insert(base.id.clone(), base.clone());
        Ok(base)
    }

    async fn update_base(&self, mut base: KbBaseRecord) -> StoreResult<KbBaseRecord> {
        let mut g = self.inner.write().unwrap();
        if !g.bases.contains_key(&base.id) {
            return Err(StoreError::NotFound);
        }
        if g.bases
            .values()
            .any(|b| b.id != base.id && b.space_id == base.space_id && b.name == base.name)
        {
            return Err(StoreError::Conflict(format!(
                "同空间下知识库 `{}` 已存在",
                base.name
            )));
        }
        base.updated_at = Utc::now();
        g.bases.insert(base.id.clone(), base.clone());
        Ok(base)
    }

    async fn move_base(&self, kb_id: &str, target_space_id: &str) -> StoreResult<KbBaseRecord> {
        let mut g = self.inner.write().unwrap();
        let existing_name = g
            .bases
            .get(kb_id)
            .map(|b| b.name.clone())
            .ok_or(StoreError::NotFound)?;
        if g.bases
            .values()
            .any(|b| b.id != kb_id && b.space_id == target_space_id && b.name == existing_name)
        {
            return Err(StoreError::Conflict("目标空间已存在同名知识库".to_string()));
        }
        let updated = {
            let b = g.bases.get_mut(kb_id).ok_or(StoreError::NotFound)?;
            b.space_id = target_space_id.to_string();
            b.updated_at = Utc::now();
            b.clone()
        };
        for c in g.chunks.values_mut() {
            if c.kb_id == kb_id {
                c.space_id = target_space_id.to_string();
            }
        }
        Ok(updated)
    }

    async fn delete_base(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        if g.bases.remove(id).is_none() {
            return Err(StoreError::NotFound);
        }
        g.base_members.remove(id);
        let doc_ids: Vec<String> = g
            .documents
            .values()
            .filter(|d| d.kb_id == id)
            .map(|d| d.id.clone())
            .collect();
        for did in doc_ids {
            g.documents.remove(&did);
            g.assets.remove(&did);
        }
        g.chunks.retain(|_, c| c.kb_id != id);
        Ok(())
    }

    async fn list_base_members(&self, kb_id: &str) -> StoreResult<Vec<KbMemberRecord>> {
        Ok(self
            .inner
            .read()
            .unwrap()
            .base_members
            .get(kb_id)
            .cloned()
            .unwrap_or_default())
    }

    async fn replace_base_members(
        &self,
        kb_id: &str,
        members: &[KbMemberRecord],
    ) -> StoreResult<Vec<KbMemberRecord>> {
        self.inner
            .write()
            .unwrap()
            .base_members
            .insert(kb_id.to_string(), members.to_vec());
        Ok(members.to_vec())
    }

    async fn list_user_base_roles(&self, user_id: &str) -> StoreResult<HashMap<String, KbRole>> {
        let g = self.inner.read().unwrap();
        let mut out = HashMap::new();
        for (kid, list) in &g.base_members {
            if let Some(m) = list.iter().find(|m| m.user_id == user_id) {
                out.insert(kid.clone(), m.role);
            }
        }
        Ok(out)
    }

    async fn update_base_embedding_dim(&self, kb_id: &str, dim: i32) -> StoreResult<()> {
        if let Some(b) = self.inner.write().unwrap().bases.get_mut(kb_id) {
            b.embedding_dim = dim;
            b.updated_at = Utc::now();
        }
        Ok(())
    }

    async fn list_documents(&self, kb_id: &str) -> StoreResult<Vec<KbDocumentRecord>> {
        let mut list: Vec<KbDocumentRecord> = self
            .inner
            .read()
            .unwrap()
            .documents
            .values()
            .filter(|d| d.kb_id == kb_id)
            .cloned()
            .collect();
        list.sort_by(|a, b| {
            a.relative_path
                .cmp(&b.relative_path)
                .then_with(|| b.created_at.cmp(&a.created_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(list)
    }

    async fn list_documents_page(
        &self,
        kb_id: &str,
        query: &KbDocumentQuery,
    ) -> StoreResult<KbDocumentPage> {
        let all = self.list_documents(kb_id).await?;
        let kb_total = all.len();
        let active_count = all
            .iter()
            .filter(|d| is_active_parse_status(&d.parse_status))
            .count();
        let has_folders = all
            .iter()
            .any(|d| !doc_folder_path(&d.relative_path, &d.file_name).is_empty());

        let normalized_folder = query.folder.as_deref().map(normalize_folder_path);
        let q_lower = query.q.trim().to_lowercase();
        let filtered: Vec<KbDocumentRecord> = all
            .into_iter()
            .filter(|d| doc_matches_query(d, query, &normalized_folder, &q_lower))
            .collect();
        let total = filtered.len();
        let page = query.page.unwrap_or(1).max(1);
        let page_size = query.page_size.unwrap_or(100).clamp(1, 200);
        let offset = page.saturating_sub(1).saturating_mul(page_size);
        let items: Vec<KbDocumentRecord> = filtered
            .into_iter()
            .skip(offset)
            .take(page_size)
            .collect();
        let has_more = offset.saturating_add(items.len()) < total;
        Ok(KbDocumentPage {
            items,
            total,
            kb_total,
            active_count,
            has_folders,
            page,
            page_size,
            has_more,
        })
    }

    async fn summarize_document_folders(&self, kb_id: &str) -> StoreResult<KbFolderSummary> {
        let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
        for doc in self
            .inner
            .read()
            .unwrap()
            .documents
            .values()
            .filter(|d| d.kb_id == kb_id)
        {
            let fp = doc_folder_path(&doc.relative_path, &doc.file_name);
            let entry = counts.entry(fp).or_insert((0, 0));
            entry.0 += 1;
            if is_active_parse_status(&doc.parse_status) {
                entry.1 += 1;
            }
        }
        Ok(build_folder_summary_from_counts(
            counts.into_iter().map(|(p, (d, a))| (p, d, a)),
        ))
    }

    async fn list_document_ids(
        &self,
        kb_id: &str,
        query: &KbDocumentQuery,
    ) -> StoreResult<Vec<String>> {
        let all = self.list_documents(kb_id).await?;
        let normalized_folder = query.folder.as_deref().map(normalize_folder_path);
        let q_lower = query.q.trim().to_lowercase();
        Ok(all
            .into_iter()
            .filter(|d| doc_matches_query(d, query, &normalized_folder, &q_lower))
            .take(20001)
            .map(|d| d.id)
            .collect())
    }

    async fn get_document(&self, id: &str) -> StoreResult<KbDocumentRecord> {
        self.inner
            .read()
            .unwrap()
            .documents
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn get_document_meta(&self, id: &str) -> StoreResult<(KbDocumentRecord, i64)> {
        let mut doc = self.get_document(id).await?;
        let md_len = doc.parsed_markdown.chars().count() as i64;
        doc.parsed_markdown.clear();
        Ok((doc, md_len))
    }

    async fn get_document_markdown_slice(
        &self,
        id: &str,
        offset_chars: i64,
        limit_chars: i64,
    ) -> StoreResult<(String, i64)> {
        let doc = self.get_document(id).await?;
        let total = doc.parsed_markdown.chars().count() as i64;
        let skip = offset_chars.max(0) as usize;
        let take = limit_chars.clamp(1, 1_000_000) as usize;
        let slice: String = doc.parsed_markdown.chars().skip(skip).take(take).collect();
        Ok((slice, total))
    }

    async fn add_document_path_alias(&self, doc_id: &str, alias: &str) -> StoreResult<KbDocumentRecord> {
        let mut g = self.inner.write().unwrap();
        let doc = g.documents.get_mut(doc_id).ok_or(StoreError::NotFound)?;
        let trimmed = alias.trim();
        if !trimmed.is_empty()
            && trimmed != doc.relative_path
            && !doc.path_aliases.iter().any(|a| a == trimmed)
        {
            doc.path_aliases.push(trimmed.to_string());
            doc.updated_at = Utc::now();
        }
        Ok(doc.clone())
    }

    async fn find_document_by_hash(
        &self,
        kb_id: &str,
        file_hash: &str,
    ) -> StoreResult<Option<KbDocumentRecord>> {
        if file_hash.is_empty() {
            return Ok(None);
        }
        Ok(self
            .inner
            .read()
            .unwrap()
            .documents
            .values()
            .find(|d| d.kb_id == kb_id && d.file_hash == file_hash)
            .cloned())
    }

    async fn create_document(&self, doc: KbDocumentRecord) -> StoreResult<KbDocumentRecord> {
        self.inner
            .write()
            .unwrap()
            .documents
            .insert(doc.id.clone(), doc.clone());
        Ok(doc)
    }

    async fn update_document_status(
        &self,
        doc_id: &str,
        parse_status: &str,
        parse_stage: &str,
        error_message: &str,
    ) -> StoreResult<()> {
        if let Some(d) = self.inner.write().unwrap().documents.get_mut(doc_id) {
            d.parse_status = parse_status.to_string();
            d.parse_stage = parse_stage.to_string();
            d.error_message = error_message.to_string();
            d.updated_at = Utc::now();
        }
        Ok(())
    }

    async fn update_document_completed(
        &self,
        doc_id: &str,
        parsed_markdown: &str,
        summary: &str,
        chunk_count: i32,
        image_count: i32,
    ) -> StoreResult<()> {
        if let Some(d) = self.inner.write().unwrap().documents.get_mut(doc_id) {
            d.parsed_markdown = parsed_markdown.to_string();
            d.summary = summary.to_string();
            d.chunk_count = chunk_count;
            d.image_count = image_count;
            d.parse_status = "completed".to_string();
            d.parse_stage = "已完成".to_string();
            d.error_message.clear();
            d.updated_at = Utc::now();
        }
        Ok(())
    }

    async fn move_documents(
        &self,
        doc_ids: &[String],
        target_kb_id: &str,
        target_space_id: &str,
    ) -> StoreResult<usize> {
        let set: HashSet<&String> = doc_ids.iter().collect();
        let mut g = self.inner.write().unwrap();
        let mut moved = 0usize;
        for (id, d) in g.documents.iter_mut() {
            if set.contains(id) {
                d.kb_id = target_kb_id.to_string();
                d.updated_at = Utc::now();
                moved += 1;
            }
        }
        for id in doc_ids {
            if let Some(assets) = g.assets.get_mut(id) {
                for a in assets {
                    a.kb_id = target_kb_id.to_string();
                }
            }
        }
        for c in g.chunks.values_mut() {
            if set.contains(&c.doc_id) {
                c.kb_id = target_kb_id.to_string();
                c.space_id = target_space_id.to_string();
                c.updated_at = Utc::now();
            }
        }
        Ok(moved)
    }

    async fn delete_document(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        if g.documents.remove(id).is_none() {
            return Err(StoreError::NotFound);
        }
        g.assets.remove(id);
        let removed_chunks: Vec<String> = g
            .chunks
            .values()
            .filter(|c| c.doc_id == id)
            .map(|c| c.id.clone())
            .collect();
        for cid in removed_chunks {
            g.chunks.remove(&cid);
            g.revisions.remove(&cid);
        }
        Ok(())
    }

    async fn replace_document_assets(
        &self,
        doc_id: &str,
        assets: &[KbDocumentAsset],
    ) -> StoreResult<()> {
        self.inner
            .write()
            .unwrap()
            .assets
            .insert(doc_id.to_string(), assets.to_vec());
        Ok(())
    }

    async fn list_document_assets(&self, doc_id: &str) -> StoreResult<Vec<KbDocumentAsset>> {
        let mut list = self
            .inner
            .read()
            .unwrap()
            .assets
            .get(doc_id)
            .cloned()
            .unwrap_or_default();
        list.sort_by_key(|a| a.asset_index);
        Ok(list)
    }

    async fn get_document_asset_by_index(
        &self,
        doc_id: &str,
        asset_index: i32,
    ) -> StoreResult<KbDocumentAsset> {
        self.inner
            .read()
            .unwrap()
            .assets
            .get(doc_id)
            .and_then(|v| v.iter().find(|a| a.asset_index == asset_index).cloned())
            .ok_or(StoreError::NotFound)
    }

    async fn replace_document_chunks(
        &self,
        doc_id: &str,
        chunks: &[KbChunkRecord],
    ) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.chunks.retain(|_, c| c.doc_id != doc_id);
        for c in chunks {
            g.chunks.insert(c.id.clone(), c.clone());
        }
        Ok(())
    }

    async fn delete_document_chunks(&self, doc_id: &str) -> StoreResult<()> {
        self.inner
            .write()
            .unwrap()
            .chunks
            .retain(|_, c| c.doc_id != doc_id);
        Ok(())
    }

    async fn list_document_chunks(&self, doc_id: &str) -> StoreResult<Vec<KbChunkRecord>> {
        let mut list: Vec<KbChunkRecord> = self
            .inner
            .read()
            .unwrap()
            .chunks
            .values()
            .filter(|c| c.doc_id == doc_id)
            .cloned()
            .collect();
        list.sort_by_key(|c| c.chunk_index);
        Ok(list)
    }

    async fn list_document_chunks_page(
        &self,
        doc_id: &str,
        keyword: &str,
        offset: i64,
        limit: i64,
    ) -> StoreResult<(Vec<KbChunkRecord>, i64)> {
        let kw = keyword.trim().to_lowercase();
        let mut list: Vec<KbChunkRecord> = self
            .inner
            .read()
            .unwrap()
            .chunks
            .values()
            .filter(|c| {
                c.doc_id == doc_id
                    && (kw.is_empty()
                        || c.content.to_lowercase().contains(&kw)
                        || c.heading_path.to_lowercase().contains(&kw))
            })
            .cloned()
            .collect();
        list.sort_by_key(|c| c.chunk_index);
        let total = list.len() as i64;
        let off = offset.max(0) as usize;
        let lim = limit.clamp(1, 500) as usize;
        let items = list.into_iter().skip(off).take(lim).collect();
        Ok((items, total))
    }

    async fn find_chunk_position(&self, doc_id: &str, chunk_index: i32) -> StoreResult<Option<i64>> {
        let list = self.list_document_chunks(doc_id).await?;
        Ok(list
            .iter()
            .position(|c| c.chunk_index == chunk_index)
            .map(|p| p as i64))
    }

    async fn get_chunk(&self, chunk_id: &str) -> StoreResult<KbChunkRecord> {
        self.inner
            .read()
            .unwrap()
            .chunks
            .get(chunk_id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn get_chunks_by_ids(&self, chunk_ids: &[String]) -> StoreResult<Vec<KbChunkRecord>> {
        let g = self.inner.read().unwrap();
        Ok(chunk_ids
            .iter()
            .filter_map(|id| g.chunks.get(id).cloned())
            .collect())
    }

    async fn update_chunk_content(
        &self,
        chunk_id: &str,
        content: &str,
        search_text: &str,
        token_count: i32,
        embedding: Option<Vec<f32>>,
        updated_by: &str,
    ) -> StoreResult<KbChunkRecord> {
        let mut g = self.inner.write().unwrap();
        let c = g.chunks.get_mut(chunk_id).ok_or(StoreError::NotFound)?;
        c.content = content.to_string();
        c.search_text = search_text.to_string();
        c.token_count = token_count;
        c.embedding_dim = embedding.as_ref().map(|v| v.len() as i32).unwrap_or(0);
        c.embedding = embedding;
        c.version += 1;
        c.updated_by = updated_by.to_string();
        c.updated_at = Utc::now();
        Ok(c.clone())
    }

    async fn set_chunk_enabled(&self, chunk_id: &str, is_enabled: bool) -> StoreResult<KbChunkRecord> {
        let mut g = self.inner.write().unwrap();
        let c = g.chunks.get_mut(chunk_id).ok_or(StoreError::NotFound)?;
        c.is_enabled = is_enabled;
        c.updated_at = Utc::now();
        Ok(c.clone())
    }

    async fn list_all_searchable_chunks(&self) -> StoreResult<Vec<KbChunkRecord>> {
        Ok(self
            .inner
            .read()
            .unwrap()
            .chunks
            .values()
            .filter(|c| c.is_enabled && c.chunk_kind != "parent")
            .cloned()
            .collect())
    }

    async fn ensure_kb_vector_index(&self, _kb_id: &str, _dim: i32) -> StoreResult<()> {
        Ok(())
    }

    async fn vector_search_chunks(
        &self,
        kb_ids: &[String],
        doc_ids: &[String],
        query_vec: &[f32],
        top_k: usize,
    ) -> StoreResult<Vec<VectorSearchHit>> {
        let kb_set: HashSet<&String> = kb_ids.iter().collect();
        let doc_set: HashSet<&String> = doc_ids.iter().collect();
        let dim = query_vec.len() as i32;
        let g = self.inner.read().unwrap();
        let mut scored: Vec<VectorSearchHit> = g
            .chunks
            .values()
            .filter(|c| {
                c.is_enabled
                    && c.chunk_kind != "parent"
                    && kb_set.contains(&c.kb_id)
                    && (doc_set.is_empty() || doc_set.contains(&c.doc_id))
                    && c.embedding_dim == dim
            })
            .filter_map(|c| {
                let emb = c.embedding.as_ref()?;
                let score = cosine_similarity(emb, query_vec);
                Some(VectorSearchHit {
                    chunk: c.clone(),
                    score,
                })
            })
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
        Ok(scored)
    }

    async fn add_chunk_revision(&self, rev: KbChunkRevision) -> StoreResult<()> {
        self.inner
            .write()
            .unwrap()
            .revisions
            .entry(rev.chunk_id.clone())
            .or_default()
            .push(rev);
        Ok(())
    }

    async fn list_chunk_revisions(&self, chunk_id: &str) -> StoreResult<Vec<KbChunkRevision>> {
        let mut list = self
            .inner
            .read()
            .unwrap()
            .revisions
            .get(chunk_id)
            .cloned()
            .unwrap_or_default();
        list.sort_by(|a, b| b.version.cmp(&a.version));
        Ok(list)
    }

    async fn get_chunk_revision(&self, revision_id: &str) -> StoreResult<KbChunkRevision> {
        let g = self.inner.read().unwrap();
        for revs in g.revisions.values() {
            if let Some(r) = revs.iter().find(|r| r.id == revision_id) {
                return Ok(r.clone());
            }
        }
        Err(StoreError::NotFound)
    }

    async fn count_docs_and_chunks_by_kb(&self) -> StoreResult<HashMap<String, (i64, i64)>> {
        let g = self.inner.read().unwrap();
        let mut out: HashMap<String, (i64, i64)> = HashMap::new();
        for d in g.documents.values() {
            let e = out.entry(d.kb_id.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += d.chunk_count as i64;
        }
        Ok(out)
    }

    async fn count_members_by_space(&self) -> StoreResult<HashMap<String, i64>> {
        let g = self.inner.read().unwrap();
        Ok(g.space_members
            .iter()
            .map(|(k, v)| (k.clone(), v.len() as i64))
            .collect())
    }

    async fn count_members_by_kb(&self) -> StoreResult<HashMap<String, i64>> {
        let g = self.inner.read().unwrap();
        Ok(g.base_members
            .iter()
            .map(|(k, v)| (k.clone(), v.len() as i64))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_doc(id: &str, rel: &str, name: &str, status: &str) -> KbDocumentRecord {
        let now = Utc::now();
        KbDocumentRecord {
            id: id.to_string(),
            kb_id: "kb1".to_string(),
            file_name: name.to_string(),
            relative_path: rel.to_string(),
            path_aliases: Vec::new(),
            file_ext: "md".to_string(),
            mime_type: "text/markdown".to_string(),
            file_size: 12,
            file_hash: id.to_string(),
            storage_path: String::new(),
            parsed_markdown: String::new(),
            parse_status: status.to_string(),
            parse_stage: String::new(),
            error_message: String::new(),
            summary: String::new(),
            chunk_count: 1,
            image_count: 0,
            uploaded_by: "u1".to_string(),
            uploaded_by_name: "u1".to_string(),
            created_at: now,
            updated_at: now,
        }
    }

    #[tokio::test]
    async fn memory_pagination_folder_summary_and_ids() {
        let store = MemoryKbStore::new();
        store.create_document(mk_doc("d1", "root.md", "root.md", "completed")).await.unwrap();
        store.create_document(mk_doc("d2", "a/b/c1.md", "c1.md", "processing")).await.unwrap();
        store.create_document(mk_doc("d3", "a/b/c2.md", "c2.md", "completed")).await.unwrap();
        store.create_document(mk_doc("d4", "a/b/c3.md", "c3.md", "completed")).await.unwrap();
        store.create_document(mk_doc("d5", r#"x\y\z.md"#, "z.md", "pending")).await.unwrap();

        let summary = store.summarize_document_folders("kb1").await.unwrap();
        assert_eq!(summary.kb_total, 5);
        assert_eq!(summary.root_count, 1);
        assert_eq!(summary.root_active_count, 0);
        assert_eq!(summary.active_count, 2);
        let a = summary.folders.iter().find(|f| f.path == "a").unwrap();
        assert_eq!((a.direct_count, a.file_count, a.active_count), (0, 3, 1));
        let ab = summary.folders.iter().find(|f| f.path == "a/b").unwrap();
        assert_eq!((ab.direct_count, ab.file_count, ab.active_count), (3, 3, 1));
        assert!(summary.folders.iter().any(|f| f.path == "x/y"));

        let p1 = store
            .list_documents_page(
                "kb1",
                &KbDocumentQuery {
                    page: Some(1),
                    page_size: Some(2),
                    folder: Some("a/b".to_string()),
                    recursive: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(p1.total, 3);
        assert_eq!(p1.kb_total, 5);
        assert_eq!(p1.active_count, 2);
        assert!(p1.has_folders);
        assert!(p1.has_more);
        assert_eq!(p1.items.len(), 2);

        let p2 = store
            .list_documents_page(
                "kb1",
                &KbDocumentQuery {
                    page: Some(2),
                    page_size: Some(2),
                    folder: Some("a/b".to_string()),
                    recursive: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!p2.has_more);
        assert_eq!(p2.items.len(), 1);
        assert_eq!(p2.items[0].id, "d4");

        let root_only = store
            .list_documents_page(
                "kb1",
                &KbDocumentQuery {
                    page: Some(1),
                    page_size: Some(10),
                    folder: Some(String::new()),
                    recursive: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(root_only.total, 1);
        assert_eq!(root_only.items[0].id, "d1");

        let ids = store
            .list_document_ids(
                "kb1",
                &KbDocumentQuery {
                    folder: Some("a".to_string()),
                    recursive: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(ids, vec!["d2", "d3", "d4"]);
    }

    #[test]
    fn escape_like_and_normalize_folder() {
        assert_eq!(escape_like_pattern(r#"a%b_c\d"#), r#"a\%b\_c\\d"#);
        assert_eq!(normalize_folder_path(r#"\a\\b/.././c/"#), "a/b/c");
        assert_eq!(doc_folder_path("", "plain.txt"), "");
        assert_eq!(doc_folder_path("dir\\sub/file.txt", "file.txt"), "dir/sub");
    }
}
