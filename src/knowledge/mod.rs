//! TestX NG 原生知识库引擎（极简 WeKnora 内核，100% Rust 进程内实现）：
//! - 三层组织架构：知识空间（Space）→ 知识库（KB）→ 文档目录树（Document）
//! - 两级权限继承：Superuser > max(SpaceRole, BaseRole)
//! - 异步解析 Worker 池：anydoc 解析 + 内嵌图片提取 + 可选 VLM/摘要 + 批量 Embedding + pgvector + Tantivy BM25
//! - 混合检索与证据句柄：权限裁剪 → pgvector + Tantivy 并发召回 → RRF 融合 → Rerank 精排 → 父块上下文 + `#evidence:REF`

pub mod bm25;
pub mod chunker;
pub mod domain;
pub mod httpapi;
pub mod parser;
pub mod store;

use chrono::Utc;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::crypto::{decrypt_secret, encrypt_secret};
use crate::domain::RequestIdentity;
use crate::gateway::vision::compress_image_bytes;
use crate::gateway::{ModelGateway, UsageAttribution};
use crate::knowledge::bm25::TantivyBm25Index;
use crate::knowledge::chunker::{build_search_text, chunk_markdown};
use crate::knowledge::domain::*;
use crate::knowledge::parser::{
    extract_spreadsheet_sheets, parse_document_bytes, test_external_ocr_connection,
    OcrParserConfig, SpreadsheetSheet,
};
use crate::knowledge::store::KbStore;
use crate::store::StoreError;

pub const MAX_KB_FILE_BYTES: usize = 100 * 1024 * 1024;
const WORKER_CONCURRENCY: usize = 4;

#[derive(Debug, Clone, Serialize)]
pub struct KbContentSlice {
    pub kind: String,
    pub text: String,
    pub offset: usize,
    pub next_offset: usize,
    pub total: usize,
    pub has_more: bool,
    pub unit: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbChunkPage {
    pub items: Vec<KbChunkRecord>,
    pub total: usize,
    pub page: usize,
    pub page_size: usize,
    pub has_more: bool,
}

#[derive(Debug, Clone)]
pub enum KbError {
    BadRequest(String),
    Forbidden(String),
    NotFound(String),
    Conflict(String),
    Internal(String),
}

impl KbError {
    pub fn from_store(e: StoreError) -> Self {
        match e {
            StoreError::NotFound => Self::NotFound("资源不存在".to_string()),
            StoreError::Conflict(m) => Self::Conflict(m),
            StoreError::Other(m) => Self::Internal(m),
        }
    }
}

impl std::fmt::Display for KbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(m)
            | Self::Forbidden(m)
            | Self::NotFound(m)
            | Self::Conflict(m)
            | Self::Internal(m) => write!(f, "{m}"),
        }
    }
}

pub type KbResult<T> = Result<T, KbError>;

#[derive(Debug, Deserialize)]
pub struct UpdateSettingsInput {
    #[serde(default)]
    pub embedding_model_id: String,
    #[serde(default)]
    pub rerank_model_id: String,
    #[serde(default)]
    pub vlm_model_id: String,
    #[serde(default)]
    pub summary_model_id: String,
    #[serde(default)]
    pub chat_model_id: String,
    #[serde(default)]
    pub default_config: KbDefaultConfig,
    #[serde(default)]
    pub ocr_parser_url: String,
    #[serde(default)]
    pub ocr_parser_token: Option<String>,
    #[serde(default)]
    pub clear_ocr_parser_token: bool,
    #[serde(default)]
    pub vlm_pdf_fallback_enabled: bool,
}

#[derive(Debug, Deserialize)]
pub struct CreateSpaceInput {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub retrieval_config: KbSpaceRetrievalConfig,
}

#[derive(Debug, Deserialize)]
pub struct UpdateSpaceInput {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub retrieval_config: Option<KbSpaceRetrievalConfig>,
}

#[derive(Debug, Deserialize)]
pub struct CreateBaseInput {
    pub space_id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub embedding_model_id: Option<String>,
    #[serde(default)]
    pub vlm_model_id: Option<String>,
    #[serde(default)]
    pub summary_model_id: Option<String>,
    #[serde(default)]
    pub config: Option<KbBaseConfig>,
}

#[derive(Debug, Deserialize)]
pub struct UpdateBaseInput {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub embedding_model_id: Option<String>,
    #[serde(default)]
    pub vlm_model_id: Option<String>,
    #[serde(default)]
    pub summary_model_id: Option<String>,
    #[serde(default)]
    pub config: Option<KbBaseConfig>,
}

#[derive(Debug, Deserialize)]
pub struct UpdateChunkInput {
    pub content: String,
    #[serde(default)]
    pub change_note: String,
}

pub struct KnowledgeService {
    store: Arc<dyn KbStore>,
    gateway: Arc<ModelGateway>,
    bm25: Arc<TantivyBm25Index>,
    file_dir: PathBuf,
    secret_key: String,
    worker_sem: Arc<Semaphore>,
    active_jobs: DashMap<String, CancellationToken>,
}

impl KnowledgeService {
    pub fn new(
        store: Arc<dyn KbStore>,
        gateway: Arc<ModelGateway>,
        bm25: Arc<TantivyBm25Index>,
        file_dir: impl Into<PathBuf>,
        secret_key: impl Into<String>,
    ) -> Self {
        let dir = file_dir.into();
        let _ = std::fs::create_dir_all(&dir);
        Self {
            store,
            gateway,
            bm25,
            file_dir: dir,
            secret_key: secret_key.into(),
            worker_sem: Arc::new(Semaphore::new(WORKER_CONCURRENCY)),
            active_jobs: DashMap::new(),
        }
    }

    /// 启动自愈：若 Tantivy 目录为空且 PostgreSQL 中存在已启用的分块，自动后台全量重建 BM25 索引。
    pub async fn ensure_bm25_hydrated(self: &Arc<Self>) {
        if self.bm25.num_docs() > 0 {
            return;
        }
        match self.store.list_all_searchable_chunks().await {
            Ok(chunks) if !chunks.is_empty() => {
                match self.bm25.rebuild_all(&chunks) {
                    Ok(n) => tracing::info!(indexed = n, "已从 PostgreSQL 自愈重建知识库 Tantivy BM25 索引"),
                    Err(e) => tracing::warn!(error = %e, "自愈重建 Tantivy BM25 索引失败"),
                }
            }
            Ok(_) => {}
            Err(e) => tracing::warn!(error = %e, "查询可索引分块以自愈 Tantivy 失败"),
        }
    }

    pub fn store(&self) -> &Arc<dyn KbStore> {
        &self.store
    }

    // ---------------- Platform Settings (Admin) ----------------

    pub async fn get_settings(&self) -> KbResult<KbPlatformSettings> {
        self.store.get_settings().await.map_err(KbError::from_store)
    }

    pub async fn save_settings(&self, input: UpdateSettingsInput) -> KbResult<KbPlatformSettings> {
        let existing = self.store.get_settings().await.map_err(KbError::from_store)?;
        let (ct, nonce) = if input.clear_ocr_parser_token {
            (String::new(), String::new())
        } else if let Some(tok) = input
            .ocr_parser_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            encrypt_secret(&self.secret_key, tok)
                .map_err(|e| KbError::Internal(format!("加密 OCR Token 失败: {e}")))?
        } else {
            (
                existing.ocr_parser_token_ciphertext,
                existing.ocr_parser_token_nonce,
            )
        };

        let mut def_cfg = input.default_config;
        def_cfg.sanitize();
        let next = KbPlatformSettings {
            embedding_model_id: input.embedding_model_id.trim().to_string(),
            rerank_model_id: input.rerank_model_id.trim().to_string(),
            vlm_model_id: input.vlm_model_id.trim().to_string(),
            summary_model_id: input.summary_model_id.trim().to_string(),
            chat_model_id: input.chat_model_id.trim().to_string(),
            default_config: def_cfg,
            ocr_parser_url: input.ocr_parser_url.trim().trim_end_matches('/').to_string(),
            has_ocr_parser_token: !ct.is_empty(),
            ocr_parser_token_ciphertext: ct,
            ocr_parser_token_nonce: nonce,
            vlm_pdf_fallback_enabled: input.vlm_pdf_fallback_enabled,
            updated_at: Utc::now(),
        };
        self.store
            .save_settings(next)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn test_ocr_connection(
        &self,
        url_override: Option<&str>,
        token_override: Option<&str>,
    ) -> KbResult<(u16, String)> {
        let settings = self.store.get_settings().await.map_err(KbError::from_store)?;
        let url = url_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(settings.ocr_parser_url.as_str());
        let token = if let Some(t) = token_override.map(str::trim).filter(|s| !s.is_empty()) {
            t.to_string()
        } else if !settings.ocr_parser_token_ciphertext.is_empty() {
            decrypt_secret(
                &self.secret_key,
                &settings.ocr_parser_token_ciphertext,
                &settings.ocr_parser_token_nonce,
            )
            .unwrap_or_default()
        } else {
            String::new()
        };
        test_external_ocr_connection(url, &token)
            .await
            .map_err(KbError::BadRequest)
    }

    async fn load_ocr_config(&self) -> OcrParserConfig {
        let Ok(s) = self.store.get_settings().await else {
            return OcrParserConfig::default();
        };
        let token = if !s.ocr_parser_token_ciphertext.is_empty() {
            decrypt_secret(
                &self.secret_key,
                &s.ocr_parser_token_ciphertext,
                &s.ocr_parser_token_nonce,
            )
            .unwrap_or_default()
        } else {
            String::new()
        };
        OcrParserConfig {
            url: s.ocr_parser_url,
            token,
            vlm_pdf_fallback_enabled: s.vlm_pdf_fallback_enabled,
        }
    }

    // ---------------- Permissions Engine ----------------

    pub async fn effective_space_role(
        &self,
        id: &RequestIdentity,
        space_id: &str,
    ) -> KbResult<Option<KbRole>> {
        if id.is_superuser {
            return Ok(Some(KbRole::Admin));
        }
        let roles = self
            .store
            .list_user_space_roles(&id.user_id)
            .await
            .map_err(KbError::from_store)?;
        Ok(roles.get(space_id).copied())
    }

    pub async fn effective_kb_role(
        &self,
        id: &RequestIdentity,
        base: &KbBaseRecord,
    ) -> KbResult<Option<KbRole>> {
        if id.is_superuser {
            return Ok(Some(KbRole::Admin));
        }
        let s_roles = self
            .store
            .list_user_space_roles(&id.user_id)
            .await
            .map_err(KbError::from_store)?;
        let b_roles = self
            .store
            .list_user_base_roles(&id.user_id)
            .await
            .map_err(KbError::from_store)?;
        Ok(max_role(
            s_roles.get(&base.space_id).copied(),
            b_roles.get(&base.id).copied(),
        ))
    }

    pub async fn require_space_role(
        &self,
        id: &RequestIdentity,
        space_id: &str,
        min_role: KbRole,
    ) -> KbResult<(KbSpaceRecord, KbRole)> {
        let space = self
            .store
            .get_space(space_id)
            .await
            .map_err(KbError::from_store)?;
        let role = self
            .effective_space_role(id, space_id)
            .await?
            .ok_or_else(|| KbError::Forbidden("无权访问该知识空间".to_string()))?;
        if role < min_role {
            return Err(KbError::Forbidden("需要该知识空间的管理员权限".to_string()));
        }
        Ok((space, role))
    }

    pub async fn require_kb_role(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
        min_role: KbRole,
    ) -> KbResult<(KbBaseRecord, KbRole)> {
        let base = self.store.get_base(kb_id).await.map_err(KbError::from_store)?;
        let role = self
            .effective_kb_role(id, &base)
            .await?
            .ok_or_else(|| KbError::Forbidden("无权访问该知识库".to_string()))?;
        if role < min_role {
            return Err(KbError::Forbidden("需要该知识库的管理员权限".to_string()));
        }
        Ok((base, role))
    }

    // ---------------- Spaces CRUD ----------------

    pub async fn list_spaces(&self, id: &RequestIdentity) -> KbResult<Vec<KbSpaceView>> {
        let all_spaces = self.store.list_spaces().await.map_err(KbError::from_store)?;
        let all_bases = self.store.list_bases().await.map_err(KbError::from_store)?;
        let doc_counts = self
            .store
            .count_docs_and_chunks_by_kb()
            .await
            .map_err(KbError::from_store)?;
        let member_counts = self
            .store
            .count_members_by_space()
            .await
            .map_err(KbError::from_store)?;

        let (s_roles, b_roles) = if id.is_superuser {
            (HashMap::new(), HashMap::new())
        } else {
            (
                self.store
                    .list_user_space_roles(&id.user_id)
                    .await
                    .map_err(KbError::from_store)?,
                self.store
                    .list_user_base_roles(&id.user_id)
                    .await
                    .map_err(KbError::from_store)?,
            )
        };

        let mut out = Vec::new();
        for space in all_spaces {
            let space_bases: Vec<&KbBaseRecord> =
                all_bases.iter().filter(|b| b.space_id == space.id).collect();
            let eff_role = if id.is_superuser {
                Some(KbRole::Admin)
            } else {
                let direct = s_roles.get(&space.id).copied();
                if direct.is_some() {
                    direct
                } else if space_bases.iter().any(|b| b_roles.contains_key(&b.id)) {
                    // 用户仅被授予空间内某知识库权限时，允许看到空间外壳（Viewer 视图）
                    Some(KbRole::Viewer)
                } else {
                    None
                }
            };
            let Some(role) = eff_role else {
                continue;
            };
            let visible_bases: Vec<&KbBaseRecord> = if id.is_superuser || s_roles.contains_key(&space.id)
            {
                space_bases
            } else {
                space_bases
                    .into_iter()
                    .filter(|b| b_roles.contains_key(&b.id))
                    .collect()
            };
            let doc_cnt: i64 = visible_bases
                .iter()
                .map(|b| doc_counts.get(&b.id).map(|(d, _)| *d).unwrap_or(0))
                .sum();
            out.push(KbSpaceView {
                base_count: visible_bases.len() as i64,
                doc_count: doc_cnt,
                member_count: member_counts.get(&space.id).copied().unwrap_or(0),
                effective_role: role,
                space,
            });
        }
        Ok(out)
    }

    pub async fn create_space(
        &self,
        id: &RequestIdentity,
        input: CreateSpaceInput,
    ) -> KbResult<KbSpaceView> {
        let name = input.name.trim();
        if name.is_empty() || name.chars().count() > 150 {
            return Err(KbError::BadRequest("知识空间名称不能为空且不超过 150 字".to_string()));
        }
        let now = Utc::now();
        let rec = KbSpaceRecord {
            id: Uuid::new_v4().to_string(),
            name: name.to_string(),
            description: input.description.trim().to_string(),
            created_by: id.user_id.clone(),
            created_by_name: id.username.clone(),
            retrieval_config: input.retrieval_config,
            created_at: now,
            updated_at: now,
        };
        let created = self
            .store
            .create_space(rec)
            .await
            .map_err(KbError::from_store)?;

        // 自动将创建者设为空间 admin
        let creator_member = KbMemberRecord {
            user_id: id.user_id.clone(),
            username: id.username.clone(),
            display_name: id.username.clone(),
            role: KbRole::Admin,
            created_at: now,
            updated_at: now,
        };
        let _ = self
            .store
            .replace_space_members(&created.id, &[creator_member])
            .await;

        Ok(KbSpaceView {
            space: created,
            effective_role: KbRole::Admin,
            base_count: 0,
            doc_count: 0,
            member_count: 1,
        })
    }

    pub async fn update_space(
        &self,
        id: &RequestIdentity,
        space_id: &str,
        input: UpdateSpaceInput,
    ) -> KbResult<KbSpaceRecord> {
        let (mut space, _) = self.require_space_role(id, space_id, KbRole::Admin).await?;
        if let Some(name) = input.name {
            let trimmed = name.trim();
            if trimmed.is_empty() || trimmed.chars().count() > 150 {
                return Err(KbError::BadRequest("知识空间名称不能为空且不超过 150 字".to_string()));
            }
            space.name = trimmed.to_string();
        }
        if let Some(desc) = input.description {
            space.description = desc.trim().to_string();
        }
        if let Some(rc) = input.retrieval_config {
            space.retrieval_config = rc;
        }
        self.store
            .update_space(space)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn delete_space(&self, id: &RequestIdentity, space_id: &str) -> KbResult<()> {
        self.require_space_role(id, space_id, KbRole::Admin).await?;
        let bases = self
            .store
            .list_bases_by_space(space_id)
            .await
            .map_err(KbError::from_store)?;
        for b in &bases {
            if let Ok(docs) = self.store.list_documents(&b.id).await {
                for d in docs {
                    self.cancel_job(&d.id);
                    self.remove_document_files(&d);
                }
            }
        }
        self.store
            .delete_space(space_id)
            .await
            .map_err(KbError::from_store)?;
        let _ = self.bm25.delete_space(space_id);
        Ok(())
    }

    pub async fn list_space_members(
        &self,
        id: &RequestIdentity,
        space_id: &str,
    ) -> KbResult<Vec<KbMemberRecord>> {
        self.require_space_role(id, space_id, KbRole::Viewer).await?;
        self.store
            .list_space_members(space_id)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn update_space_members(
        &self,
        id: &RequestIdentity,
        space_id: &str,
        inputs: Vec<KbMemberInput>,
    ) -> KbResult<Vec<KbMemberRecord>> {
        self.require_space_role(id, space_id, KbRole::Admin).await?;
        let members = normalize_members(inputs);
        self.store
            .replace_space_members(space_id, &members)
            .await
            .map_err(KbError::from_store)
    }

    // ---------------- Bases CRUD & Tree ----------------

    pub async fn list_bases(
        &self,
        id: &RequestIdentity,
        space_id: Option<&str>,
    ) -> KbResult<Vec<KbBaseView>> {
        let spaces = self.store.list_spaces().await.map_err(KbError::from_store)?;
        let space_names: HashMap<String, String> = spaces
            .into_iter()
            .map(|s| (s.id, s.name))
            .collect();
        let all_bases = if let Some(sid) = space_id.map(str::trim).filter(|s| !s.is_empty()) {
            self.store
                .list_bases_by_space(sid)
                .await
                .map_err(KbError::from_store)?
        } else {
            self.store.list_bases().await.map_err(KbError::from_store)?
        };
        let doc_counts = self
            .store
            .count_docs_and_chunks_by_kb()
            .await
            .map_err(KbError::from_store)?;
        let member_counts = self
            .store
            .count_members_by_kb()
            .await
            .map_err(KbError::from_store)?;
        let (s_roles, b_roles) = if id.is_superuser {
            (HashMap::new(), HashMap::new())
        } else {
            (
                self.store
                    .list_user_space_roles(&id.user_id)
                    .await
                    .map_err(KbError::from_store)?,
                self.store
                    .list_user_base_roles(&id.user_id)
                    .await
                    .map_err(KbError::from_store)?,
            )
        };

        let mut out = Vec::new();
        for base in all_bases {
            let role = if id.is_superuser {
                Some(KbRole::Admin)
            } else {
                max_role(
                    s_roles.get(&base.space_id).copied(),
                    b_roles.get(&base.id).copied(),
                )
            };
            let Some(eff_role) = role else {
                continue;
            };
            let (doc_count, chunk_count) = doc_counts.get(&base.id).copied().unwrap_or((0, 0));
            let member_count = member_counts.get(&base.id).copied().unwrap_or(0);
            let space_name = space_names
                .get(&base.space_id)
                .cloned()
                .unwrap_or_default();
            out.push(KbBaseView {
                base,
                space_name,
                effective_role: eff_role,
                doc_count,
                chunk_count,
                member_count,
            });
        }
        Ok(out)
    }

    pub async fn get_base_view(&self, id: &RequestIdentity, kb_id: &str) -> KbResult<KbBaseView> {
        let (base, eff_role) = self.require_kb_role(id, kb_id, KbRole::Viewer).await?;
        let space = self
            .store
            .get_space(&base.space_id)
            .await
            .map_err(KbError::from_store)?;
        let doc_counts = self
            .store
            .count_docs_and_chunks_by_kb()
            .await
            .map_err(KbError::from_store)?;
        let member_counts = self
            .store
            .count_members_by_kb()
            .await
            .map_err(KbError::from_store)?;
        let (doc_count, chunk_count) = doc_counts.get(&base.id).copied().unwrap_or((0, 0));
        let member_count = member_counts.get(&base.id).copied().unwrap_or(0);
        Ok(KbBaseView {
            base,
            space_name: space.name,
            effective_role: eff_role,
            doc_count,
            chunk_count,
            member_count,
        })
    }

    pub async fn get_tree(&self, id: &RequestIdentity) -> KbResult<Vec<KbTreeSpaceNode>> {
        let spaces = self.list_spaces(id).await?;
        let bases = self.list_bases(id, None).await?;
        let mut by_space: HashMap<String, Vec<KbTreeBaseNode>> = HashMap::new();
        for b in bases {
            by_space
                .entry(b.base.space_id.clone())
                .or_default()
                .push(KbTreeBaseNode {
                    id: b.base.id,
                    space_id: b.base.space_id,
                    name: b.base.name,
                    description: b.base.description,
                    effective_role: b.effective_role,
                    embedding_model_id: b.base.embedding_model_id,
                    embedding_dim: b.base.embedding_dim,
                    doc_count: b.doc_count,
                    chunk_count: b.chunk_count,
                });
        }
        Ok(spaces
            .into_iter()
            .map(|s| KbTreeSpaceNode {
                bases: by_space.remove(&s.space.id).unwrap_or_default(),
                id: s.space.id,
                name: s.space.name,
                description: s.space.description,
                effective_role: s.effective_role,
            })
            .collect())
    }

    pub async fn create_base(
        &self,
        id: &RequestIdentity,
        input: CreateBaseInput,
    ) -> KbResult<KbBaseView> {
        let (space, _) = self
            .require_space_role(id, &input.space_id, KbRole::Admin)
            .await?;
        let name = input.name.trim();
        if name.is_empty() || name.chars().count() > 150 {
            return Err(KbError::BadRequest("知识库名称不能为空且不超过 150 字".to_string()));
        }
        let settings = self.store.get_settings().await.map_err(KbError::from_store)?;
        let mut cfg = input
            .config
            .unwrap_or_else(|| KbBaseConfig::from_platform_default(&settings.default_config));
        cfg.sanitize();

        let embedding_model_id = match input.embedding_model_id {
            Some(v) => v.trim().to_string(),
            None => settings.embedding_model_id.clone(),
        };
        let vlm_model_id = match input.vlm_model_id {
            Some(v) => v.trim().to_string(),
            None => settings.vlm_model_id.clone(),
        };
        let summary_model_id = match input.summary_model_id {
            Some(v) => v.trim().to_string(),
            None => settings.summary_model_id.clone(),
        };

        let now = Utc::now();
        let rec = KbBaseRecord {
            id: Uuid::new_v4().to_string(),
            space_id: space.id.clone(),
            name: name.to_string(),
            description: input.description.trim().to_string(),
            embedding_model_id,
            embedding_dim: 0,
            vlm_model_id,
            summary_model_id,
            config: cfg,
            created_by: id.user_id.clone(),
            created_by_name: id.username.clone(),
            created_at: now,
            updated_at: now,
        };
        let created = self
            .store
            .create_base(rec)
            .await
            .map_err(KbError::from_store)?;

        Ok(KbBaseView {
            base: created,
            space_name: space.name,
            effective_role: KbRole::Admin,
            doc_count: 0,
            chunk_count: 0,
            member_count: 0,
        })
    }

    pub async fn update_base(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
        input: UpdateBaseInput,
    ) -> KbResult<KbBaseRecord> {
        let (mut base, _) = self.require_kb_role(id, kb_id, KbRole::Admin).await?;
        if let Some(name) = input.name {
            let t = name.trim();
            if t.is_empty() || t.chars().count() > 150 {
                return Err(KbError::BadRequest("知识库名称不能为空且不超过 150 字".to_string()));
            }
            base.name = t.to_string();
        }
        if let Some(desc) = input.description {
            base.description = desc.trim().to_string();
        }
        if let Some(emb) = input.embedding_model_id {
            let trimmed = emb.trim().to_string();
            if trimmed != base.embedding_model_id && base.embedding_dim > 0 {
                let docs = self
                    .store
                    .list_documents(kb_id)
                    .await
                    .map_err(KbError::from_store)?;
                if docs.iter().any(|d| d.parse_status == "completed") {
                    return Err(KbError::Conflict(
                        "该知识库已有已完成向量化的文档；如需切换嵌入模型，请使用「重建索引」功能统一重算向量。".to_string(),
                    ));
                }
            }
            base.embedding_model_id = trimmed;
            if base.embedding_model_id.is_empty() {
                base.embedding_dim = 0;
            }
        }
        if let Some(vlm) = input.vlm_model_id {
            base.vlm_model_id = vlm.trim().to_string();
        }
        if let Some(sum) = input.summary_model_id {
            base.summary_model_id = sum.trim().to_string();
        }
        if let Some(mut cfg) = input.config {
            cfg.sanitize();
            base.config = cfg;
        }
        self.store
            .update_base(base)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn move_base(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
        target_space_id: &str,
    ) -> KbResult<KbBaseRecord> {
        self.require_kb_role(id, kb_id, KbRole::Admin).await?;
        self.require_space_role(id, target_space_id, KbRole::Admin)
            .await?;
        let updated = self
            .store
            .move_base(kb_id, target_space_id)
            .await
            .map_err(KbError::from_store)?;
        // 同步 Tantivy 中该库文档的 space_id
        if let Ok(docs) = self.store.list_documents(kb_id).await {
            for d in docs {
                if let Ok(chunks) = self.store.list_document_chunks(&d.id).await {
                    let _ = self.bm25.replace_doc_chunks(&d.id, &chunks);
                }
            }
        }
        Ok(updated)
    }

    pub async fn delete_base(&self, id: &RequestIdentity, kb_id: &str) -> KbResult<()> {
        self.require_kb_role(id, kb_id, KbRole::Admin).await?;
        if let Ok(docs) = self.store.list_documents(kb_id).await {
            for d in docs {
                self.cancel_job(&d.id);
                self.remove_document_files(&d);
            }
        }
        self.store
            .delete_base(kb_id)
            .await
            .map_err(KbError::from_store)?;
        let _ = self.bm25.delete_kb(kb_id);
        Ok(())
    }

    pub async fn list_base_members(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
    ) -> KbResult<Vec<KbMemberRecord>> {
        self.require_kb_role(id, kb_id, KbRole::Viewer).await?;
        self.store
            .list_base_members(kb_id)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn update_base_members(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
        inputs: Vec<KbMemberInput>,
    ) -> KbResult<Vec<KbMemberRecord>> {
        self.require_kb_role(id, kb_id, KbRole::Admin).await?;
        let members = normalize_members(inputs);
        self.store
            .replace_base_members(kb_id, &members)
            .await
            .map_err(KbError::from_store)
    }

    /// 重建整个知识库索引（支持同时切换 Embedding 模型或切分参数后重跑全部文档）。
    pub async fn rebuild_base(
        self: &Arc<Self>,
        id: &RequestIdentity,
        kb_id: &str,
        new_embedding_model_id: Option<String>,
    ) -> KbResult<usize> {
        let (mut base, _) = self.require_kb_role(id, kb_id, KbRole::Admin).await?;
        if let Some(new_emb) = new_embedding_model_id {
            base.embedding_model_id = new_emb.trim().to_string();
            base.embedding_dim = 0;
            self.store
                .update_base(base)
                .await
                .map_err(KbError::from_store)?;
        }
        let docs = self
            .store
            .list_documents(kb_id)
            .await
            .map_err(KbError::from_store)?;
        let mut scheduled = 0usize;
        for doc in docs {
            if doc.storage_path.is_empty() || !Path::new(&doc.storage_path).exists() {
                continue;
            }
            self.cancel_job(&doc.id);
            let _ = self
                .store
                .update_document_status(&doc.id, "pending", "排队等待重建索引", "")
                .await;
            self.spawn_parse_job(doc.id, id.clone());
            scheduled += 1;
        }
        Ok(scheduled)
    }

    // ---------------- Documents & Worker Pipeline ----------------

    pub async fn list_documents(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
    ) -> KbResult<Vec<KbDocumentRecord>> {
        self.require_kb_role(id, kb_id, KbRole::Viewer).await?;
        self.store
            .list_documents(kb_id)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn list_documents_page(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
        query: KbDocumentQuery,
    ) -> KbResult<KbDocumentPage> {
        self.require_kb_role(id, kb_id, KbRole::Viewer).await?;
        self.store
            .list_documents_page(kb_id, &query)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn summarize_document_folders(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
    ) -> KbResult<KbFolderSummary> {
        self.require_kb_role(id, kb_id, KbRole::Viewer).await?;
        self.store
            .summarize_document_folders(kb_id)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn list_document_ids(
        &self,
        id: &RequestIdentity,
        kb_id: &str,
        query: KbDocumentQuery,
    ) -> KbResult<Vec<String>> {
        self.require_kb_role(id, kb_id, KbRole::Viewer).await?;
        self.store
            .list_document_ids(kb_id, &query)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn get_document_detail(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
    ) -> KbResult<(KbDocumentRecord, Vec<KbDocumentAsset>, KbBaseRecord, KbRole)> {
        let doc = self
            .store
            .get_document(doc_id)
            .await
            .map_err(KbError::from_store)?;
        let (base, role) = self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        let assets = self
            .store
            .list_document_assets(doc_id)
            .await
            .map_err(KbError::from_store)?;
        Ok((doc, assets, base, role))
    }

    /// 读取文档详情（默认跳过 `parsed_markdown` 大字段以秒开预览；按需通过 `include_markdown` 返回全量）。
    pub async fn get_document_detail_meta(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
        include_markdown: bool,
    ) -> KbResult<(KbDocumentRecord, usize, Vec<KbDocumentAsset>, KbBaseRecord, KbRole)> {
        let (doc, md_len) = if include_markdown {
            let d = self
                .store
                .get_document(doc_id)
                .await
                .map_err(KbError::from_store)?;
            let len = d.parsed_markdown.chars().count();
            (d, len)
        } else {
            let (d, len) = self
                .store
                .get_document_meta(doc_id)
                .await
                .map_err(KbError::from_store)?;
            (d, len.max(0) as usize)
        };
        let (base, role) = self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        let assets = self
            .store
            .list_document_assets(doc_id)
            .await
            .map_err(KbError::from_store)?;
        Ok((doc, md_len, assets, base, role))
    }

    /// 上传文档至知识库（支持文件夹相对路径、SHA-256 去重与异步解析入库）。
    pub async fn upload_document(
        self: &Arc<Self>,
        id: &RequestIdentity,
        kb_id: &str,
        raw_file_name: &str,
        raw_relative_path: Option<&str>,
        raw_mime: &str,
        bytes: Vec<u8>,
        overwrite_duplicate: bool,
    ) -> KbResult<KbDocumentRecord> {
        let (_base, _) = self.require_kb_role(id, kb_id, KbRole::Admin).await?;
        if bytes.is_empty() || bytes.len() > MAX_KB_FILE_BYTES {
            return Err(KbError::BadRequest(format!(
                "文件大小需在 1B..={}MiB 之间",
                MAX_KB_FILE_BYTES / (1024 * 1024)
            )));
        }

        let file_name = sanitize_file_name(raw_file_name);
        let relative_path = sanitize_relative_path(
            raw_relative_path.unwrap_or(&file_name),
            &file_name,
        );
        let file_ext = Path::new(&file_name)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mime_type = if raw_mime.trim().is_empty() || raw_mime == "application/octet-stream" {
            guess_mime_from_ext(&file_ext).to_string()
        } else {
            raw_mime.trim().to_string()
        };

        let file_hash = {
            let mut h = Sha256::new();
            h.update(&bytes);
            hex::encode(h.finalize())
        };

        if let Some(existing) = self
            .store
            .find_document_by_hash(kb_id, &file_hash)
            .await
            .map_err(KbError::from_store)?
        {
            if !overwrite_duplicate {
                // 对齐老版 TestX：内容相同但相对路径不同时（如文件夹上传共享图片或旧路径引用），
                // 将新路径记入 path_aliases，保证同库 Markdown 相对链接两条路径均可正常解析。
                if relative_path != existing.relative_path
                    && !existing.path_aliases.iter().any(|a| a == &relative_path)
                {
                    let aliased = self
                        .store
                        .add_document_path_alias(&existing.id, &relative_path)
                        .await
                        .map_err(KbError::from_store)?;
                    return Ok(aliased);
                }
                return Err(KbError::Conflict(format!(
                    "知识库中已存在内容完全相同的文档「{}」",
                    existing.relative_path
                )));
            }
            // 覆盖：清理旧文档
            self.cancel_job(&existing.id);
            self.remove_document_files(&existing);
            let _ = self.store.delete_document(&existing.id).await;
            let _ = self.bm25.delete_doc(&existing.id);
        }

        let doc_id = Uuid::new_v4().to_string();
        let doc_dir = self.file_dir.join(kb_id).join(&doc_id);
        tokio::fs::create_dir_all(&doc_dir)
            .await
            .map_err(|e| KbError::Internal(format!("创建文档存储目录失败: {e}")))?;
        let orig_path = doc_dir.join(format!("source_{file_name}"));
        tokio::fs::write(&orig_path, &bytes)
            .await
            .map_err(|e| KbError::Internal(format!("写入文档原文件失败: {e}")))?;

        let now = Utc::now();
        let rec = KbDocumentRecord {
            id: doc_id.clone(),
            kb_id: kb_id.to_string(),
            file_name,
            relative_path,
            path_aliases: Vec::new(),
            file_ext,
            mime_type,
            file_size: bytes.len() as i64,
            file_hash,
            storage_path: orig_path.to_string_lossy().to_string(),
            parsed_markdown: String::new(),
            parse_status: "pending".to_string(),
            parse_stage: "排队等待解析".to_string(),
            error_message: String::new(),
            summary: String::new(),
            chunk_count: 0,
            image_count: 0,
            uploaded_by: id.user_id.clone(),
            uploaded_by_name: id.username.clone(),
            created_at: now,
            updated_at: now,
        };
        let saved = self
            .store
            .create_document(rec)
            .await
            .map_err(KbError::from_store)?;

        self.spawn_parse_job(doc_id, id.clone());
        Ok(saved)
    }

    /// 同步执行单个文档的解析入库（供单元测试/确定性集成测试或 Worker 调用）。
    pub async fn process_document_now(
        self: &Arc<Self>,
        doc_id: &str,
        id: &RequestIdentity,
        cancel: CancellationToken,
    ) -> Result<(), String> {
        let doc = self
            .store
            .get_document(doc_id)
            .await
            .map_err(|e| format!("读取文档记录失败: {e}"))?;
        let base = self
            .store
            .get_base(&doc.kb_id)
            .await
            .map_err(|e| format!("读取知识库记录失败: {e}"))?;

        if cancel.is_cancelled() {
            self.mark_cancelled(doc_id).await;
            return Ok(());
        }

        let _ = self
            .store
            .update_document_status(doc_id, "processing", "正在解析文档内容", "")
            .await;

        let raw_bytes = tokio::fs::read(&doc.storage_path)
            .await
            .map_err(|e| format!("读取磁盘原文件失败: {e}"))?;
        let ocr_cfg = self.load_ocr_config().await;
        let parsed = parse_document_bytes(
            &doc.file_name,
            &doc.file_ext,
            &doc.mime_type,
            raw_bytes,
            &ocr_cfg,
        )
        .await?;

        if cancel.is_cancelled() {
            self.mark_cancelled(doc_id).await;
            return Ok(());
        }

        // 保存提取出的内嵌/独立图片资产到磁盘
        let assets_dir = self.file_dir.join(&doc.kb_id).join(doc_id).join("assets");
        if !parsed.assets.is_empty() {
            let _ = tokio::fs::create_dir_all(&assets_dir).await;
        }
        let mut asset_records: Vec<KbDocumentAsset> = Vec::with_capacity(parsed.assets.len());
        let mut asset_captions: HashMap<i32, String> = HashMap::new();
        let now = Utc::now();

        let attr = UsageAttribution {
            user_id: id.user_id.clone(),
            username: id.username.clone(),
            session_id: format!("kb-ingest:{doc_id}"),
            project_id: base.id.clone(),
            thinking_level: String::new(),
        };

        let should_run_vlm = !base.vlm_model_id.is_empty()
            && (base.config.vlm_enabled || parsed.is_standalone_image);

        for a in &parsed.assets {
            if cancel.is_cancelled() {
                self.mark_cancelled(doc_id).await;
                return Ok(());
            }
            let ext = mime_to_ext(&a.mime_type);
            let asset_path = assets_dir.join(format!("asset_{}.{ext}", a.asset_index));
            tokio::fs::write(&asset_path, &a.bytes)
                .await
                .map_err(|e| format!("保存文档图片资产失败: {e}"))?;

            let mut vlm_caption = String::new();
            if should_run_vlm {
                let _ = self
                    .store
                    .update_document_status(
                        doc_id,
                        "finalizing",
                        &format!("VLM 理解图片 #{}/{}", a.asset_index, parsed.assets.len()),
                        "",
                    )
                    .await;
                if let Ok(comp) = compress_image_bytes(&a.bytes, &a.mime_type) {
                    match self
                        .gateway
                        .complete_text(
                            &base.vlm_model_id,
                            "你是技术文档视觉解析专家。请用简明准确的中文描述图片中的核心信息、图表数据、架构流程或界面文字，便于知识检索，控制在 300 字以内。",
                            &format!("请解析文档「{}」中的第 {} 张图片：", doc.file_name, a.asset_index),
                            &[(comp.mime_type, comp.data_b64)],
                            512,
                            attr.clone(),
                        )
                        .await
                    {
                        Ok(cap) if !cap.trim().is_empty() => {
                            vlm_caption = cap.trim().to_string();
                            asset_captions.insert(a.asset_index, vlm_caption.clone());
                        }
                        Ok(_) => {}
                        Err(e) => {
                            tracing::warn!(doc_id, asset = a.asset_index, error = %e, "VLM 图片理解失败（降级跳过）");
                        }
                    }
                }
            }

            asset_records.push(KbDocumentAsset {
                id: Uuid::new_v4().to_string(),
                doc_id: doc_id.to_string(),
                kb_id: doc.kb_id.clone(),
                asset_index: a.asset_index,
                origin_part: a.origin_part.clone(),
                mime_type: a.mime_type.clone(),
                storage_path: asset_path.to_string_lossy().to_string(),
                width: a.width,
                height: a.height,
                vlm_caption,
                page_no: a.page_no,
                created_at: now,
            });
        }

        // 若是独立图片且生成了 VLM 描述，将描述拼入文档 Markdown 便于阅读和切分
        let mut final_markdown = parsed.markdown;
        if parsed.is_standalone_image {
            if let Some(cap) = asset_captions.get(&1) {
                final_markdown.push_str("\n## 图片内容描述\n\n");
                final_markdown.push_str(cap);
                final_markdown.push('\n');
            }
        }

        if cancel.is_cancelled() {
            self.mark_cancelled(doc_id).await;
            return Ok(());
        }

        let _ = self
            .store
            .update_document_status(doc_id, "finalizing", "正在执行结构化切分", "")
            .await;

        let mut chunks = chunk_markdown(
            doc_id,
            &base.id,
            &base.space_id,
            &final_markdown,
            &base.config,
            &asset_captions,
            &id.username,
        );
        if chunks.is_empty() {
            return Err("文档切分后未生成任何有效分块".to_string());
        }

        // 可选文档摘要
        let mut summary = String::new();
        if base.config.summary_enabled && !base.summary_model_id.is_empty() {
            let _ = self
                .store
                .update_document_status(doc_id, "finalizing", "正在生成文档摘要", "")
                .await;
            let sample: String = final_markdown.chars().take(6000).collect();
            if let Ok(sum_text) = self
                .gateway
                .complete_text(
                    &base.summary_model_id,
                    "请用简练的中文为该技术文档生成一段 120 字以内的摘要，突出主题、适用范围和关键结论。",
                    &format!("文档名：{}\n\n正文节选：\n{sample}", doc.file_name),
                    &[],
                    300,
                    attr.clone(),
                )
                .await
            {
                summary = sum_text.trim().to_string();
            }
        }

        if cancel.is_cancelled() {
            self.mark_cancelled(doc_id).await;
            return Ok(());
        }

        // 批量向量化（仅对可检索的 child / flat 分块生成向量；若知识库未绑定 Embedding 模型则走纯 BM25）
        let mut detected_dim: i32 = 0;
        if !base.embedding_model_id.is_empty() {
            let searchable_indices: Vec<usize> = chunks
                .iter()
                .enumerate()
                .filter(|(_, c)| c.chunk_kind != "parent")
                .map(|(i, _)| i)
                .collect();
            let texts: Vec<String> = searchable_indices
                .iter()
                .map(|&i| chunks[i].search_text.clone())
                .collect();
            if !texts.is_empty() {
                let _ = self
                    .store
                    .update_document_status(
                        doc_id,
                        "finalizing",
                        &format!("正在生成 {} 个分块的语义向量", texts.len()),
                        "",
                    )
                    .await;
                let (vectors, dim, _) = self
                    .gateway
                    .embed_texts(&base.embedding_model_id, &texts, attr)
                    .await?;
                detected_dim = dim as i32;
                for (slot, vec) in searchable_indices.into_iter().zip(vectors.into_iter()) {
                    chunks[slot].embedding_dim = vec.len() as i32;
                    chunks[slot].embedding = Some(vec);
                }
            }
        }

        if cancel.is_cancelled() {
            self.mark_cancelled(doc_id).await;
            return Ok(());
        }

        // 原子写入资产、分块、pgvector HNSW 索引与 Tantivy BM25
        self.store
            .replace_document_assets(doc_id, &asset_records)
            .await
            .map_err(|e| format!("保存图片资产记录失败: {e}"))?;
        self.store
            .replace_document_chunks(doc_id, &chunks)
            .await
            .map_err(|e| format!("保存分块与向量失败: {e}"))?;

        if detected_dim > 0 {
            if base.embedding_dim != detected_dim {
                let _ = self
                    .store
                    .update_base_embedding_dim(&base.id, detected_dim)
                    .await;
            }
            let _ = self
                .store
                .ensure_kb_vector_index(&base.id, detected_dim)
                .await;
        }

        self.bm25.replace_doc_chunks(doc_id, &chunks)?;

        let chunk_count = chunks.len() as i32;
        let image_count = asset_records.len() as i32;
        self.store
            .update_document_completed(doc_id, &final_markdown, &summary, chunk_count, image_count)
            .await
            .map_err(|e| format!("更新文档完成状态失败: {e}"))?;

        Ok(())
    }

    fn spawn_parse_job(self: &Arc<Self>, doc_id: String, id: RequestIdentity) {
        self.cancel_job(&doc_id);
        let token = CancellationToken::new();
        self.active_jobs.insert(doc_id.clone(), token.clone());

        let svc = Arc::clone(self);
        tokio::spawn(async move {
            let _permit = match svc.worker_sem.clone().acquire_owned().await {
                Ok(p) => p,
                Err(_) => return,
            };
            if token.is_cancelled() {
                svc.mark_cancelled(&doc_id).await;
                svc.active_jobs.remove(&doc_id);
                return;
            }
            if let Err(err) = svc.process_document_now(&doc_id, &id, token.clone()).await {
                if token.is_cancelled() {
                    svc.mark_cancelled(&doc_id).await;
                } else {
                    tracing::warn!(doc_id = %doc_id, error = %err, "知识库文档解析失败");
                    let _ = svc
                        .store
                        .update_document_status(&doc_id, "failed", "解析失败", &err)
                        .await;
                }
            }
            svc.active_jobs.remove(&doc_id);
        });
    }

    async fn mark_cancelled(&self, doc_id: &str) {
        let _ = self.store.delete_document_chunks(doc_id).await;
        let _ = self.bm25.delete_doc(doc_id);
        let _ = self
            .store
            .update_document_status(doc_id, "cancelled", "已停止解析", "")
            .await;
    }

    fn cancel_job(&self, doc_id: &str) {
        if let Some((_, tok)) = self.active_jobs.remove(doc_id) {
            tok.cancel();
        }
    }

    fn remove_document_files(&self, doc: &KbDocumentRecord) {
        let doc_dir = self.file_dir.join(&doc.kb_id).join(&doc.id);
        let _ = std::fs::remove_dir_all(&doc_dir);
    }

    pub async fn stop_documents(
        &self,
        id: &RequestIdentity,
        doc_ids: &[String],
    ) -> KbResult<usize> {
        let mut stopped = 0usize;
        for doc_id in doc_ids {
            let Ok(doc) = self.store.get_document(doc_id).await else {
                continue;
            };
            self.require_kb_role(id, &doc.kb_id, KbRole::Admin).await?;
            self.cancel_job(doc_id);
            if matches!(
                doc.parse_status.as_str(),
                "pending" | "processing" | "finalizing"
            ) {
                self.mark_cancelled(doc_id).await;
                stopped += 1;
            }
        }
        Ok(stopped)
    }

    pub async fn reparse_document(
        self: &Arc<Self>,
        id: &RequestIdentity,
        doc_id: &str,
    ) -> KbResult<KbDocumentRecord> {
        let doc = self
            .store
            .get_document(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Admin).await?;
        if doc.storage_path.is_empty() || !Path::new(&doc.storage_path).exists() {
            return Err(KbError::BadRequest("原始文件已不存在，无法重新解析，请重新上传".to_string()));
        }
        self.cancel_job(doc_id);
        self.store
            .update_document_status(doc_id, "pending", "排队等待重新解析", "")
            .await
            .map_err(KbError::from_store)?;
        self.spawn_parse_job(doc_id.to_string(), id.clone());
        self.store
            .get_document(doc_id)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn delete_document(&self, id: &RequestIdentity, doc_id: &str) -> KbResult<()> {
        let doc = self
            .store
            .get_document(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Admin).await?;
        self.cancel_job(doc_id);
        self.store
            .delete_document(doc_id)
            .await
            .map_err(KbError::from_store)?;
        let _ = self.bm25.delete_doc(doc_id);
        self.remove_document_files(&doc);
        Ok(())
    }

    pub async fn move_documents(
        self: &Arc<Self>,
        id: &RequestIdentity,
        doc_ids: &[String],
        target_kb_id: &str,
    ) -> KbResult<(usize, bool)> {
        let (target_base, _) = self.require_kb_role(id, target_kb_id, KbRole::Admin).await?;
        let mut valid_ids: Vec<String> = Vec::new();
        let mut needs_reindex = false;
        for doc_id in doc_ids {
            let doc = self
                .store
                .get_document(doc_id)
                .await
                .map_err(KbError::from_store)?;
            let (src_base, _) = self.require_kb_role(id, &doc.kb_id, KbRole::Admin).await?;
            if src_base.id == target_base.id {
                continue;
            }
            if src_base.embedding_model_id != target_base.embedding_model_id {
                needs_reindex = true;
            }
            valid_ids.push(doc.id);
        }
        if valid_ids.is_empty() {
            return Ok((0, false));
        }

        let moved = self
            .store
            .move_documents(&valid_ids, &target_base.id, &target_base.space_id)
            .await
            .map_err(KbError::from_store)?;

        if needs_reindex {
            for doc_id in &valid_ids {
                let _ = self
                    .store
                    .update_document_status(doc_id, "pending", "跨库移动后重建索引", "")
                    .await;
                self.spawn_parse_job(doc_id.clone(), id.clone());
            }
        } else {
            // 同步更新 Tantivy 中的 kb_id / space_id
            for doc_id in &valid_ids {
                if let Ok(chunks) = self.store.list_document_chunks(doc_id).await {
                    let _ = self.bm25.replace_doc_chunks(doc_id, &chunks);
                }
            }
        }
        Ok((moved, needs_reindex))
    }

    // ---------------- Preview & Assets ----------------

    pub async fn read_document_file(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
    ) -> KbResult<(KbDocumentRecord, Vec<u8>)> {
        let (doc, _) = self
            .store
            .get_document_meta(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        let bytes = tokio::fs::read(&doc.storage_path)
            .await
            .map_err(|e| KbError::NotFound(format!("原文件读取失败: {e}")))?;
        Ok((doc, bytes))
    }

    /// 打开文档原始文件句柄供流式/Range 传输（不将大文件一次性读入内存）。
    pub async fn open_document_file(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
    ) -> KbResult<(KbDocumentRecord, tokio::fs::File, u64)> {
        let (doc, _) = self
            .store
            .get_document_meta(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        let file = tokio::fs::File::open(&doc.storage_path)
            .await
            .map_err(|e| KbError::NotFound(format!("原文件打开失败: {e}")))?;
        let meta = file
            .metadata()
            .await
            .map_err(|e| KbError::NotFound(format!("读取文件元数据失败: {e}")))?;
        Ok((doc, file, meta.len()))
    }

    /// 分段读取文档原文（`kind="raw"`）或解析后 Markdown（`kind="markdown"`），避免大文件一次传输渲染导致卡顿。
    /// 当 `align_start` 为 true 且 `offset > 0`（用于大文档中部证据/锚点跳窗）时，自动向前对齐至最近的段落空行边界。
    pub async fn read_document_content_slice(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
        kind: &str,
        offset: usize,
        limit: usize,
        align_start: bool,
    ) -> KbResult<KbContentSlice> {
        let (doc, _) = self
            .store
            .get_document_meta(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        let capped_limit = limit.clamp(4 * 1024, 512 * 1024);

        if kind == "markdown" {
            let mut eff_offset = offset;
            let mut req_limit = capped_limit;
            // 跳窗模式向前多读最多 1024 字符寻找段落换行起点，避免截断 Markdown 标题/代码块/表格开头
            let mut lead_skip = 0usize;
            if align_start && eff_offset > 0 {
                let back = eff_offset.min(1024);
                eff_offset -= back;
                lead_skip = back;
                req_limit = (capped_limit + back).min(512 * 1024);
            }
            let (mut text, total_i64) = self
                .store
                .get_document_markdown_slice(doc_id, eff_offset as i64, req_limit as i64)
                .await
                .map_err(KbError::from_store)?;
            let total = total_i64.max(0) as usize;
            let mut actual_offset = eff_offset;
            if align_start && lead_skip > 0 && eff_offset > 0 {
                // 在前导窗口内找最近的空行或换行，尽量让实际起点落在段落边界
                let lead_byte = text
                    .char_indices()
                    .nth(lead_skip)
                    .map(|(b, _)| b)
                    .unwrap_or(text.len());
                let lead_str = &text[..lead_byte];
                if let Some(pos) = lead_str.rfind("\n\n").map(|p| p + 2).or_else(|| lead_str.rfind('\n').map(|p| p + 1)) {
                    let drop_chars = text[..pos].chars().count();
                    actual_offset += drop_chars;
                    text = text[pos..].to_string();
                }
            }
            let raw_chars = text.chars().count();
            let mut next_offset = (actual_offset + raw_chars).min(total);
            // 若后续仍有内容，尽量回退到最近段落空行/换行处截断，保证 Markdown 语法块完整
            if next_offset < total && raw_chars > 1024 {
                if let Some(pos) = text.rfind("\n\n").or_else(|| text.rfind('\n')) {
                    if pos > text.len() / 2 {
                        let kept = &text[..=pos];
                        let kept_chars = kept.chars().count();
                        next_offset = (actual_offset + kept_chars).min(total);
                        text = kept.to_string();
                    }
                }
            }
            return Ok(KbContentSlice {
                kind: "markdown".to_string(),
                text,
                offset: actual_offset,
                next_offset,
                total,
                has_more: next_offset < total,
                unit: "chars".to_string(),
            });
        }

        // kind == "raw": 直接 seek 原始磁盘文件读取指定字节窗口，零整文件内存占用
        let mut file = tokio::fs::File::open(&doc.storage_path)
            .await
            .map_err(|e| KbError::NotFound(format!("原文件读取失败: {e}")))?;
        let total = file
            .metadata()
            .await
            .map_err(|e| KbError::NotFound(format!("读取文件元数据失败: {e}")))?
            .len() as usize;
        if offset >= total {
            return Ok(KbContentSlice {
                kind: "raw".to_string(),
                text: String::new(),
                offset: total,
                next_offset: total,
                total,
                has_more: false,
                unit: "bytes".to_string(),
            });
        }

        file.seek(SeekFrom::Start(offset as u64))
            .await
            .map_err(|e| KbError::Internal(format!("文件定位失败: {e}")))?;
        let to_read = (total - offset).min(capped_limit);
        let mut buf = vec![0u8; to_read];
        let mut read_n = 0usize;
        while read_n < to_read {
            let n = file
                .read(&mut buf[read_n..])
                .await
                .map_err(|e| KbError::Internal(format!("文件读取失败: {e}")))?;
            if n == 0 {
                break;
            }
            read_n += n;
        }
        buf.truncate(read_n);
        let has_more_raw = offset + buf.len() < total;

        // 校验 UTF-8 截断边界，若后续还有数据则回退到完整字符/换行边界，避免切裂多字节中文字符
        let (text, consumed) = match std::str::from_utf8(&buf) {
            Ok(valid) => {
                if has_more_raw && valid.len() > 2048 {
                    if let Some(nl) = valid.rfind('\n') {
                        if nl > valid.len() / 2 {
                            (valid[..=nl].to_string(), nl + 1)
                        } else {
                            (valid.to_string(), buf.len())
                        }
                    } else {
                        (valid.to_string(), buf.len())
                    }
                } else {
                    (valid.to_string(), buf.len())
                }
            }
            Err(err) => {
                // 若尾部只是被截断的不完整 UTF-8 序列，截断到 valid_up_to
                let valid_up_to = err.valid_up_to();
                if err.error_len().is_none() && valid_up_to > 0 {
                    let valid = std::str::from_utf8(&buf[..valid_up_to]).unwrap_or_default();
                    if has_more_raw && valid.len() > 2048 {
                        if let Some(nl) = valid.rfind('\n') {
                            if nl > valid.len() / 2 {
                                (valid[..=nl].to_string(), nl + 1)
                            } else {
                                (valid.to_string(), valid_up_to)
                            }
                        } else {
                            (valid.to_string(), valid_up_to)
                        }
                    } else {
                        (valid.to_string(), valid_up_to)
                    }
                } else {
                    // 非 UTF-8（如 GBK/GB18030）回退按 GB18030 解码
                    let (decoded, _, _) = encoding_rs::GB18030.decode(&buf);
                    (decoded.into_owned(), buf.len())
                }
            }
        };

        let next_offset = (offset + consumed).min(total);
        Ok(KbContentSlice {
            kind: "raw".to_string(),
            text: text.replace("\r\n", "\n"),
            offset,
            next_offset,
            total,
            has_more: next_offset < total,
            unit: "bytes".to_string(),
        })
    }

    /// 在大文档中定位目标锚点 / 分块 / 引用正文，返回字符偏移量供前端正文窗口精准跳窗与高亮。
    /// 优先级：1. `chunk_index` 查 `kb_chunks.char_start`（索引秒查，兼容历史旧会话）
    ///        2. `anchor` 查 HTML `id`/`name` 或 Markdown 标题
    ///        3. `quote` 查正文首段特征文本
    pub async fn locate_document_anchor(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
        anchor: Option<&str>,
        quote: Option<&str>,
        chunk_index: Option<i32>,
    ) -> KbResult<Option<usize>> {
        let (doc_meta, _) = self
            .store
            .get_document_meta(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc_meta.kb_id, KbRole::Viewer).await?;

        // 1. 若提供了 chunk_index，优先直接从分块表 O(1) 获取 char_start（无需扫描数 MB 正文）
        if let Some(cidx) = chunk_index.filter(|&n| n > 0) {
            if let Ok(Some(pos)) = self.store.find_chunk_position(doc_id, cidx).await {
                if let Ok((items, _)) = self
                    .store
                    .list_document_chunks_page(doc_id, "", pos, 1)
                    .await
                {
                    if let Some(ch) = items.into_iter().find(|c| c.chunk_index == cidx) {
                        if ch.char_start >= 0 {
                            return Ok(Some(ch.char_start as usize));
                        }
                    }
                }
            }
        }

        let clean_anchor = anchor.map(str::trim).filter(|s| !s.is_empty());
        let clean_quote = quote.map(str::trim).filter(|s| !s.is_empty());
        if clean_anchor.is_none() && clean_quote.is_none() {
            return Ok(None);
        }

        let doc = self
            .store
            .get_document(doc_id)
            .await
            .map_err(KbError::from_store)?;
        if doc.parsed_markdown.is_empty() {
            return Ok(None);
        }

        if let Some(q) = clean_quote {
            if let Some(off) = find_markdown_quote_offset(&doc.parsed_markdown, q) {
                return Ok(Some(off));
            }
        }
        if let Some(a) = clean_anchor {
            if let Some(off) = find_markdown_anchor_offset(&doc.parsed_markdown, a) {
                return Ok(Some(off));
            }
        }
        Ok(None)
    }

    pub async fn read_document_sheets(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
    ) -> KbResult<Vec<SpreadsheetSheet>> {
        let (doc, bytes) = self.read_document_file(id, doc_id).await?;
        let ext = doc.file_ext.clone();
        tokio::task::spawn_blocking(move || extract_spreadsheet_sheets(&ext, &bytes))
            .await
            .map_err(|e| KbError::Internal(format!("解析电子表格工作线程异常: {e}")))?
            .map_err(KbError::BadRequest)
    }

    pub async fn read_document_asset(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
        asset_index: i32,
    ) -> KbResult<(KbDocumentAsset, Vec<u8>)> {
        let (doc, _) = self
            .store
            .get_document_meta(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        let asset = self
            .store
            .get_document_asset_by_index(doc_id, asset_index)
            .await
            .map_err(KbError::from_store)?;
        let bytes = tokio::fs::read(&asset.storage_path)
            .await
            .map_err(|e| KbError::NotFound(format!("读取图片资产失败: {e}")))?;
        Ok((asset, bytes))
    }

    // ---------------- Chunks & Online Revisions ----------------

    pub async fn list_document_chunks(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
    ) -> KbResult<Vec<KbChunkRecord>> {
        let (doc, _) = self
            .store
            .get_document_meta(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        self.store
            .list_document_chunks(doc_id)
            .await
            .map_err(KbError::from_store)
    }

    /// 分页查询文档分块（支持关键字过滤与 `around_chunk` 自动定位所在页）。
    pub async fn list_document_chunks_page(
        &self,
        id: &RequestIdentity,
        doc_id: &str,
        page: usize,
        page_size: usize,
        keyword: &str,
        around_chunk: Option<i32>,
    ) -> KbResult<KbChunkPage> {
        let (doc, _) = self
            .store
            .get_document_meta(doc_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &doc.kb_id, KbRole::Viewer).await?;
        let ps = page_size.clamp(1, 200);
        let mut effective_page = page.max(1);
        if keyword.trim().is_empty() {
            if let Some(target_idx) = around_chunk {
                if let Ok(Some(pos)) = self.store.find_chunk_position(doc_id, target_idx).await {
                    effective_page = (pos.max(0) as usize) / ps + 1;
                }
            }
        }
        let offset = ((effective_page - 1) * ps) as i64;
        let (items, total_i64) = self
            .store
            .list_document_chunks_page(doc_id, keyword, offset, ps as i64)
            .await
            .map_err(KbError::from_store)?;
        let total = total_i64.max(0) as usize;
        let has_more = (effective_page * ps) < total;
        Ok(KbChunkPage {
            items,
            total,
            page: effective_page,
            page_size: ps,
            has_more,
        })
    }

    pub async fn update_chunk(
        &self,
        id: &RequestIdentity,
        chunk_id: &str,
        input: UpdateChunkInput,
    ) -> KbResult<KbChunkRecord> {
        let existing = self
            .store
            .get_chunk(chunk_id)
            .await
            .map_err(KbError::from_store)?;
        let (base, _) = self
            .require_kb_role(id, &existing.kb_id, KbRole::Admin)
            .await?;
        let new_content = input.content.trim().to_string();
        if new_content.is_empty() {
            return Err(KbError::BadRequest("分块内容不能为空".to_string()));
        }

        // 先保存历史修订记录（保留修改前快照）
        let rev = KbChunkRevision {
            id: Uuid::new_v4().to_string(),
            chunk_id: existing.id.clone(),
            version: existing.version,
            content: existing.content.clone(),
            edited_by: id.user_id.clone(),
            edited_by_name: id.username.clone(),
            change_note: if input.change_note.trim().is_empty() {
                format!("修改前版本 v{}", existing.version)
            } else {
                input.change_note.trim().to_string()
            },
            created_at: Utc::now(),
        };
        self.store
            .add_chunk_revision(rev)
            .await
            .map_err(KbError::from_store)?;

        let assets = self
            .store
            .list_document_assets(&existing.doc_id)
            .await
            .unwrap_or_default();
        let captions: HashMap<i32, String> = assets
            .into_iter()
            .filter(|a| !a.vlm_caption.is_empty())
            .map(|a| (a.asset_index, a.vlm_caption))
            .collect();
        let new_search_text = build_search_text(
            &existing.heading_path,
            &new_content,
            &existing.asset_ids,
            &captions,
        );
        let new_tokens = estimate_token_count(&new_content);

        // 对非 parent 分块单条重算 Embedding
        let mut new_emb: Option<Vec<f32>> = None;
        if existing.chunk_kind != "parent" && !base.embedding_model_id.is_empty() {
            let attr = UsageAttribution {
                user_id: id.user_id.clone(),
                username: id.username.clone(),
                session_id: format!("kb-chunk-edit:{chunk_id}"),
                project_id: base.id.clone(),
                thinking_level: String::new(),
            };
            let (vecs, dim, _) = self
                .gateway
                .embed_texts(&base.embedding_model_id, &[new_search_text.clone()], attr)
                .await
                .map_err(|e| KbError::Internal(format!("重算分块向量失败: {e}")))?;
            if let Some(v) = vecs.into_iter().next() {
                new_emb = Some(v);
                if dim > 0 && base.embedding_dim != dim as i32 {
                    let _ = self
                        .store
                        .update_base_embedding_dim(&base.id, dim as i32)
                        .await;
                    let _ = self
                        .store
                        .ensure_kb_vector_index(&base.id, dim as i32)
                        .await;
                }
            }
        }

        let updated = self
            .store
            .update_chunk_content(
                chunk_id,
                &new_content,
                &new_search_text,
                new_tokens,
                new_emb,
                &id.username,
            )
            .await
            .map_err(KbError::from_store)?;
        let _ = self.bm25.upsert_single_chunk(&updated);
        Ok(updated)
    }

    pub async fn set_chunk_enabled(
        &self,
        id: &RequestIdentity,
        chunk_id: &str,
        is_enabled: bool,
    ) -> KbResult<KbChunkRecord> {
        let existing = self
            .store
            .get_chunk(chunk_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &existing.kb_id, KbRole::Admin)
            .await?;
        let updated = self
            .store
            .set_chunk_enabled(chunk_id, is_enabled)
            .await
            .map_err(KbError::from_store)?;
        let _ = self.bm25.upsert_single_chunk(&updated);
        Ok(updated)
    }

    pub async fn list_chunk_revisions(
        &self,
        id: &RequestIdentity,
        chunk_id: &str,
    ) -> KbResult<Vec<KbChunkRevision>> {
        let existing = self
            .store
            .get_chunk(chunk_id)
            .await
            .map_err(KbError::from_store)?;
        self.require_kb_role(id, &existing.kb_id, KbRole::Viewer)
            .await?;
        self.store
            .list_chunk_revisions(chunk_id)
            .await
            .map_err(KbError::from_store)
    }

    pub async fn revert_chunk(
        &self,
        id: &RequestIdentity,
        chunk_id: &str,
        revision_id: &str,
    ) -> KbResult<KbChunkRecord> {
        let rev = self
            .store
            .get_chunk_revision(revision_id)
            .await
            .map_err(KbError::from_store)?;
        if rev.chunk_id != chunk_id {
            return Err(KbError::BadRequest("修订记录不属于该分块".to_string()));
        }
        self.update_chunk(
            id,
            chunk_id,
            UpdateChunkInput {
                content: rev.content,
                change_note: format!("回滚至历史版本 v{}", rev.version),
            },
        )
        .await
    }

    // ---------------- Hybrid Search + RRF + Rerank + Evidence Handles ----------------

    pub async fn search(
        &self,
        id: &RequestIdentity,
        req: KbSearchRequest,
    ) -> KbResult<KbSearchResponse> {
        let query = req.query.trim();
        if query.is_empty() {
            return Err(KbError::BadRequest("检索词不能为空".to_string()));
        }

        let settings = self.store.get_settings().await.map_err(KbError::from_store)?;
        let visible_bases = self.list_bases(id, None).await?;
        if visible_bases.is_empty() {
            return Ok(KbSearchResponse {
                query: query.to_string(),
                mode_used: "keyword".to_string(),
                degraded_reason: "当前用户暂无任何可见知识库".to_string(),
                rerank_used: false,
                total_candidates: 0,
                hits: Vec::new(),
            });
        }

        // 1. 严格权限与请求范围取交集
        let space_filter: HashSet<&str> = req
            .space_ids
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        let kb_filter: HashSet<&str> = req
            .kb_ids
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        let doc_filter: Vec<String> = req
            .doc_ids
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let scoped_bases: Vec<KbBaseView> = visible_bases
            .into_iter()
            .filter(|b| {
                let space_ok =
                    space_filter.is_empty() || space_filter.contains(b.base.space_id.as_str());
                let kb_ok = kb_filter.is_empty() || kb_filter.contains(b.base.id.as_str());
                // 若同时传入了 space_ids 和 kb_ids，则合并作为白名单范围（用户可能 @选了空间A + 另一个空间的库B）
                if !space_filter.is_empty() && !kb_filter.is_empty() {
                    space_filter.contains(b.base.space_id.as_str())
                        || kb_filter.contains(b.base.id.as_str())
                } else {
                    space_ok && kb_ok
                }
            })
            .collect();

        if scoped_bases.is_empty() {
            return Ok(KbSearchResponse {
                query: query.to_string(),
                mode_used: "keyword".to_string(),
                degraded_reason: "指定检索范围内没有授权可访问的知识库".to_string(),
                rerank_used: false,
                total_candidates: 0,
                hits: Vec::new(),
            });
        }

        // 读取单空间覆写配置（若检索范围仅落在单个空间内）
        let distinct_spaces: HashSet<&str> = scoped_bases
            .iter()
            .map(|b| b.base.space_id.as_str())
            .collect();
        let space_override = if distinct_spaces.len() == 1 {
            let sid = *distinct_spaces.iter().next().unwrap();
            self.store
                .get_space(sid)
                .await
                .ok()
                .map(|s| s.retrieval_config)
        } else {
            None
        };

        let def_cfg = &settings.default_config;
        let requested_mode = {
            let m = req.mode.trim().to_ascii_lowercase();
            if !m.is_empty() {
                m
            } else if let Some(ref ov) = space_override {
                if !ov.default_mode.trim().is_empty() {
                    ov.default_mode.trim().to_ascii_lowercase()
                } else {
                    "hybrid".to_string()
                }
            } else {
                "hybrid".to_string()
            }
        };
        let top_k = req
            .top_k
            .or_else(|| space_override.as_ref().and_then(|o| o.top_k))
            .unwrap_or(def_cfg.rerank_top_k)
            .clamp(1, 30);
        let rerank_threshold = req
            .rerank_threshold
            .or_else(|| space_override.as_ref().and_then(|o| o.rerank_threshold))
            .unwrap_or(def_cfg.rerank_threshold)
            .clamp(0.0, 1.0);
        let rerank_model_id = space_override
            .as_ref()
            .map(|o| o.rerank_model_id.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| settings.rerank_model_id.clone());

        let all_kb_ids: Vec<String> = scoped_bases.iter().map(|b| b.base.id.clone()).collect();
        let base_map: HashMap<String, &KbBaseView> = scoped_bases
            .iter()
            .map(|b| (b.base.id.clone(), b))
            .collect();

        // 2. 语义路（pgvector，按各 KB 绑定的 embedding_model_id 分组向量化）
        let mut degraded_reason = String::new();
        let mut semantic_ranks: HashMap<String, (usize, f64)> = HashMap::new();
        let mut chunk_cache: HashMap<String, KbChunkRecord> = HashMap::new();

        let want_semantic = requested_mode == "hybrid" || requested_mode == "semantic";
        let want_keyword = requested_mode == "hybrid" || requested_mode == "keyword";

        if want_semantic {
            let mut by_emb_model: HashMap<String, Vec<String>> = HashMap::new();
            for b in &scoped_bases {
                if !b.base.embedding_model_id.trim().is_empty() && b.base.embedding_dim > 0 {
                    by_emb_model
                        .entry(b.base.embedding_model_id.clone())
                        .or_default()
                        .push(b.base.id.clone());
                }
            }

            if by_emb_model.is_empty() {
                degraded_reason = "目标知识库尚未绑定嵌入模型或未生成向量，已自动降级为关键词（BM25）检索".to_string();
            } else {
                let mut all_vec_hits: Vec<(KbChunkRecord, f64)> = Vec::new();
                for (emb_model, group_kbs) in by_emb_model {
                    let attr = UsageAttribution {
                        user_id: id.user_id.clone(),
                        username: id.username.clone(),
                        session_id: "kb-search".to_string(),
                        project_id: String::new(),
                        thinking_level: String::new(),
                    };
                    match self
                        .gateway
                        .embed_texts(&emb_model, &[query.to_string()], attr)
                        .await
                    {
                        Ok((vecs, _, _)) => {
                            if let Some(qvec) = vecs.into_iter().next() {
                                if let Ok(hits) = self
                                    .store
                                    .vector_search_chunks(
                                        &group_kbs,
                                        &doc_filter,
                                        &qvec,
                                        def_cfg.embedding_top_k,
                                    )
                                    .await
                                {
                                    for h in hits {
                                        all_vec_hits.push((h.chunk, h.score));
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!(model = %emb_model, error = %e, "查询向量化失败，降级 BM25");
                            degraded_reason = format!("语义向量化失败（{e}），已自动降级为 BM25 检索");
                        }
                    }
                }
                all_vec_hits.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                for (rank, (chunk, score)) in all_vec_hits.into_iter().enumerate() {
                    semantic_ranks.insert(chunk.id.clone(), (rank + 1, score));
                    chunk_cache.insert(chunk.id.clone(), chunk);
                }
            }
        }

        // 3. 关键词路（Tantivy 中文 BM25；若语义模式彻底降级也会兜底运行）
        let run_bm25 = want_keyword || (semantic_ranks.is_empty() && !degraded_reason.is_empty());
        let mut bm25_ranks: HashMap<String, (usize, f64)> = HashMap::new();
        if run_bm25 {
            match self
                .bm25
                .search(query, &all_kb_ids, &doc_filter, def_cfg.bm25_top_k)
            {
                Ok(hits) => {
                    let missing_ids: Vec<String> = hits
                        .iter()
                        .filter(|h| !chunk_cache.contains_key(&h.chunk_id))
                        .map(|h| h.chunk_id.clone())
                        .collect();
                    if !missing_ids.is_empty() {
                        if let Ok(loaded) = self.store.get_chunks_by_ids(&missing_ids).await {
                            for c in loaded {
                                if c.is_enabled {
                                    chunk_cache.insert(c.id.clone(), c);
                                }
                            }
                        }
                    }
                    for (rank, h) in hits.into_iter().enumerate() {
                        if chunk_cache.contains_key(&h.chunk_id) {
                            bm25_ranks.insert(h.chunk_id, (rank + 1, h.score));
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Tantivy BM25 检索异常");
                }
            }
        }

        let mode_used = if !semantic_ranks.is_empty() && !bm25_ranks.is_empty() {
            "hybrid".to_string()
        } else if !semantic_ranks.is_empty() {
            "semantic".to_string()
        } else {
            "keyword".to_string()
        };

        // 4. RRF 融合排序
        let rrf_k = def_cfg.rrf_k.max(1) as f64;
        let mut candidate_ids: Vec<String> = chunk_cache.keys().cloned().collect();
        let mut rrf_scores: HashMap<String, f64> = HashMap::with_capacity(candidate_ids.len());
        for cid in &candidate_ids {
            let mut s = 0.0f64;
            if let Some(&(rank, _)) = semantic_ranks.get(cid) {
                s += 1.0 / (rrf_k + rank as f64);
            }
            if let Some(&(rank, _)) = bm25_ranks.get(cid) {
                s += 1.0 / (rrf_k + rank as f64);
            }
            rrf_scores.insert(cid.clone(), s);
        }
        candidate_ids.sort_by(|a, b| {
            let sa = rrf_scores.get(a).copied().unwrap_or(0.0);
            let sb = rrf_scores.get(b).copied().unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        let total_candidates = candidate_ids.len();
        candidate_ids.truncate((top_k * 3).clamp(12, 40));

        // 5. 可选 ModelGateway Rerank 精排
        let use_rerank = req.use_rerank.unwrap_or(true) && !rerank_model_id.is_empty();
        let mut rerank_used = false;
        let mut rerank_scores: HashMap<String, f64> = HashMap::new();

        if use_rerank && candidate_ids.len() > 1 {
            let doc_texts: Vec<String> = candidate_ids
                .iter()
                .map(|cid| {
                    chunk_cache
                        .get(cid)
                        .map(|c| {
                            if c.search_text.is_empty() {
                                c.content.clone()
                            } else {
                                c.search_text.clone()
                            }
                        })
                        .unwrap_or_default()
                })
                .collect();
            let attr = UsageAttribution {
                user_id: id.user_id.clone(),
                username: id.username.clone(),
                session_id: "kb-rerank".to_string(),
                project_id: String::new(),
                thinking_level: String::new(),
            };
            match self
                .gateway
                .rerank_documents(&rerank_model_id, query, &doc_texts, top_k, attr)
                .await
            {
                Ok(ranked) if !ranked.is_empty() => {
                    rerank_used = true;
                    let mut next_order = Vec::new();
                    for (idx, score) in ranked {
                        if score < rerank_threshold && !next_order.is_empty() {
                            continue;
                        }
                        if let Some(cid) = candidate_ids.get(idx) {
                            rerank_scores.insert(cid.clone(), score);
                            next_order.push(cid.clone());
                        }
                    }
                    if !next_order.is_empty() {
                        candidate_ids = next_order;
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(model = %rerank_model_id, error = %e, "Rerank 精排失败，回退 RRF 排序");
                }
            }
        }

        candidate_ids.truncate(top_k);

        // 6. 拉取父块上下文与文档元信息，构造稳定 `#evidence:REF`
        let parent_ids: Vec<String> = candidate_ids
            .iter()
            .filter_map(|cid| chunk_cache.get(cid).and_then(|c| c.parent_id.clone()))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let parent_map: HashMap<String, KbChunkRecord> = if !parent_ids.is_empty() {
            self.store
                .get_chunks_by_ids(&parent_ids)
                .await
                .unwrap_or_default()
                .into_iter()
                .map(|c| (c.id.clone(), c))
                .collect()
        } else {
            HashMap::new()
        };

        let mut doc_map: HashMap<String, KbDocumentRecord> = HashMap::new();
        for cid in &candidate_ids {
            if let Some(c) = chunk_cache.get(cid) {
                if !doc_map.contains_key(&c.doc_id) {
                    if let Ok(d) = self.store.get_document(&c.doc_id).await {
                        doc_map.insert(d.id.clone(), d);
                    }
                }
            }
        }

        let mut hits: Vec<KbEvidenceItem> = Vec::with_capacity(candidate_ids.len());
        for cid in candidate_ids {
            let Some(chunk) = chunk_cache.get(&cid) else {
                continue;
            };
            let Some(doc) = doc_map.get(&chunk.doc_id) else {
                continue;
            };
            let (space_name, kb_name) = base_map
                .get(&chunk.kb_id)
                .map(|b| (b.space_name.clone(), b.base.name.clone()))
                .unwrap_or_default();
            let parent_content = chunk
                .parent_id
                .as_ref()
                .and_then(|pid| parent_map.get(pid))
                .map(|p| p.content.clone())
                .unwrap_or_default();

            let rr_score = rerank_scores.get(&cid).copied();
            let sem_score = semantic_ranks.get(&cid).map(|(_, s)| *s);
            let kw_score = bm25_ranks.get(&cid).map(|(_, s)| *s);
            let final_score = rr_score
                .or_else(|| rrf_scores.get(&cid).copied())
                .unwrap_or(0.0);

            hits.push(KbEvidenceItem {
                ref_id: make_evidence_ref(&doc.id, chunk.chunk_index),
                doc_id: doc.id.clone(),
                kb_id: chunk.kb_id.clone(),
                space_id: chunk.space_id.clone(),
                space_name,
                kb_name,
                file_name: doc.file_name.clone(),
                relative_path: doc.relative_path.clone(),
                chunk_id: chunk.id.clone(),
                chunk_index: chunk.chunk_index,
                heading_path: chunk.heading_path.clone(),
                page_no: chunk.page_no,
                char_start: chunk.char_start,
                char_end: chunk.char_end,
                score: final_score,
                semantic_score: sem_score,
                bm25_score: kw_score,
                rerank_score: rr_score,
                snippet: chunk.content.clone(),
                parent_content,
                asset_ids: chunk.asset_ids.clone(),
            });
        }

        Ok(KbSearchResponse {
            query: query.to_string(),
            mode_used,
            degraded_reason,
            rerank_used,
            total_candidates,
            hits,
        })
    }
}

fn normalize_members(inputs: Vec<KbMemberInput>) -> Vec<KbMemberRecord> {
    let now = Utc::now();
    let mut dedup: HashMap<String, KbMemberRecord> = HashMap::new();
    for item in inputs {
        let uid = item.user_id.trim().to_string();
        if uid.is_empty() {
            continue;
        }
        let username = if item.username.trim().is_empty() {
            uid.clone()
        } else {
            item.username.trim().to_string()
        };
        let display_name = if item.display_name.trim().is_empty() {
            username.clone()
        } else {
            item.display_name.trim().to_string()
        };
        let role = KbRole::parse(&item.role);
        dedup
            .entry(uid.clone())
            .and_modify(|e| {
                if role > e.role {
                    e.role = role;
                }
            })
            .or_insert(KbMemberRecord {
                user_id: uid,
                username,
                display_name,
                role,
                created_at: now,
                updated_at: now,
            });
    }
    let mut list: Vec<KbMemberRecord> = dedup.into_values().collect();
    list.sort_by(|a, b| b.role.cmp(&a.role).then_with(|| a.username.cmp(&b.username)));
    list
}

fn heading_slug(text: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in text.trim().chars() {
        let lower = ch.to_lowercase();
        for c in lower {
            if c.is_alphanumeric() || c == '_' {
                out.push(c);
                prev_dash = false;
            } else if (c.is_whitespace() || c == '-') && !prev_dash && !out.is_empty() {
                out.push('-');
                prev_dash = true;
            }
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// 在 Markdown 正文中查找 HTML `id`/`name` 锚点或 ATX 标题匹配的字符偏移量。
fn find_markdown_anchor_offset(markdown: &str, anchor: &str) -> Option<usize> {
    let target = anchor.trim();
    if target.is_empty() {
        return None;
    }
    let patterns = [
        format!("id=\"{target}\""),
        format!("id='{target}'"),
        format!("name=\"{target}\""),
        format!("name='{target}'"),
        format!("id=\"user-content-{target}\""),
    ];
    for pat in &patterns {
        if let Some(byte_pos) = markdown.find(pat.as_str()) {
            return Some(markdown[..byte_pos].chars().count());
        }
    }
    // 尝试匹配 ATX 标题（支持原始标题与 GitHub slug）
    let target_lower = target.to_lowercase();
    let target_slug = heading_slug(target);
    let mut char_cursor = 0usize;
    let mut in_fence = false;
    for line in markdown.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            char_cursor += line.chars().count();
            continue;
        }
        if !in_fence && trimmed.starts_with('#') {
            let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
            if hashes >= 1 && hashes <= 6 {
                let rest = &trimmed[hashes..];
                if rest.starts_with(' ') || rest.starts_with('\t') {
                    let title = rest.trim().trim_end_matches('#').trim();
                    if title.to_lowercase() == target_lower
                        || (!target_slug.is_empty() && heading_slug(title) == target_slug)
                    {
                        return Some(char_cursor);
                    }
                }
            }
        }
        char_cursor += line.chars().count();
    }
    None
}

/// 在 Markdown 正文中按引用片段首段有效文本快速定位字符偏移。
fn find_markdown_quote_offset(markdown: &str, quote: &str) -> Option<usize> {
    let probe = quote
        .lines()
        .map(str::trim)
        .find(|l| l.chars().count() >= 6)
        .unwrap_or_else(|| quote.trim());
    if probe.is_empty() {
        return None;
    }
    let short: String = probe.chars().take(64).collect();
    if let Some(byte_pos) = markdown.find(&short) {
        return Some(markdown[..byte_pos].chars().count());
    }
    let shorter: String = probe.chars().take(24).collect();
    if shorter.chars().count() >= 6 {
        if let Some(byte_pos) = markdown.find(&shorter) {
            return Some(markdown[..byte_pos].chars().count());
        }
    }
    None
}

fn mime_to_ext(mime: &str) -> &'static str {
    match mime.trim().to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/bmp" => "bmp",
        "image/svg+xml" => "svg",
        _ => "png",
    }
}
