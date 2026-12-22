//! 知识库核心领域模型、默认参数、路径安全与权限级别判定。

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// 知识空间 / 知识库两级成员角色（空间角色自动向下继承，取空间与库级最大值）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KbRole {
    Viewer = 1,
    Admin = 2,
}

impl KbRole {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "admin" | "owner" | "manager" => Self::Admin,
            _ => Self::Viewer,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Admin => "admin",
            Self::Viewer => "viewer",
        }
    }

    pub fn is_admin(&self) -> bool {
        matches!(self, Self::Admin)
    }
}

pub fn max_role(a: Option<KbRole>, b: Option<KbRole>) -> Option<KbRole> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x >= y { x } else { y }),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// 平台级知识库默认分块与检索参数（存入 `ai.kb_platform_settings.default_config`）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbDefaultConfig {
    /// 分块策略：`auto`（自动）| `heading`（按标题切分）| `heuristic`（结构感知）| `legacy`（按长度切分）
    #[serde(default = "def_chunk_strategy")]
    pub chunk_strategy: String,
    /// 按标题切分时生效的最大标题层级（1~6，如 3 表示按 H1~H3 切分，H4~H6 保留在节内）
    #[serde(default = "def_heading_max_level")]
    pub heading_max_level: usize,
    /// 自定义分隔符（按优先级从高到低排列；为空时使用默认顺序）
    #[serde(default = "def_separators")]
    pub separators: Vec<String>,
    #[serde(default = "def_chunk_size")]
    pub chunk_size: usize,
    #[serde(default = "def_chunk_overlap")]
    pub chunk_overlap: usize,
    #[serde(default = "def_true")]
    pub parent_child_enabled: bool,
    #[serde(default = "def_parent_chunk_size")]
    pub parent_chunk_size: usize,
    #[serde(default = "def_top_k_20")]
    pub embedding_top_k: usize,
    #[serde(default = "def_top_k_20")]
    pub bm25_top_k: usize,
    #[serde(default = "def_rerank_top_k")]
    pub rerank_top_k: usize,
    #[serde(default = "def_rerank_threshold")]
    pub rerank_threshold: f64,
    #[serde(default = "def_rrf_k")]
    pub rrf_k: usize,
    #[serde(default)]
    pub vlm_enabled: bool,
    #[serde(default)]
    pub summary_enabled: bool,
}

pub fn def_chunk_strategy() -> String {
    "auto".to_string()
}
pub fn def_heading_max_level() -> usize {
    6
}
pub fn def_separators() -> Vec<String> {
    vec![
        "\n\n".to_string(),
        "\n".to_string(),
        "。".to_string(),
        "！".to_string(),
        "？".to_string(),
        "；".to_string(),
        ".".to_string(),
        "!".to_string(),
        "?".to_string(),
        ";".to_string(),
    ]
}
pub fn normalize_chunk_strategy(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "heading" => "heading".to_string(),
        "heuristic" => "heuristic".to_string(),
        "legacy" => "legacy".to_string(),
        _ => "auto".to_string(),
    }
}
pub fn sanitize_separators(seps: &mut Vec<String>) {
    let mut seen = std::collections::HashSet::new();
    seps.retain(|s| !s.is_empty() && s.chars().count() <= 20 && seen.insert(s.clone()));
    if seps.len() > 20 {
        seps.truncate(20);
    }
}
fn def_chunk_size() -> usize {
    800
}
fn def_chunk_overlap() -> usize {
    120
}
fn def_true() -> bool {
    true
}
fn def_parent_chunk_size() -> usize {
    2400
}
fn def_top_k_20() -> usize {
    20
}
fn def_rerank_top_k() -> usize {
    8
}
fn def_rerank_threshold() -> f64 {
    0.25
}
fn def_rrf_k() -> usize {
    60
}

impl Default for KbDefaultConfig {
    fn default() -> Self {
        Self {
            chunk_strategy: def_chunk_strategy(),
            heading_max_level: def_heading_max_level(),
            separators: def_separators(),
            chunk_size: def_chunk_size(),
            chunk_overlap: def_chunk_overlap(),
            parent_child_enabled: true,
            parent_chunk_size: def_parent_chunk_size(),
            embedding_top_k: def_top_k_20(),
            bm25_top_k: def_top_k_20(),
            rerank_top_k: def_rerank_top_k(),
            rerank_threshold: def_rerank_threshold(),
            rrf_k: def_rrf_k(),
            vlm_enabled: false,
            summary_enabled: false,
        }
    }
}

impl KbDefaultConfig {
    pub fn sanitize(&mut self) {
        self.chunk_strategy = normalize_chunk_strategy(&self.chunk_strategy);
        self.heading_max_level = self.heading_max_level.clamp(1, 6);
        sanitize_separators(&mut self.separators);
        self.chunk_size = self.chunk_size.clamp(100, 10000);
        self.chunk_overlap = self.chunk_overlap.min(self.chunk_size / 2).min(5000);
        self.parent_chunk_size = self
            .parent_chunk_size
            .clamp(self.chunk_size.max(400), 12000);
        self.embedding_top_k = self.embedding_top_k.clamp(1, 100);
        self.bm25_top_k = self.bm25_top_k.clamp(1, 100);
        self.rerank_top_k = self.rerank_top_k.clamp(1, 50);
        self.rerank_threshold = self.rerank_threshold.clamp(0.0, 1.0);
        self.rrf_k = self.rrf_k.clamp(1, 200);
    }
}

/// 平台级知识库全局配置（只写不读 OCR Token）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbPlatformSettings {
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
    pub has_ocr_parser_token: bool,
    #[serde(skip_serializing, default)]
    pub ocr_parser_token_ciphertext: String,
    #[serde(skip_serializing, default)]
    pub ocr_parser_token_nonce: String,
    #[serde(default)]
    pub vlm_pdf_fallback_enabled: bool,
    pub updated_at: DateTime<Utc>,
}

impl Default for KbPlatformSettings {
    fn default() -> Self {
        Self {
            embedding_model_id: String::new(),
            rerank_model_id: String::new(),
            vlm_model_id: String::new(),
            summary_model_id: String::new(),
            chat_model_id: String::new(),
            default_config: KbDefaultConfig::default(),
            ocr_parser_url: String::new(),
            has_ocr_parser_token: false,
            ocr_parser_token_ciphertext: String::new(),
            ocr_parser_token_nonce: String::new(),
            vlm_pdf_fallback_enabled: false,
            updated_at: Utc::now(),
        }
    }
}

/// 空间级检索与提示词偏好覆写（纯本地即时生效，零远端 Agent 同步）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KbSpaceRetrievalConfig {
    #[serde(default)]
    pub default_mode: String, // "" | "hybrid" | "semantic" | "keyword"
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub rerank_threshold: Option<f64>,
    #[serde(default)]
    pub rerank_model_id: String,
    #[serde(default)]
    pub system_prompt_hint: String,
}

/// 知识空间记录。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbSpaceRecord {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub created_by: String,
    #[serde(default)]
    pub created_by_name: String,
    #[serde(default)]
    pub retrieval_config: KbSpaceRetrievalConfig,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbMemberRecord {
    pub user_id: String,
    #[serde(default)]
    pub username: String,
    #[serde(default)]
    pub display_name: String,
    pub role: KbRole,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KbMemberInput {
    pub user_id: String,
    #[serde(default)]
    pub username: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default = "def_viewer_str")]
    pub role: String,
}

fn def_viewer_str() -> String {
    "viewer".to_string()
}

/// 知识库级切分/增强配置。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbBaseConfig {
    /// 分块策略：`auto` | `heading`（按标题切分）| `heuristic`（结构感知）| `legacy`（按长度切分）
    #[serde(default = "def_chunk_strategy")]
    pub chunk_strategy: String,
    /// 按标题切分的最大标题层级（1~6，默认 6）
    #[serde(default = "def_heading_max_level")]
    pub heading_max_level: usize,
    /// 自定义分隔符顺序（空列表则使用默认顺序）
    #[serde(default = "def_separators")]
    pub separators: Vec<String>,
    #[serde(default = "def_chunk_size")]
    pub chunk_size: usize,
    #[serde(default = "def_chunk_overlap")]
    pub chunk_overlap: usize,
    #[serde(default = "def_true")]
    pub parent_child_enabled: bool,
    #[serde(default = "def_parent_chunk_size")]
    pub parent_chunk_size: usize,
    #[serde(default)]
    pub vlm_enabled: bool,
    #[serde(default)]
    pub summary_enabled: bool,
}

impl Default for KbBaseConfig {
    fn default() -> Self {
        Self {
            chunk_strategy: def_chunk_strategy(),
            heading_max_level: def_heading_max_level(),
            separators: def_separators(),
            chunk_size: def_chunk_size(),
            chunk_overlap: def_chunk_overlap(),
            parent_child_enabled: true,
            parent_chunk_size: def_parent_chunk_size(),
            vlm_enabled: false,
            summary_enabled: false,
        }
    }
}

impl KbBaseConfig {
    pub fn from_platform_default(d: &KbDefaultConfig) -> Self {
        Self {
            chunk_strategy: d.chunk_strategy.clone(),
            heading_max_level: d.heading_max_level,
            separators: d.separators.clone(),
            chunk_size: d.chunk_size,
            chunk_overlap: d.chunk_overlap,
            parent_child_enabled: d.parent_child_enabled,
            parent_chunk_size: d.parent_chunk_size,
            vlm_enabled: d.vlm_enabled,
            summary_enabled: d.summary_enabled,
        }
    }

    pub fn sanitize(&mut self) {
        self.chunk_strategy = normalize_chunk_strategy(&self.chunk_strategy);
        self.heading_max_level = self.heading_max_level.clamp(1, 6);
        sanitize_separators(&mut self.separators);
        self.chunk_size = self.chunk_size.clamp(100, 10000);
        self.chunk_overlap = self.chunk_overlap.min(self.chunk_size / 2).min(5000);
        self.parent_chunk_size = self
            .parent_chunk_size
            .clamp(self.chunk_size.max(400), 12000);
    }

    /// 返回生效的分隔符优先级列表（未配置时退回默认列表）。
    pub fn effective_separators(&self) -> Vec<String> {
        if self.separators.is_empty() {
            def_separators()
        } else {
            self.separators.clone()
        }
    }
}

/// 知识库记录。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbBaseRecord {
    pub id: String,
    pub space_id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub embedding_model_id: String,
    #[serde(default)]
    pub embedding_dim: i32,
    #[serde(default)]
    pub vlm_model_id: String,
    #[serde(default)]
    pub summary_model_id: String,
    #[serde(default)]
    pub config: KbBaseConfig,
    #[serde(default)]
    pub created_by: String,
    #[serde(default)]
    pub created_by_name: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// 带统计与有效角色的空间视图。
#[derive(Debug, Clone, Serialize)]
pub struct KbSpaceView {
    #[serde(flatten)]
    pub space: KbSpaceRecord,
    pub effective_role: KbRole,
    pub base_count: i64,
    pub doc_count: i64,
    pub member_count: i64,
}

/// 带统计与有效角色的知识库视图。
#[derive(Debug, Clone, Serialize)]
pub struct KbBaseView {
    #[serde(flatten)]
    pub base: KbBaseRecord,
    pub space_name: String,
    pub effective_role: KbRole,
    pub doc_count: i64,
    pub chunk_count: i64,
    pub member_count: i64,
}

/// 知识库目录树节点（左侧导航 & `@` 范围选择器）。
#[derive(Debug, Clone, Serialize)]
pub struct KbTreeSpaceNode {
    pub id: String,
    pub name: String,
    pub description: String,
    pub effective_role: KbRole,
    pub bases: Vec<KbTreeBaseNode>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbTreeBaseNode {
    pub id: String,
    pub space_id: String,
    pub name: String,
    pub description: String,
    pub effective_role: KbRole,
    pub embedding_model_id: String,
    pub embedding_dim: i32,
    pub doc_count: i64,
    pub chunk_count: i64,
}

/// 文档记录。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbDocumentRecord {
    pub id: String,
    pub kb_id: String,
    pub file_name: String,
    #[serde(default)]
    pub relative_path: String,
    #[serde(default)]
    pub path_aliases: Vec<String>,
    #[serde(default)]
    pub file_ext: String,
    #[serde(default)]
    pub mime_type: String,
    #[serde(default)]
    pub file_size: i64,
    #[serde(default)]
    pub file_hash: String,
    #[serde(skip_serializing, default)]
    pub storage_path: String,
    #[serde(skip_serializing, default)]
    pub parsed_markdown: String,
    pub parse_status: String, // pending | processing | finalizing | completed | failed | cancelled
    #[serde(default)]
    pub parse_stage: String,
    #[serde(default)]
    pub error_message: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub chunk_count: i32,
    #[serde(default)]
    pub image_count: i32,
    #[serde(default)]
    pub uploaded_by: String,
    #[serde(default)]
    pub uploaded_by_name: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// 文档内嵌/独立图片资产。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbDocumentAsset {
    pub id: String,
    pub doc_id: String,
    pub kb_id: String,
    pub asset_index: i32,
    #[serde(default)]
    pub origin_part: String,
    pub mime_type: String,
    #[serde(skip_serializing, default)]
    pub storage_path: String,
    #[serde(default)]
    pub width: i32,
    #[serde(default)]
    pub height: i32,
    #[serde(default)]
    pub vlm_caption: String,
    #[serde(default)]
    pub page_no: Option<i32>,
    pub created_at: DateTime<Utc>,
}

/// 分块记录（含父块 / 子块 / 扁平块）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbChunkRecord {
    pub id: String,
    pub doc_id: String,
    pub kb_id: String,
    pub space_id: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    pub chunk_kind: String, // parent | child | flat
    pub chunk_index: i32,
    #[serde(default)]
    pub heading_path: String,
    #[serde(default)]
    pub page_no: Option<i32>,
    #[serde(default)]
    pub char_start: i32,
    #[serde(default)]
    pub char_end: i32,
    pub content: String,
    #[serde(skip_serializing, default)]
    pub search_text: String,
    #[serde(default)]
    pub asset_ids: Vec<i32>,
    #[serde(default)]
    pub token_count: i32,
    #[serde(default = "def_true")]
    pub is_enabled: bool,
    #[serde(skip_serializing, default)]
    pub embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub embedding_dim: i32,
    #[serde(default = "def_version")]
    pub version: i32,
    #[serde(default)]
    pub updated_by: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

fn def_version() -> i32 {
    1
}

/// 分块在线编辑修订记录。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbChunkRevision {
    pub id: String,
    pub chunk_id: String,
    pub version: i32,
    pub content: String,
    #[serde(default)]
    pub edited_by: String,
    #[serde(default)]
    pub edited_by_name: String,
    #[serde(default)]
    pub change_note: String,
    pub created_at: DateTime<Utc>,
}

/// 混合检索请求参数。
#[derive(Debug, Clone, Default, Deserialize)]
pub struct KbSearchRequest {
    pub query: String,
    #[serde(default)]
    pub mode: String, // "hybrid" | "semantic" | "keyword"
    #[serde(default)]
    pub space_ids: Vec<String>,
    #[serde(default)]
    pub kb_ids: Vec<String>,
    #[serde(default)]
    pub doc_ids: Vec<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub rerank_threshold: Option<f64>,
    #[serde(default)]
    pub use_rerank: Option<bool>,
}

/// 结构化证据句柄（写入 `knowledge_search` ToolResult.details.evidences 供前端点击原文定位）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbEvidenceItem {
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub doc_id: String,
    pub kb_id: String,
    pub space_id: String,
    pub space_name: String,
    pub kb_name: String,
    pub file_name: String,
    pub relative_path: String,
    pub chunk_id: String,
    pub chunk_index: i32,
    pub heading_path: String,
    pub page_no: Option<i32>,
    #[serde(default)]
    pub char_start: i32,
    #[serde(default)]
    pub char_end: i32,
    pub score: f64,
    pub semantic_score: Option<f64>,
    pub bm25_score: Option<f64>,
    pub rerank_score: Option<f64>,
    pub snippet: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub parent_content: String,
    #[serde(default)]
    pub asset_ids: Vec<i32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbSearchResponse {
    pub query: String,
    pub mode_used: String,
    pub degraded_reason: String,
    pub rerank_used: bool,
    pub total_candidates: usize,
    pub hits: Vec<KbEvidenceItem>,
}

/// 知识库文档分页与目录过滤参数。
#[derive(Debug, Clone, Default)]
pub struct KbDocumentQuery {
    pub page: Option<usize>,
    pub page_size: Option<usize>,
    pub q: String,
    pub status: String,
    /// `None` 表示不限目录（平铺）；`Some("")` 表示仅根目录；`Some("a/b")` 表示指定目录。
    pub folder: Option<String>,
    /// 与 `folder` 配合使用：`false` 仅返回该目录直接子文件，`true` 包含子孙目录。
    pub recursive: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbDocumentPage {
    pub items: Vec<KbDocumentRecord>,
    pub total: usize,
    pub kb_total: usize,
    pub active_count: usize,
    pub has_folders: bool,
    pub page: usize,
    pub page_size: usize,
    pub has_more: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbFolderNodeSummary {
    pub path: String,
    pub name: String,
    pub parent_path: String,
    pub direct_count: usize,
    pub file_count: usize,
    pub active_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbFolderSummary {
    pub kb_total: usize,
    pub root_count: usize,
    pub root_active_count: usize,
    pub active_count: usize,
    pub folders: Vec<KbFolderNodeSummary>,
}

/// 生成稳定证据句柄 ID（与 `[文件名](#evidence:REF)` 协议严格一致）。
pub fn make_evidence_ref(doc_id: &str, chunk_index: i32) -> String {
    format!("kb:{doc_id}:{chunk_index}")
}

/// 规范化并防御目录穿越的相对路径（统一 `/` 分隔，剔除 `.`、`..`、首尾斜杠、控制字符）。
pub fn sanitize_relative_path(raw: &str, fallback_file_name: &str) -> String {
    let replaced = raw.replace('\\', "/");
    let mut parts: Vec<String> = Vec::new();
    for seg in replaced.split('/') {
        let cleaned: String = seg
            .trim()
            .chars()
            .filter(|c| !c.is_control() && *c != ':' && *c != '*' && *c != '?' && *c != '"' && *c != '<' && *c != '>' && *c != '|')
            .collect();
        let t = cleaned.trim();
        if t.is_empty() || t == "." || t == ".." {
            continue;
        }
        parts.push(t.to_string());
    }
    if parts.is_empty() {
        sanitize_file_name(fallback_file_name)
    } else {
        parts.join("/")
    }
}

pub fn sanitize_file_name(raw: &str) -> String {
    let base = raw
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or("document")
        .trim()
        .to_string();
    let cleaned: String = base
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
        .take(200)
        .collect();
    if cleaned.trim().is_empty() {
        "document".to_string()
    } else {
        cleaned.trim().to_string()
    }
}

pub fn estimate_token_count(text: &str) -> i32 {
    let mut cjk = 0usize;
    let mut ascii_words = 0usize;
    let mut in_word = false;
    for ch in text.chars() {
        if ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ('\u{3400}'..='\u{4DBF}').contains(&ch) {
            cjk += 1;
            in_word = false;
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            if !in_word {
                ascii_words += 1;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    ((cjk as f64 * 1.2) + (ascii_words as f64 * 1.3)).ceil() as i32
}

pub fn guess_mime_from_ext(ext: &str) -> &'static str {
    match ext.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "doc" => "application/msword",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "xls" => "application/vnd.ms-excel",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "ppt" => "application/vnd.ms-powerpoint",
        "odt" => "application/vnd.oasis.opendocument.text",
        "ods" => "application/vnd.oasis.opendocument.spreadsheet",
        "odp" => "application/vnd.oasis.opendocument.presentation",
        "epub" => "application/epub+zip",
        "rtf" => "application/rtf",
        "csv" => "text/csv; charset=utf-8",
        "md" | "markdown" => "text/markdown; charset=utf-8",
        "html" | "htm" => "text/html; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "xml" => "application/xml; charset=utf-8",
        "yaml" | "yml" => "application/x-yaml; charset=utf-8",
        "txt" | "log" | "ini" | "toml" | "py" | "rs" | "ts" | "tsx" | "js" | "jsx" | "go" | "java"
        | "c" | "cpp" | "h" | "hpp" | "sh" | "ps1" | "sql" | "css" => "text/plain; charset=utf-8",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "svg" => "image/svg+xml",
        _ => "application/octet-stream",
    }
}
