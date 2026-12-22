//! 知识库 HTTP API 路由层（挂载在 `testx-ai` 上，经由 `NG/testx` `:18090` 反向代理对外提供服务）。

use axum::body::Body;
use axum::extract::{Multipart, Path, Query, State};
use axum::http::header::{self, HeaderMap, HeaderValue};
use axum::http::{Method, Response, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post, put};
use axum::{Extension, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::SeekFrom;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio_util::io::ReaderStream;

use crate::domain::RequestIdentity;
use crate::httpapi::AppState;
use crate::knowledge::domain::*;
use crate::knowledge::{
    CreateBaseInput, CreateSpaceInput, KbError, UpdateBaseInput, UpdateChunkInput,
    UpdateSettingsInput, UpdateSpaceInput,
};

type ApiResult<T> = Result<T, (StatusCode, Json<Value>)>;

fn map_kb_err(err: KbError) -> (StatusCode, Json<Value>) {
    let (code, msg) = match err {
        KbError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
        KbError::Forbidden(m) => (StatusCode::FORBIDDEN, m),
        KbError::NotFound(m) => (StatusCode::NOT_FOUND, m),
        KbError::Conflict(m) => (StatusCode::CONFLICT, m),
        KbError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m),
    };
    (code, Json(json!({ "ok": false, "detail": msg })))
}

pub fn knowledge_routes() -> Router<AppState> {
    Router::new()
        // --- 管理员知识库全局配置 ---
        .route(
            "/api/v1/ai/admin/knowledge/settings",
            get(admin_get_kb_settings).put(admin_save_kb_settings),
        )
        .route(
            "/api/v1/ai/admin/knowledge/ocr/test",
            post(admin_test_ocr),
        )
        // --- 目录树与检索 ---
        .route("/api/v1/knowledge/tree", get(kb_tree))
        .route("/api/v1/knowledge/search", post(kb_search))
        .route("/api/v1/knowledge/users", get(kb_search_users))
        // --- 知识空间 ---
        .route(
            "/api/v1/knowledge/spaces",
            get(kb_list_spaces).post(kb_create_space),
        )
        .route(
            "/api/v1/knowledge/spaces/{id}",
            put(kb_update_space).delete(kb_delete_space),
        )
        .route(
            "/api/v1/knowledge/spaces/{id}/members",
            get(kb_list_space_members).put(kb_update_space_members),
        )
        // --- 知识库 ---
        .route(
            "/api/v1/knowledge/bases",
            get(kb_list_bases).post(kb_create_base),
        )
        .route(
            "/api/v1/knowledge/bases/{id}",
            get(kb_get_base).put(kb_update_base).delete(kb_delete_base),
        )
        .route("/api/v1/knowledge/bases/{id}/move", post(kb_move_base))
        .route("/api/v1/knowledge/bases/{id}/rebuild", post(kb_rebuild_base))
        .route(
            "/api/v1/knowledge/bases/{id}/members",
            get(kb_list_base_members).put(kb_update_base_members),
        )
        // --- 文档上传与治理 ---
        .route(
            "/api/v1/knowledge/bases/{id}/documents",
            get(kb_list_documents).post(kb_upload_document),
        )
        .route(
            "/api/v1/knowledge/bases/{id}/documents/folders",
            get(kb_list_document_folders),
        )
        .route(
            "/api/v1/knowledge/bases/{id}/documents/ids",
            get(kb_list_document_ids),
        )
        .route("/api/v1/knowledge/documents/move", post(kb_move_documents))
        .route("/api/v1/knowledge/documents/stop", post(kb_stop_documents))
        .route(
            "/api/v1/knowledge/documents/{id}",
            get(kb_get_document).delete(kb_delete_document),
        )
        .route(
            "/api/v1/knowledge/documents/{id}/reparse",
            post(kb_reparse_document),
        )
        .route(
            "/api/v1/knowledge/documents/{id}/file",
            get(kb_get_document_file).head(kb_get_document_file),
        )
        .route(
            "/api/v1/knowledge/documents/{id}/content",
            get(kb_get_document_content),
        )
        .route(
            "/api/v1/knowledge/documents/{id}/locate-anchor",
            get(kb_locate_document_anchor),
        )
        .route(
            "/api/v1/knowledge/documents/{id}/sheet",
            get(kb_get_document_sheet),
        )
        .route(
            "/api/v1/knowledge/documents/{id}/assets/{index}",
            get(kb_get_document_asset),
        )
        // --- 分块与在线修订历史 ---
        .route(
            "/api/v1/knowledge/documents/{id}/chunks",
            get(kb_list_document_chunks),
        )
        .route(
            "/api/v1/knowledge/chunks/{id}",
            put(kb_update_chunk).patch(kb_toggle_chunk),
        )
        .route(
            "/api/v1/knowledge/chunks/{id}/revisions",
            get(kb_list_chunk_revisions),
        )
        .route(
            "/api/v1/knowledge/chunks/{id}/revert",
            post(kb_revert_chunk),
        )
}

// ---------------- Admin Settings ----------------

async fn admin_get_kb_settings(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let settings = state.knowledge.get_settings().await.map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "settings": settings })))
}

async fn admin_save_kb_settings(
    State(state): State<AppState>,
    Json(body): Json<UpdateSettingsInput>,
) -> ApiResult<Json<Value>> {
    let settings = state
        .knowledge
        .save_settings(body)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "settings": settings })))
}

#[derive(Debug, Deserialize)]
struct TestOcrBody {
    #[serde(default)]
    ocr_parser_url: Option<String>,
    #[serde(default)]
    ocr_parser_token: Option<String>,
}

async fn admin_test_ocr(
    State(state): State<AppState>,
    Json(body): Json<TestOcrBody>,
) -> ApiResult<Json<Value>> {
    let (status_code, message) = state
        .knowledge
        .test_ocr_connection(
            body.ocr_parser_url.as_deref(),
            body.ocr_parser_token.as_deref(),
        )
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({
        "ok": true,
        "status_code": status_code,
        "message": message
    })))
}

// ---------------- Tree / Search / Users ----------------

async fn kb_tree(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
) -> ApiResult<Json<Value>> {
    let items = state.knowledge.get_tree(&id).await.map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

async fn kb_search(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Json(body): Json<KbSearchRequest>,
) -> ApiResult<Json<Value>> {
    let res = state
        .knowledge
        .search(&id, body)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "result": res })))
}

#[derive(Debug, Deserialize)]
struct UserSearchQuery {
    #[serde(default)]
    keyword: String,
}

async fn kb_search_users(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Query(q): Query<UserSearchQuery>,
) -> ApiResult<Json<Value>> {
    match state
        .core_client
        .search_users(id.delegated_auth.as_deref(), &q.keyword)
        .await
    {
        Ok(val) => Ok(Json(val)),
        Err((code, msg)) => Err((
            StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(json!({ "ok": false, "detail": msg })),
        )),
    }
}

// ---------------- Spaces ----------------

async fn kb_list_spaces(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
) -> ApiResult<Json<Value>> {
    let items = state.knowledge.list_spaces(&id).await.map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

async fn kb_create_space(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Json(body): Json<CreateSpaceInput>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .create_space(&id, body)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

async fn kb_update_space(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(space_id): Path<String>,
    Json(body): Json<UpdateSpaceInput>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .update_space(&id, &space_id, body)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

async fn kb_delete_space(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(space_id): Path<String>,
) -> ApiResult<Json<Value>> {
    state
        .knowledge
        .delete_space(&id, &space_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn kb_list_space_members(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(space_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let items = state
        .knowledge
        .list_space_members(&id, &space_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

#[derive(Debug, Deserialize)]
struct MembersUpdateBody {
    #[serde(default)]
    members: Vec<KbMemberInput>,
}

async fn kb_update_space_members(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(space_id): Path<String>,
    Json(body): Json<MembersUpdateBody>,
) -> ApiResult<Json<Value>> {
    let items = state
        .knowledge
        .update_space_members(&id, &space_id, body.members)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

// ---------------- Bases ----------------

#[derive(Debug, Deserialize)]
struct ListBasesQuery {
    #[serde(default)]
    space_id: Option<String>,
}

async fn kb_list_bases(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Query(q): Query<ListBasesQuery>,
) -> ApiResult<Json<Value>> {
    let items = state
        .knowledge
        .list_bases(&id, q.space_id.as_deref())
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

async fn kb_get_base(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .get_base_view(&id, &kb_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

async fn kb_create_base(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Json(body): Json<CreateBaseInput>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .create_base(&id, body)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

async fn kb_update_base(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
    Json(body): Json<UpdateBaseInput>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .update_base(&id, &kb_id, body)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

#[derive(Debug, Deserialize)]
struct MoveBaseBody {
    target_space_id: String,
}

async fn kb_move_base(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
    Json(body): Json<MoveBaseBody>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .move_base(&id, &kb_id, &body.target_space_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

#[derive(Debug, Deserialize, Default)]
struct RebuildBaseBody {
    #[serde(default)]
    embedding_model_id: Option<String>,
}

async fn kb_rebuild_base(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
    body: Option<Json<RebuildBaseBody>>,
) -> ApiResult<Json<Value>> {
    let emb = body.and_then(|b| b.0.embedding_model_id);
    let scheduled = state
        .knowledge
        .rebuild_base(&id, &kb_id, emb)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({
        "ok": true,
        "scheduled_documents": scheduled,
        "message": format!("已排入 {scheduled} 个文档重建索引任务")
    })))
}

async fn kb_delete_base(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
) -> ApiResult<Json<Value>> {
    state
        .knowledge
        .delete_base(&id, &kb_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn kb_list_base_members(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let items = state
        .knowledge
        .list_base_members(&id, &kb_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

async fn kb_update_base_members(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
    Json(body): Json<MembersUpdateBody>,
) -> ApiResult<Json<Value>> {
    let items = state
        .knowledge
        .update_base_members(&id, &kb_id, body.members)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

// ---------------- Documents ----------------

#[derive(Debug, Deserialize, Default)]
struct ListDocumentsQuery {
    #[serde(default)]
    page: Option<usize>,
    #[serde(default)]
    page_size: Option<usize>,
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    folder: Option<String>,
    #[serde(default)]
    recursive: Option<bool>,
}

async fn kb_list_documents(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
    Query(q): Query<ListDocumentsQuery>,
) -> ApiResult<Json<Value>> {
    let paginated = q.page.is_some()
        || q.page_size.is_some()
        || q.q.is_some()
        || q.status.is_some()
        || q.folder.is_some()
        || q.recursive.is_some();
    if paginated {
        let res = state
            .knowledge
            .list_documents_page(
                &id,
                &kb_id,
                KbDocumentQuery {
                    page: q.page,
                    page_size: q.page_size,
                    q: q.q.unwrap_or_default(),
                    status: q.status.unwrap_or_default(),
                    folder: q.folder,
                    recursive: q.recursive.unwrap_or(false),
                },
            )
            .await
            .map_err(map_kb_err)?;
        return Ok(Json(json!({
            "ok": true,
            "items": res.items,
            "total": res.total,
            "kb_total": res.kb_total,
            "active_count": res.active_count,
            "has_folders": res.has_folders,
            "page": res.page,
            "page_size": res.page_size,
            "has_more": res.has_more,
        })));
    }
    let items = state
        .knowledge
        .list_documents(&id, &kb_id)
        .await
        .map_err(map_kb_err)?;
    let total = items.len();
    let active_count = items
        .iter()
        .filter(|d| matches!(d.parse_status.as_str(), "pending" | "processing" | "finalizing"))
        .count();
    let has_folders = items
        .iter()
        .any(|d| d.relative_path.contains('/') || d.relative_path.contains('\\'));
    Ok(Json(json!({
        "ok": true,
        "items": items,
        "total": total,
        "kb_total": total,
        "active_count": active_count,
        "has_folders": has_folders,
        "page": 1,
        "page_size": total,
        "has_more": false,
    })))
}

async fn kb_list_document_folders(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let summary = state
        .knowledge
        .summarize_document_folders(&id, &kb_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({
        "ok": true,
        "kb_total": summary.kb_total,
        "root_count": summary.root_count,
        "root_active_count": summary.root_active_count,
        "active_count": summary.active_count,
        "folders": summary.folders,
    })))
}

async fn kb_list_document_ids(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
    Query(q): Query<ListDocumentsQuery>,
) -> ApiResult<Json<Value>> {
    let ids = state
        .knowledge
        .list_document_ids(
            &id,
            &kb_id,
            KbDocumentQuery {
                q: q.q.unwrap_or_default(),
                status: q.status.unwrap_or_default(),
                folder: q.folder,
                recursive: q.recursive.unwrap_or(false),
                ..Default::default()
            },
        )
        .await
        .map_err(map_kb_err)?;
    let truncated = ids.len() > 20_000;
    let ids = if truncated {
        ids.into_iter().take(20_000).collect()
    } else {
        ids
    };
    let total = ids.len();
    Ok(Json(json!({
        "ok": true,
        "ids": ids,
        "total": total,
        "truncated": truncated,
    })))
}

async fn kb_upload_document(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(kb_id): Path<String>,
    mut multipart: Multipart,
) -> ApiResult<Json<Value>> {
    let mut relative_path: Option<String> = None;
    let mut overwrite = false;
    let mut file_name = String::new();
    let mut content_type = String::new();
    let mut file_bytes: Option<Vec<u8>> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "relative_path" {
            if let Ok(txt) = field.text().await {
                if !txt.trim().is_empty() {
                    relative_path = Some(txt.trim().to_string());
                }
            }
        } else if name == "overwrite" {
            if let Ok(txt) = field.text().await {
                overwrite = matches!(txt.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes");
            }
        } else if name == "file" {
            file_name = field.file_name().unwrap_or("document").to_string();
            content_type = field
                .content_type()
                .unwrap_or("application/octet-stream")
                .to_string();
            let data = field
                .bytes()
                .await
                .map_err(|e| map_kb_err(KbError::BadRequest(format!("读取上传文件失败: {e}"))))?;
            file_bytes = Some(data.to_vec());
        }
    }

    let Some(bytes) = file_bytes else {
        return Err(map_kb_err(KbError::BadRequest("缺少上传字段 `file`".to_string())));
    };

    let item = state
        .knowledge
        .upload_document(
            &id,
            &kb_id,
            &file_name,
            relative_path.as_deref(),
            &content_type,
            bytes,
            overwrite,
        )
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

#[derive(Debug, Deserialize, Default)]
struct GetDocumentQuery {
    #[serde(default)]
    include_markdown: bool,
}

async fn kb_get_document(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
    Query(q): Query<GetDocumentQuery>,
) -> ApiResult<Json<Value>> {
    let (doc, parsed_markdown_len, assets, base, role) = state
        .knowledge
        .get_document_detail_meta(&id, &doc_id, q.include_markdown)
        .await
        .map_err(map_kb_err)?;
    let parsed_markdown = if q.include_markdown {
        doc.parsed_markdown.clone()
    } else {
        String::new()
    };
    Ok(Json(json!({
        "ok": true,
        "item": doc,
        "parsed_markdown": parsed_markdown,
        "parsed_markdown_len": parsed_markdown_len,
        "assets": assets,
        "kb_name": base.name,
        "space_id": base.space_id,
        "effective_role": role
    })))
}

#[derive(Debug, Deserialize, Default)]
struct DocumentContentQuery {
    #[serde(default = "default_content_kind")]
    kind: String,
    #[serde(default)]
    offset: usize,
    #[serde(default = "default_content_limit")]
    limit: usize,
    #[serde(default)]
    align_start: bool,
}

fn default_content_kind() -> String {
    "raw".to_string()
}

fn default_content_limit() -> usize {
    131_072
}

async fn kb_get_document_content(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
    Query(q): Query<DocumentContentQuery>,
) -> ApiResult<Json<Value>> {
    let slice = state
        .knowledge
        .read_document_content_slice(&id, &doc_id, &q.kind, q.offset, q.limit, q.align_start)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({
        "ok": true,
        "kind": slice.kind,
        "text": slice.text,
        "offset": slice.offset,
        "next_offset": slice.next_offset,
        "total": slice.total,
        "has_more": slice.has_more,
        "unit": slice.unit
    })))
}

#[derive(Debug, Deserialize, Default)]
struct LocateAnchorQuery {
    #[serde(default)]
    anchor: Option<String>,
    #[serde(default)]
    quote: Option<String>,
    #[serde(default)]
    chunk_index: Option<i32>,
}

async fn kb_locate_document_anchor(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
    Query(q): Query<LocateAnchorQuery>,
) -> ApiResult<Json<Value>> {
    let offset = state
        .knowledge
        .locate_document_anchor(
            &id,
            &doc_id,
            q.anchor.as_deref(),
            q.quote.as_deref(),
            q.chunk_index,
        )
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({
        "ok": true,
        "found": offset.is_some(),
        "char_offset": offset
    })))
}

async fn kb_delete_document(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
) -> ApiResult<Json<Value>> {
    state
        .knowledge
        .delete_document(&id, &doc_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true })))
}

async fn kb_reparse_document(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .reparse_document(&id, &doc_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

#[derive(Debug, Deserialize)]
struct StopDocsBody {
    #[serde(default)]
    doc_ids: Vec<String>,
}

async fn kb_stop_documents(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Json(body): Json<StopDocsBody>,
) -> ApiResult<Json<Value>> {
    let stopped = state
        .knowledge
        .stop_documents(&id, &body.doc_ids)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "stopped": stopped })))
}

#[derive(Debug, Deserialize)]
struct MoveDocsBody {
    #[serde(default)]
    doc_ids: Vec<String>,
    target_kb_id: String,
}

async fn kb_move_documents(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Json(body): Json<MoveDocsBody>,
) -> ApiResult<Json<Value>> {
    let (moved, reindexing) = state
        .knowledge
        .move_documents(&id, &body.doc_ids, &body.target_kb_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({
        "ok": true,
        "moved": moved,
        "reindexing": reindexing
    })))
}

/// 解析单区间 HTTP `Range: bytes=start-end` 请求头（RFC 9110）。
fn parse_byte_range(header_val: &str, total: u64) -> Option<Result<(u64, u64), ()>> {
    let raw = header_val.trim();
    let spec = raw.strip_prefix("bytes=")?;
    if spec.contains(',') {
        // 多段 range 回退为整文件 200，避免 multipart/byteranges 复杂度
        return None;
    }
    let (start_s, end_s) = spec.split_once('-')?;
    if total == 0 {
        return Some(Err(()));
    }
    if start_s.is_empty() {
        // suffix-byte-range: bytes=-N
        let suffix: u64 = end_s.trim().parse().ok()?;
        if suffix == 0 {
            return Some(Err(()));
        }
        let start = total.saturating_sub(suffix);
        return Some(Ok((start, total - 1)));
    }
    let start: u64 = start_s.trim().parse().ok()?;
    if start >= total {
        return Some(Err(()));
    }
    let end = if end_s.trim().is_empty() {
        total - 1
    } else {
        let parsed: u64 = end_s.trim().parse().ok()?;
        if parsed < start {
            return Some(Err(()));
        }
        parsed.min(total - 1)
    };
    Some(Ok((start, end)))
}

fn build_content_disposition(file_name: &str) -> HeaderValue {
    let ascii_fallback: String = file_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let encoded = url::form_urlencoded::byte_serialize(file_name.as_bytes()).collect::<String>();
    let value = format!("inline; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}");
    HeaderValue::from_str(&value).unwrap_or_else(|_| HeaderValue::from_static("inline"))
}

async fn kb_get_document_file(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
    method: Method,
    headers: HeaderMap,
) -> Response<Body> {
    let (doc, mut file, total) = match state.knowledge.open_document_file(&id, &doc_id).await {
        Ok(v) => v,
        Err(e) => return map_kb_err(e).into_response(),
    };

    let ct = HeaderValue::from_str(&doc.mime_type)
        .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
    let disp = build_content_disposition(&doc.file_name);
    let etag = if !doc.file_hash.is_empty() {
        HeaderValue::from_str(&format!("\"{}\"", doc.file_hash)).ok()
    } else {
        None
    };

    if let Some(range_hdr) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        if let Some(parsed) = parse_byte_range(range_hdr, total) {
            match parsed {
                Ok((start, end)) => {
                    let len = end - start + 1;
                    let content_range = format!("bytes {start}-{end}/{total}");
                    let mut b = Response::builder()
                        .status(StatusCode::PARTIAL_CONTENT)
                        .header(header::CONTENT_TYPE, ct)
                        .header(header::CONTENT_DISPOSITION, disp)
                        .header(header::ACCEPT_RANGES, "bytes")
                        .header(header::CONTENT_LENGTH, len.to_string())
                        .header(header::CONTENT_RANGE, content_range)
                        .header(header::CACHE_CONTROL, "private, max-age=300");
                    if let Some(tag) = etag {
                        b = b.header(header::ETAG, tag);
                    }
                    if method == Method::HEAD {
                        return b
                            .body(Body::empty())
                            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                    }
                    if let Err(e) = file.seek(SeekFrom::Start(start)).await {
                        return map_kb_err(KbError::Internal(format!("文件定位失败: {e}")))
                            .into_response();
                    }
                    let stream = ReaderStream::with_capacity(file.take(len), 64 * 1024);
                    return b
                        .body(Body::from_stream(stream))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                }
                Err(()) => {
                    return Response::builder()
                        .status(StatusCode::RANGE_NOT_SATISFIABLE)
                        .header(header::CONTENT_RANGE, format!("bytes */{total}"))
                        .header(header::ACCEPT_RANGES, "bytes")
                        .body(Body::empty())
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                }
            }
        }
    }

    let mut b = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ct)
        .header(header::CONTENT_DISPOSITION, disp)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, total.to_string())
        .header(header::CACHE_CONTROL, "private, max-age=300");
    if let Some(tag) = etag {
        b = b.header(header::ETAG, tag);
    }
    if method == Method::HEAD {
        return b
            .body(Body::empty())
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }
    let stream = ReaderStream::with_capacity(file, 64 * 1024);
    b.body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn kb_get_document_sheet(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let sheets = state
        .knowledge
        .read_document_sheets(&id, &doc_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "sheets": sheets })))
}

async fn kb_get_document_asset(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path((doc_id, asset_index)): Path<(String, i32)>,
) -> Response<Body> {
    match state
        .knowledge
        .read_document_asset(&id, &doc_id, asset_index)
        .await
    {
        Ok((asset, bytes)) => {
            let ct = HeaderValue::from_str(&asset.mime_type)
                .unwrap_or_else(|_| HeaderValue::from_static("image/png"));
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, ct)
                .header(header::CACHE_CONTROL, "private, max-age=3600")
                .body(Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => map_kb_err(e).into_response(),
    }
}

// ---------------- Chunks & Revisions ----------------

#[derive(Debug, Deserialize, Default)]
struct ListChunksQuery {
    #[serde(default)]
    page: Option<usize>,
    #[serde(default)]
    page_size: Option<usize>,
    #[serde(default)]
    keyword: String,
    #[serde(default)]
    around_chunk: Option<i32>,
}

async fn kb_list_document_chunks(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(doc_id): Path<String>,
    Query(q): Query<ListChunksQuery>,
) -> ApiResult<Json<Value>> {
    let page = q.page.unwrap_or(1);
    let page_size = q.page_size.unwrap_or(40);
    let res = state
        .knowledge
        .list_document_chunks_page(&id, &doc_id, page, page_size, &q.keyword, q.around_chunk)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({
        "ok": true,
        "items": res.items,
        "total": res.total,
        "page": res.page,
        "page_size": res.page_size,
        "has_more": res.has_more
    })))
}

async fn kb_update_chunk(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(chunk_id): Path<String>,
    Json(body): Json<UpdateChunkInput>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .update_chunk(&id, &chunk_id, body)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

#[derive(Debug, Deserialize)]
struct ToggleChunkBody {
    is_enabled: bool,
}

async fn kb_toggle_chunk(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(chunk_id): Path<String>,
    Json(body): Json<ToggleChunkBody>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .set_chunk_enabled(&id, &chunk_id, body.is_enabled)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}

async fn kb_list_chunk_revisions(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(chunk_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let items = state
        .knowledge
        .list_chunk_revisions(&id, &chunk_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "items": items })))
}

#[derive(Debug, Deserialize)]
struct RevertChunkBody {
    revision_id: String,
}

async fn kb_revert_chunk(
    State(state): State<AppState>,
    Extension(id): Extension<RequestIdentity>,
    Path(chunk_id): Path<String>,
    Json(body): Json<RevertChunkBody>,
) -> ApiResult<Json<Value>> {
    let item = state
        .knowledge
        .revert_chunk(&id, &chunk_id, &body.revision_id)
        .await
        .map_err(map_kb_err)?;
    Ok(Json(json!({ "ok": true, "item": item })))
}
