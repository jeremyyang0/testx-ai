use std::collections::VecDeque;
use std::io::{Cursor, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::header;
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

use testx_ai::attachments::AttachmentService;
use testx_ai::gateway::ModelGateway;
use testx_ai::httpapi::{build_router, AppState};
use testx_ai::knowledge::bm25::TantivyBm25Index;
use testx_ai::knowledge::store::{KbStore, MemoryKbStore};
use testx_ai::knowledge::KnowledgeService;
use testx_ai::mcp_client::RemoteMcpClient;
use testx_ai::skills::ensure_builtin_skills;
use testx_ai::store::memory::MemoryAiStore;
use testx_ai::store::AiStore;
use testx_ai::testx_client::TestXCoreClient;
use testx_ai::workspace::WorkspaceOrchestrator;

const TINY_PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
    0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
    0x42, 0x60, 0x82,
];

fn sse_chunk(v: Value) -> String {
    format!("data: {}\n\n", v)
}

async fn spawn_router(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

/// 生成合法的最小 DOCX（含一段正文 + 1 张内嵌 PNG 图片）供测试 `anydoc` 解析与图片资产提取。
fn build_minimal_docx_with_image() -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default();

    zw.start_file("[Content_Types].xml", opts).unwrap();
    zw.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"#,
    )
    .unwrap();

    zw.start_file("_rels/.rels", opts).unwrap();
    zw.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"#,
    )
    .unwrap();

    zw.start_file("word/_rels/document.xml.rels", opts).unwrap();
    zw.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdImg1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/>
</Relationships>"#,
    )
    .unwrap();

    zw.start_file("word/media/image1.png", opts).unwrap();
    zw.write_all(TINY_PNG).unwrap();

    zw.start_file("word/document.xml", opts).unwrap();
    zw.write_all(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>部署架构说明</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>当出现 ERR_TIMEOUT_504 错误码时，需要优先检查 PZAgent 心跳超时参数 TESTX_HEARTBEAT_TIMEOUT_SECS。</w:t></w:r>
    </w:p>
    <w:p>
      <w:r>
        <w:drawing>
          <wp:inline>
            <wp:docPr id="1" name="架构图"/>
            <a:graphic>
              <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
                <pic:pic>
                  <pic:nvPicPr><pic:cNvPr id="1" name="arch.png" descr="架构拓扑图"/></pic:nvPicPr>
                  <pic:blipFill><a:blip r:embed="rIdImg1"/></pic:blipFill>
                </pic:pic>
              </a:graphicData>
            </a:graphic>
          </wp:inline>
        </w:drawing>
      </w:r>
    </w:p>
  </w:body>
</w:document>"#.as_bytes(),
    )
    .unwrap();

    zw.finish().unwrap();
    buf.into_inner()
}

/// 确定性文本向量化 Mock：将文本映射到 4 维单位向量（按关键词方向区分），便于验证余弦检索 + RRF + Rerank。
fn mock_embed_vec(text: &str) -> Vec<f32> {
    let lower = text.to_lowercase();
    let v0 = if lower.contains("timeout") || lower.contains("心跳") || lower.contains("504") {
        0.95
    } else {
        0.1
    };
    let v1 = if lower.contains("pgvector") || lower.contains("向量") || lower.contains("hnsw") {
        0.95
    } else {
        0.1
    };
    let v2 = if lower.contains("csv") || lower.contains("表格") || lower.contains("用例") {
        0.95
    } else {
        0.1
    };
    let v3 = 0.25f32;
    let norm = (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3).sqrt();
    vec![v0 / norm, v1 / norm, v2 / norm, v3 / norm]
}

#[tokio::test]
async fn knowledge_base_end_to_end_pipeline_permissions_hybrid_search_revisions_and_agent_tools() {
    // 1. Mock 上游 AI 服务（Embedding + Rerank + VLM + Chat SSE）
    let llm_queue = Arc::new(Mutex::new(VecDeque::from(vec![
        // Turn 1: 调用 knowledge_search + knowledge_read_image
        [
            sse_chunk(json!({"id":"k1","model":"mock-chat","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"kc1","type":"function","function":{"name":"knowledge_search","arguments":"{\"query\":\"ERR_TIMEOUT_504 心跳超时\",\"mode\":\"hybrid\"}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"k1","model":"mock-chat","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":30}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Turn 2: 返回带证据引用的最终回答
        [
            sse_chunk(json!({"id":"k2","model":"mock-chat","choices":[{"index":0,"delta":{"role":"assistant","content":"根据知识库文档，出现 ERR_TIMEOUT_504 时应检查 TESTX_HEARTBEAT_TIMEOUT_SECS 参数 [guide.docx](#evidence:kb:doc:1)。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"k2","model":"mock-chat","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":180,"completion_tokens":45}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
    ])));
    let q_clone = Arc::clone(&llm_queue);

    let mock_ai = spawn_router(
        Router::new()
            .route(
                "/v1/embeddings",
                post(|Json(body): Json<Value>| async move {
                    let inputs: Vec<String> = match &body["input"] {
                        Value::Array(arr) => arr
                            .iter()
                            .map(|v| v.as_str().unwrap_or("").to_string())
                            .collect(),
                        Value::String(s) => vec![s.clone()],
                        _ => vec![],
                    };
                    let data: Vec<Value> = inputs
                        .iter()
                        .enumerate()
                        .map(|(i, t)| json!({ "index": i, "embedding": mock_embed_vec(t) }))
                        .collect();
                    Json(json!({
                        "data": data,
                        "usage": { "prompt_tokens": inputs.len() * 10, "total_tokens": inputs.len() * 10 }
                    }))
                }),
            )
            .route(
                "/v1/rerank",
                post(|Json(body): Json<Value>| async move {
                    let docs = body["documents"].as_array().cloned().unwrap_or_default();
                    let query = body["query"].as_str().unwrap_or("").to_lowercase();
                    let mut results: Vec<Value> = docs
                        .iter()
                        .enumerate()
                        .map(|(i, d)| {
                            let txt = d.as_str().unwrap_or("").to_lowercase();
                            let score = if txt.contains("err_timeout_504") || (query.contains("504") && txt.contains("504")) {
                                0.96
                            } else if txt.contains("pgvector") {
                                0.72
                            } else {
                                0.41
                            };
                            json!({ "index": i, "relevance_score": score })
                        })
                        .collect();
                    results.sort_by(|a, b| {
                        b["relevance_score"]
                            .as_f64()
                            .unwrap()
                            .partial_cmp(&a["relevance_score"].as_f64().unwrap())
                            .unwrap()
                    });
                    Json(json!({ "results": results, "usage": { "prompt_tokens": 20 } }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |Json(body): Json<Value>| {
                    let q = Arc::clone(&q_clone);
                    async move {
                        if !body["stream"].as_bool().unwrap_or(false) {
                            return Json(json!({
                                "choices": [{ "message": { "content": "这是一张展示 TestX NG 与 PZAgent 心跳交互的架构图。" } }],
                                "usage": { "prompt_tokens": 25, "completion_tokens": 18 }
                            }))
                            .into_response();
                        }
                        let sse = q
                            .lock()
                            .unwrap()
                            .pop_front()
                            .unwrap_or_else(|| "data: [DONE]\n\n".to_string());
                        (
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            Body::from(sse),
                        )
                            .into_response()
                    }
                }),
            ),
    )
    .await;

    // 2. 启动完整 testx-ai 实例
    let tmp_dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn AiStore> = Arc::new(MemoryAiStore::new());
    ensure_builtin_skills(&store).await;
    let gateway = Arc::new(ModelGateway::new(Arc::clone(&store), "kb-test-secret"));
    let kb_store: Arc<dyn KbStore> = Arc::new(MemoryKbStore::new());
    let bm25 = Arc::new(TantivyBm25Index::open_or_create(tmp_dir.path().join("tantivy")).unwrap());
    let knowledge = Arc::new(KnowledgeService::new(
        kb_store,
        Arc::clone(&gateway),
        bm25,
        tmp_dir.path().join("files"),
        "kb-test-secret",
    ));
    let attachments = Arc::new(AttachmentService::new(
        Arc::clone(&store),
        tmp_dir.path().join("att"),
        24,
        String::new(),
        String::new(),
    ));
    let core_client = TestXCoreClient::new("http://127.0.0.1:9");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ai_base = format!("http://{}", listener.local_addr().unwrap());
    let internal_token = "tok-kb-e2e".to_string();

    let orchestrator = Arc::new(WorkspaceOrchestrator::new(
        Arc::clone(&store),
        Arc::clone(&gateway),
        core_client.clone(),
        Arc::clone(&attachments),
        Arc::clone(&knowledge),
        format!("{ai_base}/v1"),
        internal_token.clone(),
    ));
    let app = build_router(AppState {
        store: Arc::clone(&store),
        gateway,
        orchestrator,
        attachments,
        knowledge: Arc::clone(&knowledge),
        core_client,
        mcp_client: RemoteMcpClient::new(),
        internal_token: internal_token.clone(),
        secret_key: "kb-test-secret".to_string(),
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let as_user = |rb: reqwest::RequestBuilder, uid: &str, uname: &str, is_super: bool| {
        rb.header("X-TestX-Internal-Token", &internal_token)
            .header("X-TestX-User-Id", uid)
            .header("X-TestX-Username", uname)
            .header("X-TestX-Is-Superuser", if is_super { "true" } else { "false" })
    };

    // 3. 创建 Chat / Embedding / Rerank 三个模型，并保存到平台知识库设置
    let chat_model: Value = as_user(client.post(format!("{ai_base}/api/v1/ai/admin/models")), "u-admin", "admin", true)
        .json(&json!({
            "name": "Mock-Chat-VLM",
            "provider": "openai",
            "model_type": "chat",
            "model_id": "mock-chat",
            "base_url": format!("{mock_ai}/v1"),
            "supports_images": true,
            "is_default": true
        }))
        .send().await.unwrap().json().await.unwrap();
    let emb_model: Value = as_user(client.post(format!("{ai_base}/api/v1/ai/admin/models")), "u-admin", "admin", true)
        .json(&json!({
            "name": "Mock-Embed",
            "provider": "openai",
            "model_type": "embedding",
            "model_id": "mock-embed",
            "base_url": format!("{mock_ai}/v1"),
            "is_default": true
        }))
        .send().await.unwrap().json().await.unwrap();
    let rerank_model: Value = as_user(client.post(format!("{ai_base}/api/v1/ai/admin/models")), "u-admin", "admin", true)
        .json(&json!({
            "name": "Mock-Rerank",
            "provider": "openai",
            "model_type": "rerank",
            "model_id": "mock-rerank",
            "base_url": format!("{mock_ai}/v1"),
            "is_default": true
        }))
        .send().await.unwrap().json().await.unwrap();

    let saved_settings: Value = as_user(
        client.put(format!("{ai_base}/api/v1/ai/admin/knowledge/settings")),
        "u-admin", "admin", true,
    )
    .json(&json!({
        "embedding_model_id": emb_model["id"],
        "rerank_model_id": rerank_model["id"],
        "vlm_model_id": chat_model["id"],
        "summary_model_id": chat_model["id"],
        "chat_model_id": chat_model["id"],
        "ocr_parser_url": "http://ocr.internal/parse",
        "ocr_parser_token": "secret-ocr-token",
        "default_config": {
            "chunk_size": 300,
            "chunk_overlap": 40,
            "parent_child_enabled": true,
            "parent_chunk_size": 900,
            "vlm_enabled": true,
            "summary_enabled": true
        }
    }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(saved_settings["settings"]["has_ocr_parser_token"], json!(true));
    assert!(saved_settings["settings"].get("ocr_parser_token_ciphertext").is_none());

    // 4. 创建空间、配置成员权限继承（alice=空间 viewer，bob=库级 admin，charlie=无权限）
    let sp: Value = as_user(client.post(format!("{ai_base}/api/v1/knowledge/spaces")), "u-admin", "admin", true)
        .json(&json!({ "name": "平台研发空间", "description": "核心架构与排障文档" }))
        .send().await.unwrap().json().await.unwrap();
    let space_id = sp["item"]["id"].as_str().unwrap().to_string();

    as_user(
        client.put(format!("{ai_base}/api/v1/knowledge/spaces/{space_id}/members")),
        "u-admin", "admin", true,
    )
    .json(&json!({
        "members": [
            { "user_id": "u-admin", "username": "admin", "role": "admin" },
            { "user_id": "u-alice", "username": "alice", "role": "viewer" }
        ]
    }))
    .send().await.unwrap();

    let kb: Value = as_user(client.post(format!("{ai_base}/api/v1/knowledge/bases")), "u-admin", "admin", true)
        .json(&json!({
            "space_id": space_id,
            "name": "排障知识库",
            "description": "含 DOCX/MD/CSV"
        }))
        .send().await.unwrap().json().await.unwrap();
    let kb_id = kb["item"]["id"].as_str().unwrap().to_string();

    // 授予 bob 库级 admin，而 charlie 没有任何权限
    as_user(
        client.put(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}/members")),
        "u-admin", "admin", true,
    )
    .json(&json!({
        "members": [{ "user_id": "u-bob", "username": "bob", "role": "admin" }]
    }))
    .send().await.unwrap();

    // 验证权限隔离：charlie 看不到知识库；alice 仅 viewer（读可写不可）；bob 可写
    let charlie_tree: Value = as_user(client.get(format!("{ai_base}/api/v1/knowledge/tree")), "u-charlie", "charlie", false)
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(charlie_tree["items"].as_array().unwrap().len(), 0);

    let alice_update = as_user(client.put(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}")), "u-alice", "alice", false)
        .json(&json!({ "description": "hack" }))
        .send().await.unwrap();
    assert_eq!(alice_update.status().as_u16(), 403);

    // 5. 由 bob（库级 admin）上传 DOCX（含内嵌图片）+ Markdown + CSV
    let docx_bytes = build_minimal_docx_with_image();
    let form_docx = reqwest::multipart::Form::new()
        .text("relative_path", "ops/guide.docx")
        .part(
            "file",
            reqwest::multipart::Part::bytes(docx_bytes)
                .file_name("guide.docx")
                .mime_str("application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                .unwrap(),
        );
    let up_docx: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}/documents")),
        "u-bob", "bob", false,
    )
    .multipart(form_docx)
    .send().await.unwrap().json().await.unwrap();
    let docx_id = up_docx["item"]["id"].as_str().unwrap().to_string();

    let md_content = "# 向量存储架构\n\n## pgvector 动态 HNSW\n\n使用无维度 `vector` 列并按 `(kb_id, embedding_dim)` 动态建部分表达式 HNSW 索引。\n\n## Tantivy BM25\n\n进程内集成 jieba-rs 中文分词。";
    let form_md = reqwest::multipart::Form::new()
        .text("relative_path", "arch/rag.md")
        .part(
            "file",
            reqwest::multipart::Part::bytes(md_content.as_bytes().to_vec())
                .file_name("rag.md")
                .mime_str("text/markdown")
                .unwrap(),
        );
    let up_md: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}/documents")),
        "u-bob", "bob", false,
    )
    .multipart(form_md)
    .send().await.unwrap().json().await.unwrap();
    let md_id = up_md["item"]["id"].as_str().unwrap().to_string();

    let csv_bytes = b"case_id,module,result\nTC001,agent,passed\nTC002,kb,failed\n".to_vec();
    let form_csv = reqwest::multipart::Form::new()
        .text("relative_path", "reports/cases.csv")
        .part(
            "file",
            reqwest::multipart::Part::bytes(csv_bytes)
                .file_name("cases.csv")
                .mime_str("text/csv")
                .unwrap(),
        );
    let up_csv: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}/documents")),
        "u-bob", "bob", false,
    )
    .multipart(form_csv)
    .send().await.unwrap().json().await.unwrap();
    let csv_id = up_csv["item"]["id"].as_str().unwrap().to_string();

    // 等待 3 个文档全部解析完成
    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let list: Value = as_user(
            client.get(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}/documents")),
            "u-alice", "alice", false,
        )
        .send().await.unwrap().json().await.unwrap();
        let docs = list["items"].as_array().unwrap();
        if docs.len() == 3 && docs.iter().all(|d| d["parse_status"] == "completed") {
            break;
        }
    }

    // 校验 DOCX 内嵌图片提取 + VLM 描述 + 文档摘要 + 原图接口
    let docx_detail: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{docx_id}")),
        "u-alice", "alice", false,
    )
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(docx_detail["item"]["parse_status"], json!("completed"));
    assert_eq!(docx_detail["item"]["image_count"], json!(1));
    assert!(!docx_detail["item"]["summary"].as_str().unwrap().is_empty());
    assert!(!docx_detail["assets"][0]["vlm_caption"].as_str().unwrap().is_empty());

    let asset_resp = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{docx_id}/assets/1")),
        "u-alice", "alice", false,
    )
    .send().await.unwrap();
    assert_eq!(asset_resp.status().as_u16(), 200);
    assert_eq!(asset_resp.bytes().await.unwrap().as_ref(), TINY_PNG);

    // 校验 CSV 电子表格预览接口
    let sheet_resp: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{csv_id}/sheet")),
        "u-alice", "alice", false,
    )
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(sheet_resp["sheets"][0]["rows"].as_array().unwrap().len(), 3);

    // 6. 混合检索（pgvector + Tantivy BM25 + RRF + Rerank + 父块上下文 + 证据句柄）
    let search_res: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/search")),
        "u-alice", "alice", false,
    )
    .json(&json!({
        "query": "ERR_TIMEOUT_504 心跳超时",
        "mode": "hybrid",
        "kb_ids": [kb_id]
    }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(search_res["result"]["mode_used"], json!("hybrid"));
    assert_eq!(search_res["result"]["rerank_used"], json!(true));
    let first_hit = &search_res["result"]["hits"][0];
    assert_eq!(first_hit["doc_id"], json!(docx_id));
    assert!(first_hit["ref"].as_str().unwrap().starts_with("kb:"));
    assert!(!first_hit["parent_content"].as_str().unwrap().is_empty());

    // charlie 搜索同名库必须返回 0 命中（严格权限隔离）
    let charlie_search: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/search")),
        "u-charlie", "charlie", false,
    )
    .json(&json!({ "query": "ERR_TIMEOUT_504", "kb_ids": [kb_id] }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(charlie_search["result"]["hits"].as_array().unwrap().len(), 0);

    // 7. 分块在线编辑 + 修订历史 + 一键回滚
    let chunks_resp: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{md_id}/chunks")),
        "u-bob", "bob", false,
    )
    .send().await.unwrap().json().await.unwrap();
    let child_chunk = chunks_resp["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["chunk_kind"] != "parent")
        .unwrap();
    let chunk_id = child_chunk["id"].as_str().unwrap().to_string();
    let orig_content = child_chunk["content"].as_str().unwrap().to_string();

    let edited: Value = as_user(
        client.put(format!("{ai_base}/api/v1/knowledge/chunks/{chunk_id}")),
        "u-bob", "bob", false,
    )
    .json(&json!({
        "content": "修订后新增关键词 MAGICAL_TOKEN_999 用于验证实时 BM25 更新。",
        "change_note": "补充测试词"
    }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(edited["item"]["version"], json!(2));

    // 新关键词立刻可被 BM25 搜到
    let kw_after_edit: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/search")),
        "u-alice", "alice", false,
    )
    .json(&json!({ "query": "MAGICAL_TOKEN_999", "mode": "keyword" }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(kw_after_edit["result"]["hits"][0]["chunk_id"], json!(chunk_id));

    // 查看修订历史并一键回滚
    let revs: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/chunks/{chunk_id}/revisions")),
        "u-bob", "bob", false,
    )
    .send().await.unwrap().json().await.unwrap();
    let rev_id = revs["items"][0]["id"].as_str().unwrap().to_string();
    let reverted: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/chunks/{chunk_id}/revert")),
        "u-bob", "bob", false,
    )
    .json(&json!({ "revision_id": rev_id }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(reverted["item"]["content"], json!(orig_content));
    assert_eq!(reverted["item"]["version"], json!(3));

    // 8. 无 Embedding 模型的纯 BM25 知识库自动降级验证
    let bm25_kb: Value = as_user(client.post(format!("{ai_base}/api/v1/knowledge/bases")), "u-admin", "admin", true)
        .json(&json!({
            "space_id": space_id,
            "name": "纯关键词库",
            "embedding_model_id": ""
        }))
        .send().await.unwrap().json().await.unwrap();
    let bm25_kb_id = bm25_kb["item"]["id"].as_str().unwrap().to_string();
    let form_txt = reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::bytes(b"Error code KEYWORD_ONLY_888 indicates disk full.".to_vec())
            .file_name("disk.txt")
            .mime_str("text/plain")
            .unwrap(),
    );
    as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/bases/{bm25_kb_id}/documents")),
        "u-admin", "admin", true,
    )
    .multipart(form_txt)
    .send().await.unwrap();

    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(40)).await;
        let list: Value = as_user(
            client.get(format!("{ai_base}/api/v1/knowledge/bases/{bm25_kb_id}/documents")),
            "u-admin", "admin", true,
        )
        .send().await.unwrap().json().await.unwrap();
        if list["items"][0]["parse_status"] == "completed" {
            break;
        }
    }
    let degraded: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/search")),
        "u-admin", "admin", true,
    )
    .json(&json!({ "query": "KEYWORD_ONLY_888", "mode": "hybrid", "kb_ids": [bm25_kb_id] }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(degraded["result"]["mode_used"], json!("keyword"));
    assert!(!degraded["result"]["degraded_reason"].as_str().unwrap().is_empty());
    assert_eq!(degraded["result"]["hits"].as_array().unwrap().len(), 1);

    // 9. 验证 rpi-harness 原生知识工具（knowledge_search）+ `<testx-knowledge-scope>` 端到端对话
    let sess: Value = as_user(
        client.post(format!("{ai_base}/api/v1/ai/workspace/sessions")),
        "u-alice", "alice", false,
    )
    .json(&json!({ "model_id": chat_model["id"] }))
    .send().await.unwrap().json().await.unwrap();
    let sid = sess["id"].as_str().unwrap().to_string();

    as_user(
        client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")),
        "u-alice", "alice", false,
    )
    .json(&json!({
        "text": "ERR_TIMEOUT_504 怎么排查？",
        "knowledge_scope": { "kb_ids": [kb_id], "labels": ["排障知识库"] }
    }))
    .send().await.unwrap();

    let mut final_detail = Value::Null;
    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let detail: Value = as_user(
            client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}")),
            "u-alice", "alice", false,
        )
        .send().await.unwrap().json().await.unwrap();
        if !detail["running"].as_bool().unwrap_or(true)
            && detail["messages"].as_array().unwrap().len() >= 3
        {
            final_detail = detail;
            break;
        }
    }
    let msgs = final_detail["messages"].as_array().unwrap();
    // 用户显示文本必须自动剥离 <testx-knowledge-scope>
    assert_eq!(msgs[0]["text"], json!("ERR_TIMEOUT_504 怎么排查？"));
    // 工具结果 details.evidences 必须保留在会话历史中供刷新后点击定位
    let tool_msg = msgs
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_name"] == "knowledge_search")
        .expect("expected knowledge_search tool result");
    assert!(
        !tool_msg["details"]["evidences"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected evidences saved in ToolResult.details"
    );

    // 10. 验证大文件零卡顿优化接口：轻量详情、HTTP Range (206) 流式文件、分段内容读取与分页分块定位
    let light_detail: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{md_id}")),
        "u-admin", "admin", true,
    )
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(light_detail["parsed_markdown"], json!(""));
    assert!(light_detail["parsed_markdown_len"].as_u64().unwrap() > 10);

    // HTTP HEAD + Range: bytes=0-15 (206 Partial Content)
    let head_resp = as_user(
        client.head(format!("{ai_base}/api/v1/knowledge/documents/{md_id}/file")),
        "u-admin", "admin", true,
    )
    .send().await.unwrap();
    assert_eq!(head_resp.status().as_u16(), 200);
    assert_eq!(
        head_resp.headers().get("accept-ranges").and_then(|v| v.to_str().ok()),
        Some("bytes")
    );

    let range_resp = as_user(
        client
            .get(format!("{ai_base}/api/v1/knowledge/documents/{md_id}/file"))
            .header("Range", "bytes=0-15"),
        "u-admin", "admin", true,
    )
    .send().await.unwrap();
    assert_eq!(range_resp.status().as_u16(), 206);
    assert!(
        range_resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .starts_with("bytes 0-15/")
    );
    assert_eq!(range_resp.bytes().await.unwrap().len(), 16);

    // /content 分段读取 (raw + markdown)
    let raw_slice: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{md_id}/content?kind=raw&offset=0&limit=4096")),
        "u-admin", "admin", true,
    )
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(raw_slice["ok"], json!(true));
    assert!(!raw_slice["text"].as_str().unwrap().is_empty());

    let md_slice: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{md_id}/content?kind=markdown&offset=0&limit=4096")),
        "u-admin", "admin", true,
    )
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(md_slice["ok"], json!(true));
    assert!(!md_slice["text"].as_str().unwrap().is_empty());

    // /chunks 分页与 around_chunk 精准翻页
    let page1: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{md_id}/chunks?page=1&page_size=1")),
        "u-admin", "admin", true,
    )
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(page1["page"], json!(1));
    assert_eq!(page1["page_size"], json!(1));
    assert_eq!(page1["items"].as_array().unwrap().len(), 1);
    assert!(page1["total"].as_u64().unwrap() >= 1);

    // 11. 验证重复内容异路径上传自动记录 path_aliases + 大文档 /locate-anchor 定位 + 按标题分块策略配置持久化
    let dup_alias_form = reqwest::multipart::Form::new()
        .text("relative_path", "legacy/rag-copy.md")
        .part(
            "file",
            reqwest::multipart::Part::bytes(md_content.as_bytes().to_vec())
                .file_name("rag-copy.md")
                .mime_str("text/markdown")
                .unwrap(),
        );
    let aliased_resp: Value = as_user(
        client.post(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}/documents")),
        "u-admin", "admin", true,
    )
    .multipart(dup_alias_form)
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(aliased_resp["ok"], json!(true));
    assert_eq!(aliased_resp["item"]["id"], json!(md_id));
    assert!(
        aliased_resp["item"]["path_aliases"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "legacy/rag-copy.md"),
        "expected path_aliases to contain legacy/rag-copy.md"
    );

    let anchor_loc: Value = as_user(
        client.get(format!("{ai_base}/api/v1/knowledge/documents/{md_id}/locate-anchor?anchor=ERR_TIMEOUT_504")),
        "u-admin", "admin", true,
    )
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(anchor_loc["ok"], json!(true));

    let updated_base: Value = as_user(
        client.put(format!("{ai_base}/api/v1/knowledge/bases/{kb_id}")),
        "u-admin", "admin", true,
    )
    .json(&json!({
        "config": {
            "chunk_strategy": "heading",
            "heading_max_level": 2,
            "separators": ["\n\n", "\n"],
            "chunk_size": 600,
            "chunk_overlap": 60,
            "parent_child_enabled": false,
            "parent_chunk_size": 2400,
            "vlm_enabled": false,
            "summary_enabled": false
        }
    }))
    .send().await.unwrap().json().await.unwrap();
    assert_eq!(updated_base["item"]["config"]["chunk_strategy"], json!("heading"));
    assert_eq!(updated_base["item"]["config"]["heading_max_level"], json!(2));
}
