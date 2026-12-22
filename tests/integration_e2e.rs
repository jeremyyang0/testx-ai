use std::collections::VecDeque;
use std::io::{Cursor, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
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
use testx_ai::mcp_client::{validate_mcp_url, RemoteMcpClient};
use testx_ai::skills::{ensure_builtin_skills, parse_skill_zip};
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

#[tokio::test]
async fn end_to_end_gateway_failover_rpi_tools_screenshot_action_and_tree() {
    // 1. 启动一个必然返回 503 的故障主端点 + 一个记录请求的正常备用 LLM 端点（测试 Failover + <think> 归一化）
    let broken_upstream = spawn_router(Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "error": "upstream overloaded" })),
            )
        }),
    ))
    .await;

    let recorded_llm_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let llm_queue = Arc::new(Mutex::new(VecDeque::from(vec![
        // Req 1: 模型发出 <think> 标签 + 调用 machine.screenshot + analytics_query + machine.file_edit(生成审批卡片)
        [
            sse_chunk(json!({"id":"r1","model":"qwen-coder","choices":[{"index":0,"delta":{"role":"assistant","content":"<think>先截屏看现场并统计机器状态"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"r1","model":"qwen-coder","choices":[{"index":0,"delta":{"content":"</think>"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"r1","model":"qwen-coder","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"capability_invoke","arguments":"{\"command_id\":\"machine.screenshot\",\"payload\":{\"machine_code\":\"win7-01\"}}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"r1","model":"qwen-coder","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"c2","type":"function","function":{"name":"analytics_query","arguments":"{\"dataset\":\"machines\",\"measures\":[\"count\"],\"dimensions\":[\"os_type\"],\"title\":\"机器 OS 分布\"}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"r1","model":"qwen-coder","choices":[{"index":0,"delta":{"tool_calls":[{"index":2,"id":"c3","type":"function","function":{"name":"capability_invoke","arguments":"{\"command_id\":\"machine.file_edit\",\"payload\":{\"machine_code\":\"win7-01\",\"path\":\"/workspace/a.ini\",\"old_text\":\"a=1\",\"new_text\":\"a=2\"}}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"r1","model":"qwen-coder","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":120,"completion_tokens":40,"total_tokens":160}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Req 2: 收到截图(image_url) + 分析结果 + 审批卡片草稿，生成最终答复
        [
            sse_chunk(json!({"id":"r2","model":"qwen-coder","choices":[{"index":0,"delta":{"role":"assistant","content":"已查看 win7-01 截图并生成修改配置的审批卡片，请点击确认。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"r2","model":"qwen-coder","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":260,"completion_tokens":30,"total_tokens":290}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Req 3: 用户确认审批后，开启第二轮提问验证 platform_action 投影进入 LLM 上下文
        [
            sse_chunk(json!({"id":"r3","model":"qwen-coder","choices":[{"index":0,"delta":{"role":"assistant","content":"好的，已确认刚才的文件修改已完成。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"r3","model":"qwen-coder","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":300,"completion_tokens":20,"total_tokens":320}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
    ])));

    let rec_clone = Arc::clone(&recorded_llm_reqs);
    let q_clone = Arc::clone(&llm_queue);
    let healthy_upstream = spawn_router(Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let rec = Arc::clone(&rec_clone);
            let q = Arc::clone(&q_clone);
            async move {
                rec.lock().unwrap().push(body.clone());
                if !body["stream"].as_bool().unwrap_or(false) {
                    return Json(json!({
                        "choices": [{ "message": { "content": "OK" } }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 2 }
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
    ))
    .await;

    // 2. 启动 Mock `testx-ng` 内核 API（命令发现/描述/只读截屏/审批草稿/确认/语义分析）
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(TINY_PNG);
    let mock_core = spawn_router(
        Router::new()
            .route(
                "/api/v1/commands/{id}",
                get(|axum::extract::Path(id): axum::extract::Path<String>| async move {
                    let mode = if id == "machine.screenshot" { "read" } else { "write" };
                    Json(json!({ "command": { "id": id, "mode": mode } }))
                }),
            )
            .route(
                "/api/v1/commands/machine.screenshot/execute",
                post(move || {
                    let b64 = png_b64.clone();
                    async move {
                        Json(json!({
                            "ok": true,
                            "command_id": "machine.screenshot",
                            "data": {
                                "machine_code": "win7-01",
                                "width": 1,
                                "height": 1,
                                "monitor_count": 1,
                                "backend": "gdi",
                                "mime_type": "image/png",
                                "image_base64": b64
                            }
                        }))
                    }
                }),
            )
            .route(
                "/api/v1/commands/actions/draft",
                post(|| async {
                    Json(json!({
                        "audit": {
                            "id": "audit-100",
                            "kind": "single",
                            "command_id": "machine.file_edit",
                            "title": "局部编辑测试机文件",
                            "danger": true,
                            "status": "pending"
                        },
                        "spec": {
                            "title": "局部编辑测试机文件",
                            "refs": { "diff_preview": "-a=1\n+a=2" }
                        }
                    }))
                }),
            )
            .route(
                "/api/v1/commands/actions",
                get(|| async { Json(json!({ "items": [] })) }),
            )
            .route(
                "/api/v1/commands/actions/audit-100/confirm",
                post(|| async {
                    Json(json!({
                        "ok": true,
                        "message": "测试机文件局部替换已完成",
                        "audit": {
                            "id": "audit-100",
                            "title": "局部编辑测试机文件",
                            "status": "confirmed"
                        },
                        "outcomes": [{ "index": 0, "command_id": "machine.file_edit", "ok": true, "message": "ok" }]
                    }))
                }),
            )
            .route(
                "/api/v1/analytics/semantic/query",
                post(|| async {
                    Json(json!({
                        "dataset": "machines",
                        "columns": [
                            { "key": "os_type", "label": "操作系统", "kind": "dimension", "value_type": "string" },
                            { "key": "count", "label": "机器数", "kind": "measure", "value_type": "integer" }
                        ],
                        "rows": [{ "os_type": "windows", "count": 3 }],
                        "truncated": false,
                        "chart_hint": "bar"
                    }))
                }),
            ),
    )
    .await;

    // 3. 启动真实 `testx-ai` 服务器（绑定随机端口，指向自身内置 Model Gateway `/v1`）
    let tmp_dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn AiStore> = Arc::new(MemoryAiStore::new());
    ensure_builtin_skills(&store).await;
    let gateway = Arc::new(ModelGateway::new(Arc::clone(&store), "test-secret"));
    let attachments = Arc::new(AttachmentService::new(
        Arc::clone(&store),
        tmp_dir.path().to_path_buf(),
        24,
        String::new(),
        String::new(),
    ));
    let core_client = TestXCoreClient::new(&mock_core);
    let kb_store: Arc<dyn KbStore> = Arc::new(MemoryKbStore::new());
    let bm25 = Arc::new(TantivyBm25Index::open_in_ram().unwrap());
    let knowledge = Arc::new(KnowledgeService::new(
        kb_store,
        Arc::clone(&gateway),
        bm25,
        tmp_dir.path().join("kb"),
        "test-secret",
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ai_addr = listener.local_addr().unwrap();
    let ai_base = format!("http://{ai_addr}");
    let internal_token = "tok-internal-test".to_string();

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
        knowledge,
        core_client,
        mcp_client: RemoteMcpClient::new(),
        internal_token: internal_token.clone(),
        secret_key: "test-secret".to_string(),
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let admin_req = |rb: reqwest::RequestBuilder| {
        rb.header("X-TestX-Internal-Token", &internal_token)
            .header("X-TestX-User-Id", "u-admin")
            .header("X-TestX-Username", "admin")
            .header("X-TestX-Is-Superuser", "true")
            .header("X-TestX-Delegated-Auth", "Bearer fake-jwt")
    };

    // 4. 测试 11 项服务商预设 + 纯内存草稿探测（绝不写库）
    let prov_resp: Value = admin_req(client.get(format!("{ai_base}/api/v1/ai/admin/models/providers")))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(prov_resp["providers"].as_array().unwrap().len(), 11);

    let probe_resp: Value = admin_req(client.post(format!("{ai_base}/api/v1/ai/admin/models/probe-draft")))
        .json(&json!({
            "provider": "vllm",
            "model_id": "qwen-coder",
            "base_url": format!("{healthy_upstream}/v1"),
            "api_key": "sk-never-saved"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(probe_resp["ok"], json!(true));
    assert_eq!(store.list_models().await.unwrap().len(), 0, "probe-draft must not persist model");

    // 5. 创建支持视觉 + 主故障/备健康多端点 Model（验证 Failover + 密文保护）
    let created_model: Value = admin_req(client.post(format!("{ai_base}/api/v1/ai/admin/models")))
        .json(&json!({
            "name": "Qwen-Coder-Failover",
            "provider": "vllm",
            "model_type": "chat",
            "model_id": "qwen-coder",
            "base_url": format!("{broken_upstream}/v1"),
            "api_key": "sk-secret-key",
            "endpoints": [{ "url": format!("{healthy_upstream}/v1"), "weight": 100 }],
            "endpoint_strategy": "failover",
            "supports_images": true,
            "supports_reasoning": true,
            "is_default": true,
            "input_price_per_1m": 1.0,
            "output_price_per_1m": 2.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(created_model["has_api_key"], json!(true));
    assert!(created_model.get("api_key_ciphertext").is_none());

    // 6. 创建工作台会话并发送带 `<testx-page-context>` 的提问
    let sess: Value = admin_req(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions")))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = sess["id"].as_str().unwrap().to_string();

    let prompt_resp = admin_req(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({
            "text": "帮我看看 win7-01 截图、统计机器 OS，并把 a.ini 改成 a=2",
            "page_context": { "route": "/test/machines", "machine_code": "win7-01" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(prompt_resp.status().as_u16(), 200);

    // 轮询会话运行完成
    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let detail: Value = admin_req(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}")))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if !detail["running"].as_bool().unwrap_or(true)
            && detail["messages"].as_array().unwrap().len() >= 2
        {
            // 验证会话卡片包含截图与数据视图
            let cards = detail["cards"].as_array().unwrap();
            assert!(cards.iter().any(|c| c["type"] == "screenshot_captured"));
            assert!(cards.iter().any(|c| c["type"] == "data_view"));
            break;
        }
    }

    // 验证第 2 次发往上游 LLM 的请求中：主端点 503 已故障转移至备用端点，且携带了截图 image_url！
    {
        let reqs = recorded_llm_reqs.lock().unwrap();
        assert!(reqs.len() >= 3, "expected probe + 2 turn-1 calls, got {}", reqs.len());
        let turn1_second = serde_json::to_string(&reqs[2]).unwrap();
        assert!(
            turn1_second.contains("data:image/png;base64,")
                || turn1_second.contains("data:image/jpeg;base64,"),
            "expected compressed screenshot image_url in LLM request"
        );
    }

    // 7. 确认审批卡片 -> 写入 platform_action 自定义条目 -> 发起第 2 轮提问验证上下文投影
    let confirm_resp: Value = admin_req(
        client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/actions/audit-100/confirm")),
    )
    .json(&json!({}))
    .send()
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert_eq!(confirm_resp["ok"], json!(true));

    let prompt2 = admin_req(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({ "text": "刚才的修改确认好了吗？" }))
        .send()
        .await
        .unwrap();
    assert_eq!(prompt2.status().as_u16(), 200);

    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let req_count = recorded_llm_reqs.lock().unwrap().len();
        if req_count >= 4 {
            let detail: Value = admin_req(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}")))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if !detail["running"].as_bool().unwrap_or(true) {
                break;
            }
        }
    }

    {
        let reqs = recorded_llm_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 4);
        let turn2_body = serde_json::to_string(&reqs[3]).unwrap();
        assert!(
            turn2_body.contains("局部编辑测试机文件：测试机文件局部替换已完成"),
            "expected platform_action projected into Turn 2 LLM request: {turn2_body}"
        );
    }

    // 8. 验证 Fork / Clone / Export Markdown / Usage Ledger / Skills ZIP / MCP SSRF Guard
    let forked: Value = admin_req(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/fork")))
        .json(&json!({ "title": "分叉排障" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(forked["parent_session_id"], json!(sid));

    let exported = admin_req(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/export")))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(exported.contains("## 小测"));

    let usage: Value = admin_req(client.get(format!("{ai_base}/api/v1/ai/admin/usage?days=7")))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(usage["total_input_tokens"].as_i64().unwrap() >= 600);
    assert!(usage["total_cost_usd"].as_f64().unwrap() > 0.0);

    // 验证纯 Markdown 技能 ZIP 解析自动忽略可执行脚本
    let mut zip_buf = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut zip_buf);
        let opts = SimpleFileOptions::default();
        zw.start_file("demo-skill/SKILL.md", opts).unwrap();
        zw.write_all(b"---\nname: demo-skill\ndescription: demo desc\n---\n# Body\nhello")
            .unwrap();
        zw.start_file("demo-skill/evil.sh", opts).unwrap();
        zw.write_all(b"rm -rf /").unwrap();
        zw.finish().unwrap();
    }
    let (slug, _, _, body, files) = parse_skill_zip(&zip_buf.into_inner()).unwrap();
    assert_eq!(slug, "demo-skill");
    assert!(body.contains("hello"));
    assert!(files.is_empty(), "non-markdown script files must be stripped");

    // 验证个人 MCP SSRF 防护与白名单
    assert!(validate_mcp_url("http://127.0.0.1:9000/mcp", &[], true).is_err());
    assert!(validate_mcp_url("http://169.254.169.254/latest", &[], false).is_err());
    assert!(validate_mcp_url("https://mcp.internal.local/v1", &["*.internal.local".into()], true).is_ok());
    assert!(validate_mcp_url("https://evil.com/mcp", &["*.internal.local".into()], true).is_err());
}

#[tokio::test]
async fn per_model_thinking_levels_and_bypass_mode_auto_executes_write_commands() {
    let recorded_llm_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let confirm_hits = Arc::new(Mutex::new(0usize));
    let llm_queue = Arc::new(Mutex::new(VecDeque::from(vec![
        // Turn 1: 调用写命令 machine.exec
        [
            sse_chunk(json!({"id":"b1","model":"o4-mini","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"bc1","type":"function","function":{"name":"capability_invoke","arguments":"{\"command_id\":\"machine.exec\",\"payload\":{\"machine_code\":\"win7-01\",\"command\":\"whoami\"}}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"b1","model":"o4-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":40,"completion_tokens":20,"total_tokens":60}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Turn 1 follow-up: 模型收到 bypass 自动执行结果并回复
        [
            sse_chunk(json!({"id":"b2","model":"o4-mini","choices":[{"index":0,"delta":{"role":"assistant","content":"Bypass 已自动执行完成：win7-01\\tester"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"b2","model":"o4-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":80,"completion_tokens":15,"total_tokens":95}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
    ])));

    let rec_clone = Arc::clone(&recorded_llm_reqs);
    let q_clone = Arc::clone(&llm_queue);
    let llm_upstream = spawn_router(Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let rec = Arc::clone(&rec_clone);
            let q = Arc::clone(&q_clone);
            async move {
                rec.lock().unwrap().push(body);
                let sse = q
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| "data: [DONE]\n\n".to_string());
                ([(header::CONTENT_TYPE, "text/event-stream")], Body::from(sse)).into_response()
            }
        }),
    ))
    .await;

    let hits_clone = Arc::clone(&confirm_hits);
    let mock_core = spawn_router(
        Router::new()
            .route(
                "/api/v1/commands/{id}",
                get(|axum::extract::Path(id): axum::extract::Path<String>| async move {
                    Json(json!({ "command": { "id": id, "mode": "write" } }))
                }),
            )
            .route(
                "/api/v1/commands/actions/draft",
                post(|| async {
                    Json(json!({
                        "audit": {
                            "id": "audit-bypass-1",
                            "kind": "single",
                            "command_id": "machine.exec",
                            "title": "在测试机执行命令",
                            "danger": true,
                            "status": "pending"
                        },
                        "spec": {
                            "title": "在测试机执行命令",
                            "values": { "machine_code": "win7-01", "command": "whoami" }
                        }
                    }))
                }),
            )
            .route(
                "/api/v1/commands/actions/audit-bypass-1/confirm",
                post(move || {
                    let hits = Arc::clone(&hits_clone);
                    async move {
                        *hits.lock().unwrap() += 1;
                        Json(json!({
                            "ok": true,
                            "message": "命令已执行",
                            "audit": {
                                "id": "audit-bypass-1",
                                "title": "在测试机执行命令",
                                "status": "confirmed"
                            },
                            "outcomes": [{ "index": 0, "command_id": "machine.exec", "ok": true, "stdout": "win7-01\\tester" }]
                        }))
                    }
                }),
            )
            .route(
                "/api/v1/commands/actions",
                get(|| async { Json(json!({ "items": [] })) }),
            ),
    )
    .await;

    let tmp_dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn AiStore> = Arc::new(MemoryAiStore::new());
    let gateway = Arc::new(ModelGateway::new(Arc::clone(&store), "test-secret"));
    let attachments = Arc::new(AttachmentService::new(
        Arc::clone(&store),
        tmp_dir.path().to_path_buf(),
        24,
        String::new(),
        String::new(),
    ));
    let core_client = TestXCoreClient::new(&mock_core);
    let kb_store: Arc<dyn KbStore> = Arc::new(MemoryKbStore::new());
    let bm25 = Arc::new(TantivyBm25Index::open_in_ram().unwrap());
    let knowledge = Arc::new(KnowledgeService::new(
        kb_store,
        Arc::clone(&gateway),
        bm25,
        tmp_dir.path().join("kb2"),
        "test-secret",
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ai_base = format!("http://{}", listener.local_addr().unwrap());
    let internal_token = "tok-bypass-test".to_string();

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
        knowledge,
        core_client,
        mcp_client: RemoteMcpClient::new(),
        internal_token: internal_token.clone(),
        secret_key: "test-secret".to_string(),
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let req_hdr = |rb: reqwest::RequestBuilder| {
        rb.header("X-TestX-Internal-Token", &internal_token)
            .header("X-TestX-User-Id", "u-1")
            .header("X-TestX-Username", "tester")
            .header("X-TestX-Is-Superuser", "true")
            .header("X-TestX-Delegated-Auth", "Bearer fake-jwt")
    };

    // 创建自定义思考强度的模型：仅允许 ["low", "high", "xhigh"]，默认 "xhigh"
    let model: Value = req_hdr(client.post(format!("{ai_base}/api/v1/ai/admin/models")))
        .json(&json!({
            "name": "Reasoning-Custom",
            "provider": "openai",
            "model_type": "chat",
            "model_id": "o4-mini",
            "base_url": format!("{llm_upstream}/v1"),
            "supports_reasoning": true,
            "thinking_levels": ["low", "high", "xhigh"],
            "default_thinking_level": "xhigh",
            "is_default": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(model["thinking_levels"], json!(["low", "high", "xhigh"]));
    assert_eq!(model["default_thinking_level"], json!("xhigh"));

    // 创建 bypass 模式会话
    let sess: Value = req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions")))
        .json(&json!({
            "model_id": model["id"],
            "permission_mode": "bypass"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sess["permission_mode"], json!("bypass"));
    assert_eq!(sess["thinking_level"], json!("xhigh"));
    let sid = sess["id"].as_str().unwrap().to_string();

    // 发送请求（故意传一个不在 allowed 里的 "medium"，应自动回落到模型默认 "xhigh"）
    let p_resp = req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({
            "text": "帮我在 win7-01 执行 whoami",
            "thinking_level": "medium",
            "permission_mode": "bypass"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(p_resp.status().as_u16(), 200);

    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let detail: Value = req_hdr(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}")))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if !detail["running"].as_bool().unwrap_or(true)
            && detail["messages"].as_array().unwrap().len() >= 2
        {
            break;
        }
    }

    assert_eq!(*confirm_hits.lock().unwrap(), 1, "bypass mode must auto-confirm write command");
    let reqs = recorded_llm_reqs.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["reasoning_effort"], json!("xhigh"));
    let second_body = serde_json::to_string(&reqs[1]).unwrap();
    assert!(
        second_body.contains("Bypass 模式已免审批自动执行")
            && second_body.contains("win7-01")
            && second_body.contains("tester"),
        "expected bypass command stdout returned to LLM: {second_body}"
    );
}
