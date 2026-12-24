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
            sse_chunk(json!({"id":"r1","model":"qwen-coder","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"c2","type":"function","function":{"name":"analytics_query","arguments":"{\"dataset\":\"machines\",\"measures\":[\"count\"],\"dimensions\":[\"os_type\"],\"title\":\"机器 OS 分布\",\"show_to_user\":true}"}}]},"finish_reason":null}]})),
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
    let submit_hits = Arc::new(Mutex::new(0usize));
    let draft_hits = Arc::new(Mutex::new(0usize));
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

    let submit_hits_clone = Arc::clone(&submit_hits);
    let draft_hits_clone = Arc::clone(&draft_hits);
    let hits_clone = Arc::clone(&confirm_hits);
    let mock_core = spawn_router(
        Router::new()
            .route(
                "/api/v1/commands/{id}",
                get(|axum::extract::Path(id): axum::extract::Path<String>| async move {
                    Json(json!({ "command": { "id": id, "mode": "write", "batchable": false } }))
                }),
            )
            .route(
                "/api/v1/commands/machine.exec/submit",
                post(move |Json(body): Json<Value>| {
                    let hits = Arc::clone(&submit_hits_clone);
                    async move {
                        *hits.lock().unwrap() += 1;
                        assert_eq!(body["values"]["machine_code"], "win7-01");
                        assert_eq!(body["values"]["command"], "whoami");
                        Json(json!({
                            "ok": true,
                            "command_id": "machine.exec",
                            "message": "远程命令执行完成（succeeded=true）",
                            "data": {
                                "machine_code": "win7-01",
                                "succeeded": true,
                                "return_code": 0,
                                "output": "win7-01\\tester\n"
                            },
                            "summary": { "machine_code": "win7-01", "succeeded": true },
                            "cleaned": { "machine_code": "win7-01", "command": "whoami" }
                        }))
                    }
                }),
            )
            .route(
                "/api/v1/commands/actions/draft",
                post(move || {
                    let hits = Arc::clone(&draft_hits_clone);
                    async move {
                        *hits.lock().unwrap() += 1;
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
                    }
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

    assert_eq!(
        *submit_hits.lock().unwrap(),
        1,
        "bypass mode must execute write command directly via /submit"
    );
    assert_eq!(
        *draft_hits.lock().unwrap(),
        0,
        "bypass mode must NOT create approval draft cards"
    );
    assert_eq!(
        *confirm_hits.lock().unwrap(),
        0,
        "bypass mode must NOT confirm approval cards"
    );
    let detail: Value = req_hdr(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}")))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        detail["audits"].as_array().map(|a| a.is_empty()).unwrap_or(true),
        "bypass mode must not produce approval card audits: {}",
        detail["audits"]
    );
    let reqs = recorded_llm_reqs.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["reasoning_effort"], json!("xhigh"));
    let second_body = serde_json::to_string(&reqs[1]).unwrap();
    assert!(
        second_body.contains("win7-01") && second_body.contains("tester"),
        "expected bypass command stdout returned directly to LLM: {second_body}"
    );
    assert!(
        !second_body.contains("audit-bypass-1"),
        "bypass tool output must not carry approval audit card: {second_body}"
    );
}

#[tokio::test]
async fn tool_output_budget_overflow_attachment_expiry_and_context_usage() {
    let recorded_llm_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let llm_queue = Arc::new(Mutex::new(VecDeque::from(vec![
        // Turn 1 Req 1: 模型调用 capability_describe + machine.list(超大返回) + analytics_query
        [
            sse_chunk(json!({"id":"g1","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"t1","type":"function","function":{"name":"capability_describe","arguments":"{\"command_id\":\"execution.create\"}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"g1","model":"qwen-200k","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"t2","type":"function","function":{"name":"capability_invoke","arguments":"{\"command_id\":\"machine.list\",\"payload\":{}}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"g1","model":"qwen-200k","choices":[{"index":0,"delta":{"tool_calls":[{"index":2,"id":"t3","type":"function","function":{"name":"analytics_query","arguments":"{\"dataset\":\"machines\",\"measures\":[\"count\"],\"dimensions\":[\"os_type\"],\"title\":\"机器分布\"}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"g1","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":1000,"completion_tokens":80,"total_tokens":1080}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Turn 1 Req 2: 助手基于精简结果作答
        [
            sse_chunk(json!({"id":"g2","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","content":"已查看机器分布与命令参数。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"g2","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4200,"completion_tokens":40,"total_tokens":4240}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Turn 2 Req 3: 中间回合（此时 capability_describe 距最新助手回复 1 轮，仍保留）
        [
            sse_chunk(json!({"id":"g3","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","content":"第二轮回复完成。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"g3","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4400,"completion_tokens":30,"total_tokens":4430}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Turn 3 Req 4: 超过 additionalTurns=1 后，capability_describe 在发往模型时必须自动过期折叠
        [
            sse_chunk(json!({"id":"g4","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","content":"第三轮回复完成。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"g4","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3800,"completion_tokens":30,"total_tokens":3830}})),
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

    let big_opts: Vec<Value> = (0..120)
        .map(|i| json!({ "value": format!("m-{i:03}"), "label": format!("Machine-{i:03}") }))
        .collect();
    let big_enum: Vec<String> = (0..120).map(|i| format!("m-{i:03}")).collect();
    let big_machines: Vec<Value> = (0..400)
        .map(|i| {
            json!({
                "machine_code": format!("m-{i:03}"),
                "hostname": format!("win-host-{i:03}"),
                "os_type": "windows",
                "agent_status": "online",
                "extra_blob": "Z".repeat(250)
            })
        })
        .collect();

    let mock_core = spawn_router(
        Router::new()
            .route(
                "/api/v1/commands/{id}",
                get(move |axum::extract::Path(id): axum::extract::Path<String>| {
                    let opts = big_opts.clone();
                    let en = big_enum.clone();
                    async move {
                        if id == "execution.create" {
                            Json(json!({
                                "command": {
                                    "id": "execution.create",
                                    "domain": "execution",
                                    "label": "新建测试任务",
                                    "mode": "write",
                                    "batchable": true,
                                    "input_schema": {
                                        "type": "object",
                                        "properties": {
                                            "preferred_machine_code": { "type": "string", "enum": en }
                                        }
                                    }
                                },
                                "spec": {
                                    "fields": [
                                        {
                                            "key": "preferred_machine_code",
                                            "label": "指定执行机",
                                            "widget": "select",
                                            "options": opts
                                        }
                                    ],
                                    "values": { "parallelism": 1 }
                                }
                            }))
                        } else {
                            Json(json!({ "command": { "id": id, "mode": "read", "batchable": true } }))
                        }
                    }
                }),
            )
            .route(
                "/api/v1/commands/machine.list/execute",
                post(move || {
                    let items = big_machines.clone();
                    async move {
                        Json(json!({
                            "ok": true,
                            "command_id": "machine.list",
                            "data": { "total": items.len(), "items": items }
                        }))
                    }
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
                        "rows": [{ "os_type": "windows", "count": 400 }],
                        "truncated": false,
                        "chart_hint": "bar",
                        "query": { "dataset": "machines" }
                    }))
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
        tmp_dir.path().join("kb3"),
        "test-secret",
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ai_base = format!("http://{}", listener.local_addr().unwrap());
    let internal_token = "tok-budget-test".to_string();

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
            .header("X-TestX-User-Id", "u-budget")
            .header("X-TestX-Username", "tester")
            .header("X-TestX-Is-Superuser", "true")
            .header("X-TestX-Delegated-Auth", "Bearer fake-jwt")
    };

    let model: Value = req_hdr(client.post(format!("{ai_base}/api/v1/ai/admin/models")))
        .json(&json!({
            "name": "Qwen-200k",
            "provider": "openai",
            "model_type": "chat",
            "model_id": "qwen-200k",
            "base_url": format!("{llm_upstream}/v1"),
            "context_window": 200000,
            "max_tokens": 8192,
            "is_default": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let sess: Value = req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions")))
        .json(&json!({ "model_id": model["id"] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = sess["id"].as_str().unwrap().to_string();

    let wait_idle = |expected_reqs: usize| {
        let client = client.clone();
        let ai_base = ai_base.clone();
        let sid = sid.clone();
        let internal_token = internal_token.clone();
        let recorded = Arc::clone(&recorded_llm_reqs);
        async move {
            for _ in 0..80 {
                tokio::time::sleep(Duration::from_millis(50)).await;
                if recorded.lock().unwrap().len() >= expected_reqs {
                    let detail: Value = client
                        .get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}"))
                        .header("X-TestX-Internal-Token", &internal_token)
                        .header("X-TestX-User-Id", "u-budget")
                        .header("X-TestX-Username", "tester")
                        .header("X-TestX-Is-Superuser", "true")
                        .header("X-TestX-Delegated-Auth", "Bearer fake-jwt")
                        .send()
                        .await
                        .unwrap()
                        .json()
                        .await
                        .unwrap();
                    if !detail["running"].as_bool().unwrap_or(true) {
                        return detail;
                    }
                }
            }
            panic!("session did not settle after {expected_reqs} requests");
        }
    };

    // Turn 1
    req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({ "text": "查一下机器池并看看新建任务参数" }))
        .send()
        .await
        .unwrap();
    let detail1 = wait_idle(2).await;

    // 校验会话详情包含准确的 context_usage 和自动落盘的溢出附件
    assert_eq!(detail1["context_usage"]["context_window"], json!(200000));
    assert_eq!(detail1["context_usage"]["compaction_threshold"], json!(156000));
    assert!(detail1["context_usage"]["used_tokens"].as_i64().unwrap() > 0);
    let atts = detail1["attachments"].as_array().unwrap();
    assert!(
        atts.iter().any(|a| a["filename"].as_str().unwrap_or("").starts_with("tool_machine_list")),
        "expected overflow attachment saved for huge machine.list output: {atts:?}"
    );

    // 校验发往 LLM 的工具结果已瘦身、去重并裁剪
    {
        let reqs = recorded_llm_reqs.lock().unwrap();
        let msgs = reqs[1]["messages"].as_array().unwrap();
        let tool_contents: Vec<(&str, &str)> = msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| {
                (
                    m["tool_call_id"].as_str().unwrap_or(""),
                    m["content"].as_str().unwrap_or(""),
                )
            })
            .collect();
        let t1 = tool_contents.iter().find(|(id, _)| *id == "t1").unwrap().1;
        assert!(t1.contains("\"options_total\":120") && t1.contains("\"options_truncated\":true"));
        assert!(!t1.contains("\"input_schema\""));

        let t2 = tool_contents.iter().find(|(id, _)| *id == "t2").unwrap().1;
        assert!(t2.chars().count() <= 17_000, "machine.list output must be capped, got {} chars", t2.chars().count());
        assert!(t2.contains("attachment_id="), "truncated output must link overflow attachment: {t2}");

        let t3 = tool_contents.iter().find(|(id, _)| *id == "t3").unwrap().1;
        assert!(!t3.contains("\"data_view\""), "analytics_query must not duplicate data_view in LLM text: {t3}");
        let detail_cards = detail1["cards"].as_array().cloned().unwrap_or_default();
        assert!(
            !detail_cards.iter().any(|c| c["type"] == "data_view"),
            "analytics_query must NOT emit data_view card when show_to_user is omitted/false: {detail_cards:?}"
        );
    }

    // Turn 2 + Turn 3：验证 capability_describe 在超过 additionalTurns=1 后自动过期折叠
    req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({ "text": "继续第二轮" }))
        .send()
        .await
        .unwrap();
    let _ = wait_idle(3).await;

    req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({ "text": "继续第三轮" }))
        .send()
        .await
        .unwrap();
    let _ = wait_idle(4).await;

    {
        let reqs = recorded_llm_reqs.lock().unwrap();
        let msgs = reqs[3]["messages"].as_array().unwrap();
        let t1_turn3 = msgs
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == "t1")
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        assert_eq!(
            t1_turn3, "[Tool result content expired.]",
            "expected capability_describe tool result to auto-expire after additionalTurns=1"
        );
    }
}

#[tokio::test]
async fn attachment_search_list_grep_and_query_json_e2e() {
    let recorded_llm_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let llm_queue = Arc::new(Mutex::new(VecDeque::from(vec![
        // Turn 1 Req 1: 触发一个超大的 machine.list 输出，使其自动落盘为 tool_machine_list.json 附件
        [
            sse_chunk(json!({"id":"a1","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"capability_invoke","arguments":"{\"command_id\":\"machine.list\",\"payload\":{}}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"a1","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":800,"completion_tokens":40,"total_tokens":840}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Turn 1 Req 2: 调用 list_attachments + grep_attachment（跨会话）
        [
            sse_chunk(json!({"id":"a2","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c2","type":"function","function":{"name":"list_attachments","arguments":"{\"pattern\":\"tool_*.json\"}"}},{"index":1,"id":"c3","type":"function","function":{"name":"grep_attachment","arguments":"{\"pattern\":\"win-host-399\",\"filename_glob\":\"tool_*.json\",\"context_lines\":1}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"a2","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":1800,"completion_tokens":60,"total_tokens":1860}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Turn 1 Req 3: 助手先收尾（我们会拿到真实 attachment_id 后在 Turn 2 调 query_attachment_json）
        [
            sse_chunk(json!({"id":"a3","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","content":"已找到 win-host-399 对应的溢出附件。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"a3","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2100,"completion_tokens":30,"total_tokens":2130}})),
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

    let big_machines: Vec<Value> = (0..400)
        .map(|i| {
            json!({
                "machine_code": format!("m-{i:03}"),
                "hostname": format!("win-host-{i:03}"),
                "os_type": if i % 4 == 0 { "linux" } else { "windows" },
                "agent_status": if i == 399 { "offline" } else { "online" },
                "extra_blob": "Z".repeat(250)
            })
        })
        .collect();

    let mock_core = spawn_router(
        Router::new()
            .route(
                "/api/v1/commands/{id}",
                get(move |axum::extract::Path(id): axum::extract::Path<String>| async move {
                    Json(json!({
                        "command": {
                            "id": id,
                            "domain": "machine",
                            "label": "查询机器列表",
                            "mode": "read",
                            "batchable": true
                        }
                    }))
                }),
            )
            .route(
                "/api/v1/commands/{id}/execute",
                post(move || {
                    let items = big_machines.clone();
                    async move {
                        Json(json!({
                            "command_id": "machine.list",
                            "ok": true,
                            "data": { "total": 400, "items": items }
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
        tmp_dir.path().join("kb4"),
        "test-secret",
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ai_base = format!("http://{}", listener.local_addr().unwrap());
    let internal_token = "att-search-token".to_string();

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
            .header("X-TestX-User-Id", "u-search")
            .header("X-TestX-Username", "tester")
            .header("X-TestX-Is-Superuser", "true")
            .header("X-TestX-Delegated-Auth", "Bearer fake-jwt")
    };

    let model: Value = req_hdr(client.post(format!("{ai_base}/api/v1/ai/admin/models")))
        .json(&json!({
            "name": "Qwen-200k",
            "provider": "openai",
            "model_type": "chat",
            "model_id": "qwen-200k",
            "base_url": format!("{llm_upstream}/v1"),
            "context_window": 200000,
            "is_default": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let sess: Value = req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions")))
        .json(&json!({ "model_id": model["id"] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = sess["id"].as_str().unwrap().to_string();

    // Turn 1: 触发溢出 + list_attachments + grep_attachment
    req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({ "text": "查一下机器池里 win-host-399 的状态" }))
        .send()
        .await
        .unwrap();

    let mut overflow_att_id = String::new();
    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        if recorded_llm_reqs.lock().unwrap().len() >= 3 {
            let detail: Value = req_hdr(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}")))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if !detail["running"].as_bool().unwrap_or(true) {
                overflow_att_id = detail["attachments"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|a| a["filename"].as_str().unwrap_or("").starts_with("tool_machine_list"))
                    .and_then(|a| a["id"].as_str())
                    .unwrap_or("")
                    .to_string();
                break;
            }
        }
    }
    assert!(!overflow_att_id.is_empty(), "expected overflow attachment saved");

    // 校验 list_attachments 与 grep_attachment 返回给模型的精简命中结果
    {
        let reqs = recorded_llm_reqs.lock().unwrap();
        let msgs = reqs[2]["messages"].as_array().unwrap();
        let c2 = msgs
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == "c2")
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        assert!(c2.contains(&overflow_att_id) && c2.contains("tool_machine_list.json"), "list_attachments output: {c2}");

        let c3 = msgs
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == "c3")
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        assert!(c3.contains("win-host-399") && c3.contains("\"total_matches\":1"), "grep_attachment output: {c3}");
    }

    // Turn 2: 注入 query_attachment_json 调用（过滤 offline 机器 + 按 os_type 分组聚合）
    {
        let args_filter = serde_json::to_string(&json!({
            "attachment_id": overflow_att_id,
            "filters": [{ "field": "agent_status", "op": "eq", "value": "offline" }],
            "fields": ["machine_code", "hostname", "agent_status"]
        }))
        .unwrap();
        let args_group = serde_json::to_string(&json!({
            "attachment_id": overflow_att_id,
            "group_by": "os_type"
        }))
        .unwrap();
        let mut q = llm_queue.lock().unwrap();
        q.push_back([
            sse_chunk(json!({"id":"a4","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c4","type":"function","function":{"name":"query_attachment_json","arguments":args_filter}},{"index":1,"id":"c5","type":"function","function":{"name":"query_attachment_json","arguments":args_group}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"a4","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":2300,"completion_tokens":70,"total_tokens":2370}})),
            "data: [DONE]\n\n".to_string(),
        ].concat());
        q.push_back([
            sse_chunk(json!({"id":"a5","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","content":"仅 m-399 离线，共 300 台 Windows 与 100 台 Linux。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"a5","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2600,"completion_tokens":40,"total_tokens":2640}})),
            "data: [DONE]\n\n".to_string(),
        ].concat());
    }

    req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({ "text": "统计各系统机器数并找出离线机器" }))
        .send()
        .await
        .unwrap();

    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        if recorded_llm_reqs.lock().unwrap().len() >= 5 {
            let detail: Value = req_hdr(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}")))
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

    let reqs = recorded_llm_reqs.lock().unwrap();
    let msgs = reqs[4]["messages"].as_array().unwrap();
    let c4 = msgs
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == "c4")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let c4_json: Value = serde_json::from_str(c4).expect("c4 should be compact valid JSON");
    assert_eq!(c4_json["path"], json!("data.items"));
    assert_eq!(c4_json["matched_total"], json!(1));
    assert_eq!(c4_json["items"][0]["machine_code"], json!("m-399"));
    assert!(c4_json["items"][0].get("extra_blob").is_none(), "fields projection must omit extra_blob");

    let c5 = msgs
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == "c5")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let c5_json: Value = serde_json::from_str(c5).expect("c5 should be compact valid JSON");
    assert_eq!(c5_json["groups"][0], json!({ "value": "windows", "count": 300 }));
    assert_eq!(c5_json["groups"][1], json!({ "value": "linux", "count": 100 }));
}

#[tokio::test]
async fn subagent_tool_runs_isolated_child_and_enforces_readonly() {
    let recorded_llm_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let read_hits = Arc::new(Mutex::new(0usize));
    let submit_hits = Arc::new(Mutex::new(0usize));

    let llm_queue = Arc::new(Mutex::new(VecDeque::from(vec![
        // Req 0 (Parent Turn 1): 派遣只读子 Agent 排查任务
        [
            sse_chunk(json!({"id":"p1","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"sub1","type":"function","function":{"name":"subagent","arguments":"{\"role\":\"日志排查专家\",\"task\":\"排查 task-99 失败原因，注意不要改动测试机\",\"mode\":\"readonly\",\"max_turns\":4}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"p1","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":500,"completion_tokens":40,"total_tokens":540}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Req 1 (Child Turn 1): 子 Agent 调用只读 execution.get + 尝试写操作 machine.exec（后者必须被只读护栏拦截）
        [
            sse_chunk(json!({"id":"ch1","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"ct1","type":"function","function":{"name":"capability_invoke","arguments":"{\"command_id\":\"execution.get\",\"payload\":{\"task_id\":\"task-99\"}}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"ch1","model":"qwen-200k","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"ct2","type":"function","function":{"name":"capability_invoke","arguments":"{\"command_id\":\"machine.exec\",\"payload\":{\"machine_code\":\"win-1\",\"command\":\"whoami\"}}"}}]},"finish_reason":null}]})),
            sse_chunk(json!({"id":"ch1","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":400,"completion_tokens":50,"total_tokens":450}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Req 2 (Child Turn 2): 子 Agent 总结结论返回给主 Agent
        [
            sse_chunk(json!({"id":"ch2","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","content":"根因已定位：数据库连接超时（仅执行只读分析）。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"ch2","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":600,"completion_tokens":30,"total_tokens":630}})),
            "data: [DONE]\n\n".to_string(),
        ].concat(),
        // Req 3 (Parent Turn 2): 主 Agent 收到子 Agent 精炼结论后向用户作答
        [
            sse_chunk(json!({"id":"p2","model":"qwen-200k","choices":[{"index":0,"delta":{"role":"assistant","content":"经子 Agent 排查，task-99 失败原因为数据库连接超时。"},"finish_reason":null}]})),
            sse_chunk(json!({"id":"p2","model":"qwen-200k","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":700,"completion_tokens":30,"total_tokens":730}})),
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

    let read_hits_c = Arc::clone(&read_hits);
    let submit_hits_c = Arc::clone(&submit_hits);
    let mock_core = spawn_router(
        Router::new()
            .route(
                "/api/v1/commands/{id}",
                get(|axum::extract::Path(id): axum::extract::Path<String>| async move {
                    let mode = if id == "execution.get" { "read" } else { "write" };
                    Json(json!({ "command": { "id": id, "mode": mode, "batchable": false } }))
                }),
            )
            .route(
                "/api/v1/commands/execution.get/execute",
                post(move || {
                    let hits = Arc::clone(&read_hits_c);
                    async move {
                        *hits.lock().unwrap() += 1;
                        Json(json!({
                            "ok": true,
                            "data": { "id": "task-99", "status": "completed", "failed_cases": 3 }
                        }))
                    }
                }),
            )
            .route(
                "/api/v1/commands/machine.exec/submit",
                post(move || {
                    let hits = Arc::clone(&submit_hits_c);
                    async move {
                        *hits.lock().unwrap() += 1;
                        Json(json!({ "ok": true, "data": { "output": "should not run" } }))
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
        tmp_dir.path().join("kb_sub"),
        "test-secret",
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ai_base = format!("http://{}", listener.local_addr().unwrap());
    let internal_token = "tok-subagent-test".to_string();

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
            .header("X-TestX-User-Id", "u-sub")
            .header("X-TestX-Username", "tester")
            .header("X-TestX-Is-Superuser", "true")
            .header("X-TestX-Delegated-Auth", "Bearer fake-jwt")
    };

    let model: Value = req_hdr(client.post(format!("{ai_base}/api/v1/ai/admin/models")))
        .json(&json!({
            "name": "Qwen-Subagent",
            "provider": "openai",
            "model_type": "chat",
            "model_id": "qwen-200k",
            "base_url": format!("{llm_upstream}/v1"),
            "supports_reasoning": false,
            "context_window": 200000,
            "is_default": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    // 故意在 Bypass 模式下测试 readonly 子 Agent：只读护栏必须依然拦截写操作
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
    let sid = sess["id"].as_str().unwrap().to_string();

    req_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid}/prompt")))
        .json(&json!({
            "text": "帮我复杂排查 task-99",
            "permission_mode": "bypass"
        }))
        .send()
        .await
        .unwrap();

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
            && recorded_llm_reqs.lock().unwrap().len() >= 4
        {
            break;
        }
    }

    assert_eq!(*read_hits.lock().unwrap(), 1, "readonly subagent must be able to execute read commands");
    assert_eq!(*submit_hits.lock().unwrap(), 0, "readonly subagent MUST block write commands even in parent bypass mode");

    let reqs = recorded_llm_reqs.lock().unwrap();
    assert_eq!(reqs.len(), 4, "expected 2 parent LLM calls + 2 child LLM calls");

    // 验证子 Agent 工具列表中不含 subagent 和 ask_user（禁止递归嵌套与子代理弹窗）
    let child_tool_names: Vec<&str> = reqs[1]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    assert!(!child_tool_names.contains(&"subagent"), "child must not receive subagent tool");
    assert!(!child_tool_names.contains(&"ask_user"), "child must not receive ask_user tool");
    assert!(child_tool_names.contains(&"capability_invoke"));

    // 验证子 Agent 收到了只读拦截提示
    let child_req2_str = serde_json::to_string(&reqs[2]).unwrap();
    assert!(
        child_req2_str.contains("只读模式") && child_req2_str.contains("禁止执行写操作"),
        "expected readonly write block feedback in child turn 2: {child_req2_str}"
    );

    // 验证主 Agent 收到了子 Agent 的精炼总结，而非子 Agent 内部原始工具调用细节
    let parent_req2_msgs = reqs[3]["messages"].as_array().unwrap();
    let sub_tool_msg = parent_req2_msgs
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == "sub1")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    assert!(
        sub_tool_msg.contains("[子 Agent 已完成]")
            && sub_tool_msg.contains("日志排查专家")
            && sub_tool_msg.contains("数据库连接超时"),
        "expected subagent summary returned to parent: {sub_tool_msg}"
    );
}

#[tokio::test]
async fn public_session_share_link_allows_anonymous_read_export_scoped_attachment_and_revocation() {
    let mock_llm = spawn_router(Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let chunk = json!({
                "id": "chatcmpl-share",
                "object": "chat.completion.chunk",
                "model": "mock-chat",
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant", "content": "排查结论：已定位超时原因。" },
                    "finish_reason": null
                }]
            });
            let done = json!({
                "id": "chatcmpl-share",
                "object": "chat.completion.chunk",
                "model": "mock-chat",
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32 }
            });
            let body = format!("data: {chunk}\n\ndata: {done}\n\ndata: [DONE]\n\n");
            (
                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                body,
            )
        }),
    ))
    .await;

    let mock_core = spawn_router(Router::new().route(
        "/api/v1/commands/actions",
        get(|| async { Json(json!({ "items": [] })) }),
    ))
    .await;

    let tmp_dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn AiStore> = Arc::new(MemoryAiStore::new());
    let gateway = Arc::new(ModelGateway::new(Arc::clone(&store), "share-secret"));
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
        tmp_dir.path().join("kb-share"),
        "share-secret",
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ai_base = format!("http://{}", listener.local_addr().unwrap());
    let internal_token = "tok-share-e2e".to_string();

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
        attachments: Arc::clone(&attachments),
        knowledge,
        core_client,
        mcp_client: RemoteMcpClient::new(),
        internal_token: internal_token.clone(),
        secret_key: "share-secret".into(),
    });
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let owner_hdr = |rb: reqwest::RequestBuilder| {
        rb.header("X-TestX-Internal-Token", &internal_token)
            .header("X-TestX-User-Id", "owner-1")
            .header("X-TestX-Username", "alice")
            .header("X-TestX-Is-Superuser", "true")
    };
    let anon_hdr = |rb: reqwest::RequestBuilder| {
        rb.header("X-TestX-Internal-Token", &internal_token)
            .header("X-TestX-User-Id", "anonymous")
            .header("X-TestX-Username", "anonymous")
            .header("X-TestX-Is-Superuser", "false")
    };

    // 1) 创建模型与会话 A + 会话 B，并在 A 中完成一轮对话
    let model: Value = owner_hdr(client.post(format!("{ai_base}/api/v1/ai/admin/models")))
        .json(&json!({
            "name": "share-mock",
            "provider": "openai",
            "model_type": "chat",
            "model_id": "mock-chat",
            "wire_api": "chat_completions",
            "base_url": format!("{mock_llm}/v1"),
            "api_key": "sk-share",
            "is_default": true,
            "is_enabled": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let sess_a: Value = owner_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions")))
        .json(&json!({ "title": "排查登录超时记录", "model_id": model["id"] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid_a = sess_a["id"].as_str().unwrap().to_string();

    let sess_b: Value = owner_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions")))
        .json(&json!({ "title": "私有会话 B", "model_id": model["id"] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid_b = sess_b["id"].as_str().unwrap().to_string();

    owner_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid_a}/prompt")))
        .json(&json!({ "text": "为什么登录用例失败了？" }))
        .send()
        .await
        .unwrap();

    for _ in 0..60 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let detail: Value = owner_hdr(client.get(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid_a}")))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if !detail["running"].as_bool().unwrap_or(true)
            && detail["messages"].as_array().map(|a| a.len()).unwrap_or(0) >= 2
        {
            break;
        }
    }

    // 为会话 A 和 B 各存一份附件，校验跨会话隔离
    let att_a = attachments
        .save_upload("owner-1", &sid_a, "fix.patch", "text/plain", b"--- a/x\n+++ b/x\n")
        .await
        .unwrap();
    let att_b = attachments
        .save_upload("owner-1", &sid_b, "secret.txt", "text/plain", b"TOP SECRET")
        .await
        .unwrap();

    // 2) 非本人用户（非超管）不可为他人会话开启分享
    let forbid = client
        .post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid_a}/share"))
        .header("X-TestX-Internal-Token", &internal_token)
        .header("X-TestX-User-Id", "other-user")
        .header("X-TestX-Username", "bob")
        .header("X-TestX-Is-Superuser", "false")
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(forbid.status(), reqwest::StatusCode::FORBIDDEN);

    // 3) 拥有者开启分享（重复调用幂等返回同一 token）
    let sh1: Value = owner_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid_a}/share")))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tok1 = sh1["share_token"].as_str().unwrap().to_string();
    assert!(!tok1.is_empty());
    assert_eq!(sh1["share_path"], format!("/share/ai/{tok1}"));

    let sh1_again: Value = owner_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid_a}/share")))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sh1_again["share_token"], tok1);

    // 4) 匿名免鉴权读取公开分享视图、Markdown 导出与同会话附件下载
    let pub_view: Value = anon_hdr(client.get(format!("{ai_base}/api/v1/ai/public/shares/{tok1}")))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pub_view["read_only"], true);
    assert_eq!(pub_view["session"]["title"], "排查登录超时记录");
    assert_eq!(pub_view["session"]["username"], "alice");
    let msgs = pub_view["messages"].as_array().unwrap();
    assert!(msgs.iter().any(|m| m["text"].as_str().unwrap_or("").contains("已定位超时原因")));

    let export_resp = anon_hdr(client.get(format!("{ai_base}/api/v1/ai/public/shares/{tok1}/export")))
        .send()
        .await
        .unwrap();
    assert_eq!(export_resp.status(), reqwest::StatusCode::OK);
    let md = export_resp.text().await.unwrap();
    assert!(md.contains("排查登录超时记录") && md.contains("已定位超时原因"));

    let att_ok = anon_hdr(client.get(format!(
        "{ai_base}/api/v1/ai/public/shares/{tok1}/attachments/{}/content?download=1",
        att_a.id
    )))
    .send()
    .await
    .unwrap();
    assert_eq!(att_ok.status(), reqwest::StatusCode::OK);
    assert!(att_ok.text().await.unwrap().contains("+++ b/x"));

    // 跨会话附件严格隔离：用会话 A 的 share_token 无法读取会话 B 的附件
    let att_cross = anon_hdr(client.get(format!(
        "{ai_base}/api/v1/ai/public/shares/{tok1}/attachments/{}/content",
        att_b.id
    )))
    .send()
    .await
    .unwrap();
    assert_eq!(att_cross.status(), reqwest::StatusCode::NOT_FOUND);

    // 5) 重置链接后旧 token 失效、新 token 可用
    let sh2: Value = owner_hdr(client.post(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid_a}/share")))
        .json(&json!({ "regenerate": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tok2 = sh2["share_token"].as_str().unwrap().to_string();
    assert_ne!(tok2, tok1);

    let old_gone = anon_hdr(client.get(format!("{ai_base}/api/v1/ai/public/shares/{tok1}")))
        .send()
        .await
        .unwrap();
    assert_eq!(old_gone.status(), reqwest::StatusCode::NOT_FOUND);

    let new_ok = anon_hdr(client.get(format!("{ai_base}/api/v1/ai/public/shares/{tok2}")))
        .send()
        .await
        .unwrap();
    assert_eq!(new_ok.status(), reqwest::StatusCode::OK);

    // 6) 停止分享后新 token 立即失效
    let rev = owner_hdr(client.delete(format!("{ai_base}/api/v1/ai/workspace/sessions/{sid_a}/share")))
        .send()
        .await
        .unwrap();
    assert_eq!(rev.status(), reqwest::StatusCode::OK);

    let after_revoke = anon_hdr(client.get(format!("{ai_base}/api/v1/ai/public/shares/{tok2}")))
        .send()
        .await
        .unwrap();
    assert_eq!(after_revoke.status(), reqwest::StatusCode::NOT_FOUND);
}
