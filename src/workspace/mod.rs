//! 智测工作台编排引擎（封装 `rpi-harness::AgentHarness` + 内存 SSE RingBuffer + PostgreSQL 会话树）。
//!
//! 关键设计：
//! - 每次对话运行通过 `AgentHarness` 驱动，流式思考/正文/工具事件走内存 `broadcast` + 512 帧环形缓冲（支持断线 `?after_seq=` 追帧），
//!   仅在条目/检查点落入 `ai.session_mutations`，彻底消除流式写库放大；
//! - 支持运行中 `steer` 引导、竞态安全 `abort` 退回未送达引导、`ask_user` 异步挂起与恢复；
//! - 写操作审批确认/取消后写入 `platform_action` 自定义条目，经 `entry_projectors` 自动投影进下一轮 LLM 上下文；
//! - 支持会话树查看、回溯（`navigate_tree`）、分叉（`fork`）、克隆（`clone`）、压缩与 Markdown 导出。

pub mod tools;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use chrono::Utc;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use rpi_agent::events::{AgentEmitter, AgentEvent};
use rpi_agent::message::AgentMessage;
use rpi_ai::model::{
    MaxTokensField, OpenaiCompletionsCompat, OpenaiResponsesCompat, OpenaiThinkingFormat,
    StreamingProtocolCompat,
};
use rpi_ai::providers::openai_completions::OpenAiCompletionsProvider;
use rpi_ai::providers::openai_responses::OpenAiResponsesProvider;
use rpi_ai::types::{
    Api, AssistantMessageEvent, Content, ImageContent, ImageContentType, InputModality,
    ThinkingLevel, UserContent, UserMessage, UserRole,
};
use rpi_ai::{Model, Provider};
use rpi_harness::agent_harness::{AgentHarness, AgentLane, CompactionOutcome, HarnessRunOutcome};
use rpi_harness::session::context::CustomEntryContextMessageProjector;
use rpi_harness::session::session::Session;
use rpi_harness::session::types::{Entry, ForkOptions, SessionStorage};
use rpi_harness::types::{AgentHarnessOptions, HarnessTool, ToolReplay};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{broadcast, oneshot, Mutex};
use uuid::Uuid;

use crate::attachments::AttachmentService;
use crate::domain::{
    normalize_default_thinking_level, normalize_permission_mode, normalize_thinking_levels,
    AiModelRecord, AiSessionRecord, RequestIdentity,
};
use crate::gateway::presets::resolve_compat;
use crate::gateway::vision::compress_image_bytes;
use crate::gateway::ModelGateway;
use crate::mcp_client::RemoteMcpClient;
use crate::session_store::DbSessionStorage;
use crate::skills::{render_skills_index, resolve_active_skills};
use crate::store::AiStore;
use crate::testx_client::TestXCoreClient;
use crate::workspace::tools::{
    AnalyticsMetaTool, AnalyticsQueryTool, AskUserTool, CapabilityDescribeTool,
    CapabilityInvokeTool, CapabilitySearchTool, LoadSkillTool, ReadAttachmentTool,
    ToolRuntimeContext,
};

const RING_BUFFER_CAPACITY: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamEvent {
    pub seq: u64,
    pub event: String,
    pub data: Value,
    pub timestamp: i64,
}

pub struct SessionHub {
    seq: AtomicU64,
    running: AtomicBool,
    tx: broadcast::Sender<StreamEvent>,
    ring: StdMutex<VecDeque<StreamEvent>>,
    active_harness: Mutex<Option<AgentHarness>>,
    pending_ui: Arc<Mutex<HashMap<String, oneshot::Sender<Value>>>>,
    /// 记录当前回合附加在会话上的非消息 UI 卡片（审批卡片 / 数据视图 / 截图），供页面刷新后快速呈现
    ephemeral_cards: StdMutex<Vec<Value>>,
}

impl SessionHub {
    fn new() -> Self {
        let (tx, _) = broadcast::channel(256);
        Self {
            seq: AtomicU64::new(0),
            running: AtomicBool::new(false),
            tx,
            ring: StdMutex::new(VecDeque::with_capacity(RING_BUFFER_CAPACITY)),
            active_harness: Mutex::new(None),
            pending_ui: Arc::new(Mutex::new(HashMap::new())),
            ephemeral_cards: StdMutex::new(Vec::new()),
        }
    }

    pub fn emit(&self, event: &str, data: Value) -> u64 {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ev = StreamEvent {
            seq,
            event: event.to_string(),
            data: data.clone(),
            timestamp: Utc::now().timestamp_millis(),
        };
        if matches!(event, "data_view" | "screenshot_captured") {
            let mut cards = self.ephemeral_cards.lock().unwrap();
            cards.push(json!({ "type": event, "data": data, "timestamp": ev.timestamp }));
            if cards.len() > 64 {
                cards.remove(0);
            }
        }
        {
            let mut ring = self.ring.lock().unwrap();
            if ring.len() >= RING_BUFFER_CAPACITY {
                ring.pop_front();
            }
            ring.push_back(ev.clone());
        }
        let _ = self.tx.send(ev);
        seq
    }

    pub fn subscribe(&self, after_seq: u64) -> (Vec<StreamEvent>, broadcast::Receiver<StreamEvent>) {
        let rx = self.tx.subscribe();
        let replay: Vec<StreamEvent> = self
            .ring
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.seq > after_seq)
            .cloned()
            .collect();
        (replay, rx)
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    pub fn cards_snapshot(&self) -> Vec<Value> {
        self.ephemeral_cards.lock().unwrap().clone()
    }
}

struct HubEmitter {
    hub: Arc<SessionHub>,
}

impl HubEmitter {
    fn forward(&self, ev: &AgentEvent) {
        match ev {
            AgentEvent::AgentStart => {
                self.hub.emit("agent_start", json!({}));
            }
            AgentEvent::TurnStart => {
                self.hub.emit("turn_start", json!({}));
            }
            AgentEvent::MessageUpdate {
                assistant_message_event,
                ..
            } => match &**assistant_message_event {
                AssistantMessageEvent::ThinkingDelta { delta, .. } => {
                    self.hub.emit("thinking_delta", json!({ "delta": delta }));
                }
                AssistantMessageEvent::TextDelta { delta, .. } => {
                    self.hub.emit("text_delta", json!({ "delta": delta }));
                }
                _ => {}
            },
            AgentEvent::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
                ..
            } => {
                self.hub.emit(
                    "tool_start",
                    json!({
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "args": args,
                    }),
                );
            }
            AgentEvent::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                is_error,
                ..
            } => {
                self.hub.emit(
                    "tool_end",
                    json!({
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "is_error": is_error,
                    }),
                );
            }
            AgentEvent::TurnEnd { .. } => {
                self.hub.emit("turn_end", json!({}));
            }
            AgentEvent::AgentEnd { .. } => {
                self.hub.emit("agent_end", json!({}));
            }
            _ => {}
        }
    }
}

impl AgentEmitter for HubEmitter {
    fn emit(
        &self,
        event: AgentEvent,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
        self.forward(&event);
        Box::pin(async {})
    }
    fn try_emit(&self, event: AgentEvent) {
        self.forward(&event);
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PromptRequest {
    pub text: String,
    #[serde(default)]
    pub attachment_ids: Vec<String>,
    #[serde(default)]
    pub page_context: Option<Value>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub thinking_level: Option<String>,
    #[serde(default)]
    pub permission_mode: Option<String>,
}

pub struct WorkspaceOrchestrator {
    pub store: Arc<dyn AiStore>,
    pub gateway: Arc<ModelGateway>,
    pub core_client: TestXCoreClient,
    pub mcp_client: RemoteMcpClient,
    pub attachments: Arc<AttachmentService>,
    gateway_base_url: String,
    internal_token: String,
    hubs: StdMutex<HashMap<String, Arc<SessionHub>>>,
}

impl WorkspaceOrchestrator {
    pub fn new(
        store: Arc<dyn AiStore>,
        gateway: Arc<ModelGateway>,
        core_client: TestXCoreClient,
        attachments: Arc<AttachmentService>,
        gateway_base_url: String,
        internal_token: String,
    ) -> Self {
        Self {
            store,
            gateway,
            core_client,
            mcp_client: RemoteMcpClient::new(),
            attachments,
            gateway_base_url: gateway_base_url.trim_end_matches('/').to_string(),
            internal_token,
            hubs: StdMutex::new(HashMap::new()),
        }
    }

    pub fn hub_for(&self, session_id: &str) -> Arc<SessionHub> {
        let mut guard = self.hubs.lock().unwrap();
        guard
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(SessionHub::new()))
            .clone()
    }

    pub fn remove_hub(&self, session_id: &str) {
        self.hubs.lock().unwrap().remove(session_id);
    }

    pub async fn get_session_detail(
        &self,
        session: &AiSessionRecord,
        auth: Option<&str>,
    ) -> Result<Value, String> {
        let storage = DbSessionStorage::load_or_new(
            Arc::clone(&self.store),
            &session.id,
            session.created_at.timestamp_millis(),
        )
        .await
        .map_err(|e| format!("加载会话树失败: {e}"))?;

        let (messages, tree_nodes, active_leaf) = project_session_view(&storage).await?;
        let hub = self.hub_for(&session.id);

        let audits = self
            .core_client
            .list_session_audits(auth, &session.id)
            .await
            .ok()
            .and_then(|v| v.get("items").cloned())
            .unwrap_or_else(|| json!([]));

        let attachments = self
            .store
            .list_attachments(&session.user_id, &session.id)
            .await
            .unwrap_or_default();

        Ok(json!({
            "session": session,
            "running": hub.is_running(),
            "active_leaf_id": active_leaf,
            "messages": messages,
            "tree": tree_nodes,
            "audits": audits,
            "cards": hub.cards_snapshot(),
            "attachments": attachments,
        }))
    }

    /// 启动新一轮对话（立即返回 `accepted`，实际推理与工具执行在后台异步流式推进）。
    pub async fn start_prompt(
        self: &Arc<Self>,
        session: AiSessionRecord,
        ident: RequestIdentity,
        req: PromptRequest,
    ) -> Result<Value, String> {
        let hub = self.hub_for(&session.id);
        if hub
            .running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err("当前会话正在运行中，请等待完成、发送引导 (steer) 或中止 (abort)".to_string());
        }

        // 解析所选模型与默认配置
        let agent_cfg = self.store.get_agent_config().await.unwrap_or_default();
        let proj_opt = match session.project_id.as_deref() {
            Some(pid) if !pid.is_empty() => self.store.get_project(pid).await.ok(),
            _ => None,
        };
        let requested_model = req
            .model_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or(session.model_id.as_deref())
            .or_else(|| proj_opt.as_ref().and_then(|p| p.default_model_id.as_deref()))
            .or(agent_cfg.default_model_id.as_deref());

        let model_rec = match self.gateway.resolve_chat_model(requested_model).await {
            Ok(m) => m,
            Err(e) => {
                hub.running.store(false, Ordering::SeqCst);
                return Err(e);
            }
        };

        let allowed_levels =
            normalize_thinking_levels(&model_rec.thinking_levels, model_rec.supports_reasoning);
        let candidate_thinking = req
            .thinking_level
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                if session.thinking_level.trim().is_empty() {
                    None
                } else {
                    Some(session.thinking_level.as_str())
                }
            })
            .unwrap_or(&model_rec.default_thinking_level);
        let thinking_str = if !model_rec.supports_reasoning {
            "off".to_string()
        } else if allowed_levels
            .iter()
            .any(|lvl| lvl.eq_ignore_ascii_case(candidate_thinking.trim()))
        {
            candidate_thinking.trim().to_ascii_lowercase()
        } else {
            normalize_default_thinking_level(
                &model_rec.default_thinking_level,
                &allowed_levels,
                model_rec.supports_reasoning,
            )
        };

        let permission_mode = normalize_permission_mode(
            req.permission_mode
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| {
                    if session.permission_mode.trim().is_empty() {
                        &agent_cfg.default_permission_mode
                    } else {
                        &session.permission_mode
                    }
                }),
        );

        // 若是新会话的默认标题，自动以首条提问前 28 字命名
        let mut updated_session = session.clone();
        if updated_session.title.trim().is_empty() || updated_session.title == "新对话" {
            let auto_title: String = req.text.trim().chars().take(28).collect();
            if !auto_title.is_empty() {
                updated_session.title = auto_title;
            }
        }
        updated_session.model_id = Some(model_rec.id.clone());
        updated_session.thinking_level = thinking_str.clone();
        updated_session.permission_mode = permission_mode;
        updated_session.message_count += 1;
        let _ = self.store.upsert_session(updated_session.clone()).await;

        let orch = Arc::clone(self);
        let run_id = Uuid::new_v4().to_string();
        let run_id_ret = run_id.clone();
        let hub_bg = Arc::clone(&hub);

        tokio::spawn(async move {
            let outcome = orch
                .execute_turn(
                    updated_session,
                    ident,
                    req,
                    model_rec,
                    agent_cfg,
                    proj_opt,
                    thinking_str,
                    Arc::clone(&hub_bg),
                    run_id.clone(),
                )
                .await;
            *hub_bg.active_harness.lock().await = None;
            hub_bg.running.store(false, Ordering::SeqCst);
            match outcome {
                Ok(summary) => {
                    hub_bg.emit(
                        "run_completed",
                        json!({ "run_id": run_id, "outcome": summary }),
                    );
                }
                Err(err) => {
                    hub_bg.emit(
                        "run_error",
                        json!({ "run_id": run_id, "message": err }),
                    );
                }
            }
        });

        Ok(json!({
            "accepted": true,
            "run_id": run_id_ret,
            "session_id": session.id,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_turn(
        &self,
        session_rec: AiSessionRecord,
        ident: RequestIdentity,
        req: PromptRequest,
        model_rec: AiModelRecord,
        agent_cfg: crate::domain::WorkspaceAgentConfig,
        proj_opt: Option<crate::domain::WorkspaceProject>,
        thinking_str: String,
        hub: Arc<SessionHub>,
        _run_id: String,
    ) -> Result<Value, String> {
        let storage = DbSessionStorage::load_or_new(
            Arc::clone(&self.store),
            &session_rec.id,
            session_rec.created_at.timestamp_millis(),
        )
        .await
        .map_err(|e| format!("加载会话存储失败: {e}"))?;
        let has_existing = storage.history_revision().await.unwrap_or(0) > 0;
        let rpi_session = Session::new(Arc::new(storage.clone()), None);

        // 1. 构造 rpi-ai Model + Provider（统一路由至本机内置 Model Gateway `/v1`）
        let rpi_model = build_rpi_model(&model_rec, &self.gateway_base_url);
        let provider = build_gateway_provider(
            &model_rec,
            rpi_model.clone(),
            &self.internal_token,
            &ident,
            &session_rec,
            &thinking_str,
        )?;

        // 2. 组装活动技能与系统提示词
        let active_skills =
            resolve_active_skills(&self.store, &ident.user_id, agent_cfg.allow_user_skills).await;
        let permission_mode = normalize_permission_mode(&session_rec.permission_mode);
        let system_prompt = build_system_prompt(
            &agent_cfg,
            proj_opt.as_ref(),
            &active_skills,
            &permission_mode,
        );

        // 3. 装配内置平台工具 + 远程 Streamable HTTP MCP 工具
        let hub_for_tools = Arc::clone(&hub);
        let emit_cb: tools::EventCallback = Arc::new(move |ev, data| {
            hub_for_tools.emit(ev, data);
        });
        let tool_ctx = ToolRuntimeContext {
            session_id: session_rec.id.clone(),
            user_id: ident.user_id.clone(),
            permission_mode,
            delegated_auth: ident.delegated_auth.clone(),
            core_client: self.core_client.clone(),
            store: Arc::clone(&self.store),
            attachments: Arc::clone(&self.attachments),
            active_skills: active_skills.clone(),
            emit_event: emit_cb,
            pending_ui: Arc::clone(&hub.pending_ui),
        };

        let mut harness_tools: Vec<HarnessTool> = vec![
            HarnessTool::new(Arc::new(CapabilitySearchTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Safe),
            HarnessTool::new(Arc::new(CapabilityDescribeTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Safe),
            HarnessTool::new(Arc::new(CapabilityInvokeTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Never),
            HarnessTool::new(Arc::new(AnalyticsMetaTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Safe),
            HarnessTool::new(Arc::new(AnalyticsQueryTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Safe),
            HarnessTool::new(Arc::new(AskUserTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Never),
            HarnessTool::new(Arc::new(LoadSkillTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Safe),
            HarnessTool::new(Arc::new(ReadAttachmentTool::new(tool_ctx.clone())))
                .with_replay(ToolReplay::Safe),
        ];

        // 加载已启用的远程 Streamable HTTP MCP 工具（失败自动跳过，不影响主流程）
        let mcp_tools = self
            .mcp_client
            .load_user_mcp_tools(
                &self.store,
                self.gateway.secret_key(),
                &ident.user_id,
                agent_cfg.allow_user_mcp,
                &agent_cfg.mcp_allowed_hosts,
            )
            .await;
        for t in mcp_tools {
            harness_tools.push(HarnessTool::new(t).with_replay(ToolReplay::Never));
        }

        let active_tool_names: Vec<String> = harness_tools
            .iter()
            .map(|t| t.tool.schema().name.clone())
            .collect();

        // 4. 构造 AgentHarness（注入 `platform_action` 投影器与实时 HubEmitter）
        let mut opts = AgentHarnessOptions::default();
        opts.model = rpi_model;
        opts.thinking_level = parse_thinking_level(&thinking_str, model_rec.supports_reasoning);
        opts.system_prompt = Some(system_prompt);
        opts.session = rpi_session;
        opts.allow_existing_session = has_existing;
        opts.models = vec![provider];
        opts.tools = harness_tools;
        opts.active_tool_names = active_tool_names;
        opts.agent_emitter = Some(Arc::new(HubEmitter {
            hub: Arc::clone(&hub),
        }));
        opts.entry_projectors = build_entry_projectors();

        let harness = AgentHarness::create(opts)
            .await
            .map_err(|e| format!("创建 AgentHarness 失败: {e}"))?;
        *hub.active_harness.lock().await = Some(harness.clone());

        // 5. 组装用户输入：文本 + `<testx-page-context>` + 附件（图片走多模态块，文本附件附索引提示）
        let mut prompt_text = String::new();
        if let Some(ref ctx_val) = req.page_context {
            if !ctx_val.is_null() {
                prompt_text.push_str("<testx-page-context>\n");
                prompt_text.push_str(&ctx_val.to_string());
                prompt_text.push_str("\n</testx-page-context>\n\n");
            }
        }
        prompt_text.push_str(req.text.trim());

        let mut images: Vec<ImageContent> = Vec::new();
        let mut text_att_notes: Vec<String> = Vec::new();
        for att_id in &req.attachment_ids {
            if let Ok(rec) = self.store.get_attachment(att_id).await {
                if rec.user_id != ident.user_id {
                    continue;
                }
                if rec.kind == "image" {
                    if let Ok(raw) = self.attachments.read_bytes(&rec).await {
                        if let Ok(comp) = compress_image_bytes(&raw, &rec.mime_type) {
                            images.push(ImageContent {
                                kind: ImageContentType,
                                data: comp.data_b64.into(),
                                mime_type: comp.mime_type,
                            });
                        }
                    }
                } else {
                    text_att_notes.push(format!(
                        "- 附件 `{}` (attachment_id={}, kind={}, {}B)，可用 `read_attachment` 分页阅读。预览：{}",
                        rec.filename,
                        rec.id,
                        rec.kind,
                        rec.size_bytes,
                        rec.text_preview.chars().take(200).collect::<String>()
                    ));
                }
            }
        }
        if !text_att_notes.is_empty() {
            prompt_text.push_str("\n\n[随消息附带的文本/文档附件]\n");
            prompt_text.push_str(&text_att_notes.join("\n"));
        }

        let run_res = harness
            .prompt_text(&prompt_text, images)
            .await
            .map_err(|e| format!("对话执行失败: {e:?}"))?;

        // 更新会话消息计数（发送时已 +1 用户消息，此处 +1 助手回复）
        let mut sess = session_rec;
        sess.message_count += 1;
        let _ = self.store.upsert_session(sess).await;

        let summary = match run_res.outcome {
            HarnessRunOutcome::Completed {
                leaf_id,
                final_entry_id,
                final_message,
            } => json!({
                "status": "completed",
                "leaf_id": leaf_id,
                "final_entry_id": final_entry_id,
                "usage": {
                    "input": final_message.usage.input,
                    "output": final_message.usage.output,
                    "total_tokens": final_message.usage.total_tokens,
                }
            }),
            HarnessRunOutcome::Aborted {
                leaf_id,
                final_entry_id,
                ..
            } => json!({
                "status": "aborted",
                "leaf_id": leaf_id,
                "final_entry_id": final_entry_id,
            }),
            HarnessRunOutcome::Failed { leaf_id, error, .. } => {
                return Err(format!("模型执行异常 (leaf={leaf_id}): {}", error.message));
            }
            HarnessRunOutcome::Suspended { leaf_id, .. } => json!({
                "status": "suspended",
                "leaf_id": leaf_id,
            }),
        };
        Ok(summary)
    }

    pub async fn steer(&self, session_id: &str, text: &str) -> Result<Value, String> {
        let hub = self.hub_for(session_id);
        let harness = hub
            .active_harness
            .lock()
            .await
            .clone()
            .ok_or_else(|| "当前会话未在运行，无需引导".to_string())?;
        let res = harness
            .steer(AgentMessage::User(UserMessage {
                role: UserRole,
                content: UserContent::Text(text.trim().to_string()),
                timestamp: Utc::now().timestamp_millis(),
            }))
            .await
            .map_err(|e| format!("提交运行中引导失败: {e}"))?;
        hub.emit(
            "steer_enqueued",
            json!({ "entry_id": res.entry_id, "text": text.trim() }),
        );
        Ok(json!({ "ok": true, "entry_id": res.entry_id }))
    }

    pub async fn abort(&self, session_id: &str) -> Result<Value, String> {
        let hub = self.hub_for(session_id);
        // 清理所有挂起的 ask_user 通道
        let drained: Vec<String> = {
            let mut map = hub.pending_ui.lock().await;
            map.drain().map(|(k, _)| k).collect()
        };
        for req_id in drained {
            hub.emit("ui_resolved", json!({ "request_id": req_id, "cancelled": true }));
        }

        let harness = hub.active_harness.lock().await.clone();
        if let Some(h) = harness {
            let aborted = h
                .abort()
                .await
                .map_err(|e| format!("中止执行失败: {e}"))?;
            let reclaimed: Vec<String> = aborted
                .steer
                .into_iter()
                .filter_map(|m| extract_user_text(&m))
                .collect();
            hub.emit("aborted", json!({ "reclaimed_steer": reclaimed }));
            return Ok(json!({ "ok": true, "reclaimed_steer": reclaimed }));
        }
        Ok(json!({ "ok": true, "reclaimed_steer": [] }))
    }

    pub async fn respond_ui(
        &self,
        session_id: &str,
        request_id: &str,
        answer: Value,
    ) -> Result<Value, String> {
        let hub = self.hub_for(session_id);
        let tx = hub
            .pending_ui
            .lock()
            .await
            .remove(request_id)
            .ok_or_else(|| "未找到对应的等待确认卡片或已超时取消".to_string())?;
        tx.send(answer)
            .map_err(|_| "该询问卡片已失效".to_string())?;
        Ok(json!({ "ok": true, "request_id": request_id }))
    }

    /// 审批卡片确认/取消后写入 `platform_action` 自定义条目，供下一轮对话自动投影到上下文。
    pub async fn append_platform_action(
        &self,
        session: &AiSessionRecord,
        payload: Value,
    ) -> Result<(), String> {
        let storage = DbSessionStorage::load_or_new(
            Arc::clone(&self.store),
            &session.id,
            session.created_at.timestamp_millis(),
        )
        .await
        .map_err(|e| format!("加载会话失败: {e}"))?;
        let rpi_session = Session::new(Arc::new(storage), None);
        rpi_session
            .append_custom_entry("platform_action", Some(payload.clone()))
            .await
            .map_err(|e| format!("写入审批结果条目失败: {e}"))?;
        let hub = self.hub_for(&session.id);
        hub.emit("action_updated", payload);
        Ok(())
    }

    pub async fn rewind_session(
        &self,
        session: &AiSessionRecord,
        entry_id: Option<&str>,
    ) -> Result<Value, String> {
        let hub = self.hub_for(&session.id);
        if hub.is_running() {
            return Err("运行中不允许回溯，请先中止当前对话".to_string());
        }
        let storage = DbSessionStorage::load_or_new(
            Arc::clone(&self.store),
            &session.id,
            session.created_at.timestamp_millis(),
        )
        .await
        .map_err(|e| format!("加载会话失败: {e}"))?;
        storage
            .move_lane("main", entry_id)
            .await
            .map_err(|e| format!("回溯到目标节点失败: {e}"))?;
        Ok(json!({ "ok": true, "active_leaf_id": entry_id }))
    }

    pub async fn fork_session(
        &self,
        source: &AiSessionRecord,
        entry_id: Option<String>,
        new_title: Option<String>,
    ) -> Result<AiSessionRecord, String> {
        let storage = DbSessionStorage::load_or_new(
            Arc::clone(&self.store),
            &source.id,
            source.created_at.timestamp_millis(),
        )
        .await
        .map_err(|e| format!("加载源会话失败: {e}"))?;

        let new_id = Uuid::new_v4().to_string();
        let title = new_title
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("{} (分支)", source.title));
        let created = self
            .store
            .upsert_session(AiSessionRecord {
                id: new_id.clone(),
                user_id: source.user_id.clone(),
                username: source.username.clone(),
                project_id: source.project_id.clone(),
                title,
                model_id: source.model_id.clone(),
                thinking_level: source.thinking_level.clone(),
                permission_mode: source.permission_mode.clone(),
                parent_session_id: Some(source.id.clone()),
                is_archived: false,
                last_seq: 0,
                message_count: source.message_count,
                created_at: Utc::now(),
                updated_at: Utc::now(),
            })
            .await
            .map_err(|e| format!("创建分叉会话失败: {e}"))?;

        let opts = match entry_id {
            Some(eid) if !eid.trim().is_empty() => ForkOptions::Branch {
                entry_id: Some(eid),
                position: None,
            },
            _ => ForkOptions::Tree,
        };
        let _ = storage
            .fork_to_session(&new_id, &opts)
            .await
            .map_err(|e| format!("复制会话分支历史失败: {e}"))?;

        Ok(created)
    }

    pub async fn compact_session(
        &self,
        session: &AiSessionRecord,
        ident: &RequestIdentity,
        custom_instructions: Option<&str>,
    ) -> Result<Value, String> {
        let hub = self.hub_for(&session.id);
        if hub
            .running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err("当前会话正在运行中，无法执行上下文压缩".to_string());
        }

        let res = async {
            let storage = DbSessionStorage::load_or_new(
                Arc::clone(&self.store),
                &session.id,
                session.created_at.timestamp_millis(),
            )
            .await
            .map_err(|e| format!("加载会话失败: {e}"))?;
            let has_existing = storage.history_revision().await.unwrap_or(0) > 0;
            if !has_existing {
                return Ok(json!({
                    "ok": true,
                    "status": "declined",
                    "message": "当前会话暂无可压缩的历史消息"
                }));
            }
            let agent_cfg = self.store.get_agent_config().await.unwrap_or_default();
            let requested_model = session
                .model_id
                .as_deref()
                .or(agent_cfg.default_model_id.as_deref());
            let model_rec = self.gateway.resolve_chat_model(requested_model).await?;
            let rpi_model = build_rpi_model(&model_rec, &self.gateway_base_url);
            let provider = build_gateway_provider(
                &model_rec,
                rpi_model.clone(),
                &self.internal_token,
                ident,
                session,
                "off",
            )?;
            let rpi_session = Session::new(Arc::new(storage), None);
            let mut opts = AgentHarnessOptions::default();
            opts.model = rpi_model;
            opts.thinking_level = ThinkingLevel::Off;
            opts.session = rpi_session;
            opts.allow_existing_session = true;
            opts.models = vec![provider];
            opts.entry_projectors = build_entry_projectors();

            let harness = AgentHarness::create(opts)
                .await
                .map_err(|e| format!("创建压缩引擎失败: {e}"))?;
            let result = harness
                .compact(custom_instructions)
                .await
                .map_err(|e| format!("执行上下文压缩失败: {e:?}"))?;

            match result.outcome {
                CompactionOutcome::Completed { leaf_id, entry } => {
                    let summary = match &entry {
                        Entry::Compaction(c) => c.summary.clone(),
                        _ => String::new(),
                    };
                    hub.emit(
                        "session_compacted",
                        json!({ "leaf_id": leaf_id, "summary": summary }),
                    );
                    Ok(json!({
                        "ok": true,
                        "status": "completed",
                        "leaf_id": leaf_id,
                        "summary": summary,
                        "message": "已完成上下文压缩，旧轮次已整理为摘要"
                    }))
                }
                CompactionOutcome::Declined { leaf_id } => Ok(json!({
                    "ok": true,
                    "status": "declined",
                    "leaf_id": leaf_id,
                    "message": "当前上下文较短，无需压缩"
                })),
                CompactionOutcome::Aborted { leaf_id } => Ok(json!({
                    "ok": false,
                    "status": "aborted",
                    "leaf_id": leaf_id,
                    "message": "压缩已中止"
                })),
                CompactionOutcome::Failed { error, .. } => {
                    Err(format!("压缩失败: {}", error.message))
                }
            }
        }
        .await;

        hub.running.store(false, Ordering::SeqCst);
        res
    }

    pub async fn export_markdown(&self, session: &AiSessionRecord) -> Result<String, String> {
        let storage = DbSessionStorage::load_or_new(
            Arc::clone(&self.store),
            &session.id,
            session.created_at.timestamp_millis(),
        )
        .await
        .map_err(|e| format!("加载会话失败: {e}"))?;
        let (messages, _, _) = project_session_view(&storage).await?;
        let mut md = format!("# {}\n\n> 会话 ID: `{}`\n\n", session.title, session.id);
        for msg in messages {
            let role = msg["role"].as_str().unwrap_or("unknown");
            let label = match role {
                "user" => "## 用户",
                "assistant" => "## 小测",
                "platform_action" => "## 平台操作结果",
                "tool" => "### 工具调用结果",
                _ => "## 记录",
            };
            md.push_str(label);
            md.push_str("\n\n");
            if let Some(thinking) = msg["thinking"].as_str().filter(|s| !s.is_empty()) {
                md.push_str("<details><summary>思考过程</summary>\n\n");
                md.push_str(thinking);
                md.push_str("\n\n</details>\n\n");
            }
            if let Some(text) = msg["text"].as_str() {
                md.push_str(text);
                md.push_str("\n\n");
            }
        }
        Ok(md)
    }
}

fn build_rpi_model(rec: &AiModelRecord, gateway_base_url: &str) -> Model {
    let api = if rec.wire_api == "responses" {
        Api::OpenaiResponses
    } else {
        Api::OpenaiCompletions
    };
    let mut m = Model::new(
        rec.id.clone(),
        rec.name.clone(),
        api,
        "testx-gateway",
        gateway_base_url.to_string(),
    );
    m.reasoning = rec.supports_reasoning;
    m.context_window = rec.context_window.max(4096) as u64;
    m.max_tokens = rec.max_tokens.max(512) as u64;
    m.input = if rec.supports_images {
        vec![InputModality::Text, InputModality::Image]
    } else {
        vec![InputModality::Text]
    };

    let eff = resolve_compat(&rec.provider, &rec.compat);
    if rec.wire_api == "responses" {
        m.compat = Some(StreamingProtocolCompat::OpenaiResponses(
            OpenaiResponsesCompat {
                supports_developer_role: Some(eff.supports_developer_role),
                ..Default::default()
            },
        ));
    } else {
        let tf = match eff.thinking_format.as_str() {
            "deepseek" => OpenaiThinkingFormat::Deepseek,
            _ => OpenaiThinkingFormat::Openai,
        };
        let mtf = if eff.max_tokens_field == "max_completion_tokens" {
            MaxTokensField::MaxCompletionTokens
        } else {
            MaxTokensField::MaxTokens
        };
        m.compat = Some(StreamingProtocolCompat::OpenaiCompletions(
            OpenaiCompletionsCompat {
                supports_developer_role: Some(eff.supports_developer_role),
                supports_reasoning_effort: Some(eff.supports_reasoning_effort),
                supports_usage_in_streaming: Some(eff.supports_usage_in_streaming),
                supports_store: Some(eff.supports_store),
                requires_reasoning_content: Some(eff.requires_reasoning_content),
                thinking_format: Some(tf),
                max_tokens_field: Some(mtf),
                ..Default::default()
            },
        ));
    }
    m
}

fn build_gateway_provider(
    rec: &AiModelRecord,
    rpi_model: Model,
    internal_token: &str,
    ident: &RequestIdentity,
    session: &AiSessionRecord,
    thinking_level: &str,
) -> Result<Arc<dyn Provider>, String> {
    let mut headers = HeaderMap::new();
    let pairs = [
        ("x-testx-internal-token", internal_token),
        ("x-ai-user-id", ident.user_id.as_str()),
        ("x-ai-username", ident.username.as_str()),
        ("x-ai-session-id", session.id.as_str()),
        ("x-ai-project-id", session.project_id.as_deref().unwrap_or("")),
        ("x-ai-thinking-level", thinking_level),
    ];
    for (k, v) in pairs {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            headers.insert(hn, hv);
        }
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .default_headers(headers)
        .connect_timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| format!("构造网关 HTTP 客户端失败: {e}"))?;

    if rec.wire_api == "responses" {
        Ok(Arc::new(
            OpenAiResponsesProvider::with_models_without_env_api_key(
                "testx-gateway",
                Some(internal_token.to_string()),
                client,
                vec![rpi_model],
            ),
        ))
    } else {
        Ok(Arc::new(
            OpenAiCompletionsProvider::with_models_without_env_api_key(
                "testx-gateway",
                Some(internal_token.to_string()),
                client,
                vec![rpi_model],
            ),
        ))
    }
}

fn build_system_prompt(
    cfg: &crate::domain::WorkspaceAgentConfig,
    proj: Option<&crate::domain::WorkspaceProject>,
    skills: &[crate::domain::SkillRecord],
    permission_mode: &str,
) -> String {
    let permission_rule = if permission_mode == "bypass" {
        "2. 当前会话处于 **Bypass（免审批全自动）模式**：只读诊断与所有写操作/远程 Shell 命令（`machine.exec`、`machine.file_write`、`machine.file_edit`、批量/组合操作等）都会在调用 `capability_invoke` 时立即执行并返回真实结果，无需等待用户手动确认。请严谨核对参数并基于真实返回结果汇报；\n"
    } else {
        "2. 当前会话处于 **Request Review（审批保护）模式**：测试机只读诊断（`machine.file_list`、`machine.file_read`、`machine.screenshot`）直接执行，写操作与远程命令（`machine.exec`、`machine.file_write`、`machine.file_edit`）自动生成审批卡片，用户确认前绝不宣称已执行；\n"
    };
    let mut s = format!(
        "你是 TestX NG 自动化测试平台的智能助手「{}」。\n\
         你的核心职责是协助测试与研发人员排查任务失败、实时诊断测试机（浏览目录、读日志、截屏、改配置、远程执行命令）、分析质量统计数据与编排测试执行。\n\
         基本原则：\n\
         1. 涉及平台查询与操作前先使用 `capability_search` / `capability_describe` 确认命令、参数与 `batchable` 属性；\n\
         {}\
         3. 批量与组合操作规范：对多个对象执行同一 `batchable=true` 写能力时，严禁循环多次调用刷出多张卡片，必须一次调用 `capability_invoke` 传入 `command_id` + `items`（共用修改放 `values`，未改字段自动保留各对象原值）；组合多个不同 `batchable=true` 写能力（无新建 ID 依赖）时传 `steps` 合并为 1 张组合卡片；仅 `batchable=false` 能力（如 `project.delete`、`machine.exec`、`machine.file_write`、`machine.file_edit`）单独调用；\n\
         4. 统计分析先调用 `analytics_meta` 再调用 `analytics_query`；\n\
         5. 回答简洁、结构清晰，使用中文并给出可验证的依据。\n",
        if cfg.name.trim().is_empty() {
            "小测"
        } else {
            cfg.name.trim()
        },
        permission_rule
    );
    if !cfg.system_prompt.trim().is_empty() {
        s.push_str("\n## 平台全局指令\n");
        s.push_str(cfg.system_prompt.trim());
        s.push('\n');
    }
    if let Some(p) = proj {
        if !p.system_prompt.trim().is_empty() || !p.testx_project_id.is_empty() {
            s.push_str(&format!("\n## 当前工作台项目上下文 ({})\n", p.name));
            if !p.testx_project_id.is_empty() {
                s.push_str(&format!("关联 TestX 项目 ID: `{}`\n", p.testx_project_id));
            }
            if !p.system_prompt.trim().is_empty() {
                s.push_str(p.system_prompt.trim());
                s.push('\n');
            }
        }
    }
    s.push_str(&render_skills_index(skills));
    s
}

fn parse_thinking_level(raw: &str, supports_reasoning: bool) -> ThinkingLevel {
    if !supports_reasoning {
        return ThinkingLevel::Off;
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => ThinkingLevel::Off,
        "minimal" => ThinkingLevel::Minimal,
        "low" => ThinkingLevel::Low,
        "high" => ThinkingLevel::High,
        "xhigh" => ThinkingLevel::Xhigh,
        "max" => ThinkingLevel::Max,
        _ => ThinkingLevel::Medium,
    }
}

fn build_entry_projectors() -> BTreeMap<String, CustomEntryContextMessageProjector> {
    let mut map = BTreeMap::new();
    map.insert(
        "platform_action".to_string(),
        Arc::new(
            |entry: &rpi_harness::session::types::CustomEntry,
             _idx: usize,
             _entries: &[Entry]| {
                let data = entry.data.as_ref();
                let summary = data
                    .and_then(|d| d.get("summary").or_else(|| d.get("message")))
                    .and_then(Value::as_str)
                    .unwrap_or("用户已处理平台审批操作");
                let status = data
                    .and_then(|d| d.get("status"))
                    .and_then(Value::as_str)
                    .unwrap_or("updated");
                vec![AgentMessage::User(UserMessage {
                    role: UserRole,
                    content: UserContent::Text(format!(
                        "[平台审批操作结果 status={status}] {summary}"
                    )),
                    timestamp: entry.base.timestamp,
                })]
            },
        ) as CustomEntryContextMessageProjector,
    );
    map
}

fn extract_user_text(msg: &AgentMessage) -> Option<String> {
    match msg {
        AgentMessage::User(u) => match &u.content {
            UserContent::Text(t) => Some(t.clone()),
            UserContent::Blocks(parts) => {
                let s: Vec<&str> = parts
                    .iter()
                    .filter_map(|p| match p {
                        Content::Text(t) => Some(t.text.as_str()),
                        _ => None,
                    })
                    .collect();
                Some(s.join("\n"))
            }
        },
        _ => None,
    }
}

async fn project_session_view(
    storage: &DbSessionStorage,
) -> Result<(Vec<Value>, Vec<Value>, Option<String>), String> {
    let lanes = storage.get_lanes().await.unwrap_or_default();
    let active_leaf = lanes
        .iter()
        .find(|l| l.lane == "main")
        .and_then(|l| l.leaf_id.clone());

    let state = storage.snapshot_state();
    let all_entries = state
        .find_entries(&rpi_harness::session::types::EntryQuery::default())
        .unwrap_or_default();

    let by_id: HashMap<String, Entry> = all_entries
        .iter()
        .map(|e| (e.id().to_string(), e.clone()))
        .collect();

    // 重建激活分支链（从 active_leaf 沿 parent_id 溯源到根）
    let mut branch: Vec<Entry> = Vec::new();
    let mut cursor = active_leaf.clone();
    while let Some(id) = cursor {
        if let Some(e) = by_id.get(&id) {
            branch.push(e.clone());
            cursor = e.parent_id().map(str::to_string);
        } else {
            break;
        }
    }
    branch.reverse();

    let messages: Vec<Value> = branch.iter().filter_map(entry_to_display_message).collect();
    let tree_nodes: Vec<Value> = all_entries
        .iter()
        .map(|e| {
            let preview = entry_preview_text(e);
            json!({
                "id": e.id(),
                "parent_id": e.parent_id(),
                "seq": e.seq(),
                "timestamp": e.base().timestamp,
                "kind": entry_kind_label(e),
                "preview": preview,
            })
        })
        .collect();

    Ok((messages, tree_nodes, active_leaf))
}

fn entry_kind_label(entry: &Entry) -> &'static str {
    match entry {
        Entry::Message(m) => match &m.message {
            AgentMessage::User(_) => "user",
            AgentMessage::Assistant(_) => "assistant",
            AgentMessage::ToolResult(_) => "tool",
            AgentMessage::Custom(_) => "custom",
        },
        Entry::Custom(c) => {
            if c.custom_type == "platform_action" {
                "platform_action"
            } else {
                "custom"
            }
        }
        Entry::Compaction(_) => "compaction",
        Entry::BranchSummary(_) => "branch_summary",
        _ => "meta",
    }
}

fn entry_preview_text(entry: &Entry) -> String {
    match entry {
        Entry::Message(m) => match &m.message {
            AgentMessage::User(u) => {
                let raw = match &u.content {
                    UserContent::Text(t) => t.clone(),
                    UserContent::Blocks(parts) => parts
                        .iter()
                        .filter_map(|p| match p {
                            Content::Text(t) => Some(t.text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join(" "),
                };
                strip_page_context(&raw).chars().take(60).collect()
            }
            AgentMessage::Assistant(a) => a
                .content
                .iter()
                .filter_map(|c| match c {
                    Content::Text(t) => Some(t.text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(60)
                .collect(),
            AgentMessage::ToolResult(tr) => format!("工具结果: {}", tr.tool_name),
            AgentMessage::Custom(_) => "自定义消息".to_string(),
        },
        Entry::Custom(c) => c
            .data
            .as_ref()
            .and_then(|d| d.get("summary").and_then(Value::as_str))
            .unwrap_or(&c.custom_type)
            .chars()
            .take(60)
            .collect(),
        Entry::Compaction(c) => format!("上下文压缩：{}", c.summary.chars().take(50).collect::<String>()),
        _ => String::new(),
    }
}

fn strip_page_context(raw: &str) -> String {
    if let Some(end) = raw.find("</testx-page-context>") {
        raw[end + "</testx-page-context>".len()..].trim().to_string()
    } else {
        raw.trim().to_string()
    }
}

fn entry_to_display_message(entry: &Entry) -> Option<Value> {
    match entry {
        Entry::Message(m) => match &m.message {
            AgentMessage::User(u) => {
                let mut text = String::new();
                let mut has_image = false;
                match &u.content {
                    UserContent::Text(t) => text = strip_page_context(t),
                    UserContent::Blocks(parts) => {
                        for p in parts {
                            match p {
                                Content::Text(t) => {
                                    if !text.is_empty() {
                                        text.push('\n');
                                    }
                                    text.push_str(&strip_page_context(&t.text));
                                }
                                Content::Image(_) => has_image = true,
                                _ => {}
                            }
                        }
                    }
                }
                Some(json!({
                    "id": m.base.id,
                    "role": "user",
                    "text": text,
                    "has_image": has_image,
                    "timestamp": m.base.timestamp,
                }))
            }
            AgentMessage::Assistant(a) => {
                let mut text = String::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
                for block in &a.content {
                    match block {
                        Content::Text(t) => text.push_str(&t.text),
                        Content::Thinking(th) => thinking.push_str(&th.thinking),
                        Content::ToolCall(tc) => tool_calls.push(json!({
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        })),
                        _ => {}
                    }
                }
                Some(json!({
                    "id": m.base.id,
                    "role": "assistant",
                    "text": text,
                    "thinking": thinking,
                    "tool_calls": tool_calls,
                    "timestamp": m.base.timestamp,
                    "usage": {
                        "input": a.usage.input,
                        "output": a.usage.output,
                        "total_tokens": a.usage.total_tokens,
                    }
                }))
            }
            AgentMessage::ToolResult(tr) => {
                let txt = tr
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::Text(t) => Some(t.text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                Some(json!({
                    "id": m.base.id,
                    "role": "tool",
                    "tool_call_id": tr.tool_call_id,
                    "tool_name": tr.tool_name,
                    "is_error": tr.is_error,
                    "text": txt.chars().take(2000).collect::<String>(),
                    "details": tr.details,
                    "timestamp": m.base.timestamp,
                }))
            }
            AgentMessage::Custom(_) => None,
        },
        Entry::Custom(c) if c.custom_type == "platform_action" => Some(json!({
            "id": c.base.id,
            "role": "platform_action",
            "text": c.data.as_ref().and_then(|d| d.get("summary").and_then(Value::as_str)).unwrap_or(""),
            "data": c.data,
            "timestamp": c.base.timestamp,
        })),
        Entry::Compaction(c) => Some(json!({
            "id": c.base.id,
            "role": "compaction",
            "text": c.summary,
            "data": { "tokens_before": c.tokens_before },
            "timestamp": c.base.timestamp,
        })),
        _ => None,
    }
}
