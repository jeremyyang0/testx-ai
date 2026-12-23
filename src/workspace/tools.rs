//! 内置智测工作台工具集（直接挂载到 `rpi-harness`）：
//! - `capability_search` / `capability_describe` / `capability_invoke`
//!   - 只读命令（含 `machine.file_list` / `machine.file_read` / `machine.screenshot`）直接免审批执行；
//!   - `machine.screenshot` 自动经 `gateway::vision::compress_image_bytes` 压缩，存为会话附件并向模型返回原生多模态 `ImageContent`；
//!   - 写命令（含 `machine.exec` / `machine.file_write` / `machine.file_edit` 及批量/组合计划）调用 `testx-ng` 审批草稿接口并向 SSE 推送 `action_card` 事件；
//! - `analytics_meta` / `analytics_query`（支持自动推送交互式 `data_view` 图表卡片）；
//! - `ask_user`（异步 HITL 挂起，等待前端提交 `ui_response` 或 `CancellationToken` 中止）；
//! - `load_skill`（纯 Markdown 渐进式披露）；
//! - `list_attachments` / `grep_attachment` / `query_attachment_json` / `read_attachment`（会话上传文件与超长工具输出溢出附件的通配符列举、关键词/正则检索、JSON 结构化查询与分页阅读）。

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use rpi_agent::types::{AgentToolResult, TextContentOrImage, ToolResultPartial};
use rpi_agent::{AgentError, AgentTool};
use rpi_ai::types::{ImageContent, ImageContentType, TextContent, TextContentType, Tool};
use serde_json::{json, Value};
use tokio::sync::{oneshot, Mutex};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::attachments::{
    glob_matches, AttachmentService, GrepOptions, JsonQueryFilter, JsonQueryOptions,
};
use crate::domain::{RequestIdentity, SkillRecord};
use crate::gateway::vision::compress_image_bytes;
use crate::knowledge::domain::{make_evidence_ref, KbChunkRecord, KbSearchRequest};
use crate::knowledge::KnowledgeService;
use crate::store::AiStore;
use crate::testx_client::TestXCoreClient;
use crate::workspace::budget::{
    attach_provider_retention, clip_chars, clip_text_for_llm, finalize_json_for_llm,
    slim_analytics_query_payload, slim_bypass_confirm_payload, slim_command_describe_payload,
    slim_command_search_payload, AUTO_EXPIRE_RESULT_THRESHOLD_CHARS, DEFAULT_TOOL_OUTPUT_MAX_CHARS,
    DISCOVERY_TOOL_MAX_CHARS,
};

pub type EventCallback = Arc<dyn Fn(&str, Value) + Send + Sync>;

#[derive(Clone)]
pub struct ToolRuntimeContext {
    pub session_id: String,
    pub user_id: String,
    pub identity: RequestIdentity,
    pub permission_mode: String,
    pub delegated_auth: Option<String>,
    pub core_client: TestXCoreClient,
    pub store: Arc<dyn AiStore>,
    pub attachments: Arc<AttachmentService>,
    pub knowledge: Arc<KnowledgeService>,
    pub active_skills: Vec<SkillRecord>,
    pub emit_event: EventCallback,
    pub pending_ui: Arc<Mutex<HashMap<String, oneshot::Sender<Value>>>>,
}

fn text_result(text: String, details: Value) -> AgentToolResult {
    AgentToolResult {
        content: vec![TextContentOrImage::Text(TextContent {
            kind: TextContentType,
            text,
            text_signature: None,
        })],
        details,
        usage: None,
        added_tool_names: vec![],
        terminate: false,
    }
}

// 1. capability_search
pub struct CapabilitySearchTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl CapabilitySearchTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "capability_search".into(),
                description: "按关键词、业务域或读写模式检索当前用户有权调用的 TestX NG 平台命令（支持中文自然语言模糊匹配，如“查看机器截图”“失败用例”“修改测试机文件”）。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "keyword": { "type": "string", "description": "搜索关键词（中文或命令 ID 片段）" },
                        "domain": { "type": "string", "description": "可选业务域：execution / template / project / framework / machine / analytics" },
                        "mode": { "type": "string", "enum": ["read", "write"], "description": "可选读写模式过滤" }
                    }
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for CapabilitySearchTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "检索平台能力"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let keyword = params["keyword"].as_str().unwrap_or("");
        let domain = params["domain"].as_str().unwrap_or("");
        let mode = params["mode"].as_str().unwrap_or("");
        let mut val = self
            .ctx
            .core_client
            .search_commands(self.ctx.delegated_auth.as_deref(), keyword, domain, mode)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;
        let slim = slim_command_search_payload(&val);
        let (text, _, _) =
            finalize_json_for_llm(None, "capability_search", &slim, DISCOVERY_TOOL_MAX_CHARS).await;
        attach_provider_retention(&mut val, "discovery", "capability_search", "catalog", 1);
        Ok(text_result(text, val))
    }
}

// 2. capability_describe
pub struct CapabilityDescribeTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl CapabilityDescribeTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "capability_describe".into(),
                description: "获取单个平台命令的完整参数 Schema、可选枚举值、读写/高危属性及是否支持批量/组合调用（batchable）。调用 `capability_invoke` 前应先查看。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "command_id": { "type": "string", "description": "命令 ID，例如 project.update / machine.file_read / execution.create" },
                        "values": { "type": "object", "description": "可选：已知联动字段值（如 {\"project_id\": \"...\"}），用于按具体项目返回对应测试框架的参数定义与分支/机器选项" }
                    },
                    "required": ["command_id"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for CapabilityDescribeTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "查看命令参数说明"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let cmd_id = params["command_id"].as_str().unwrap_or("").trim();
        if cmd_id.is_empty() {
            return Err(AgentError::Tool("缺少 command_id".into()));
        }
        let mut val = self
            .ctx
            .core_client
            .describe_command(self.ctx.delegated_auth.as_deref(), cmd_id)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;

        let mode = val["command"]["mode"].as_str().unwrap_or("write").to_string();
        let batchable = val["command"]["batchable"].as_bool().unwrap_or(false);

        // 若提供了联动字段值且为写命令，刷新一次草稿以返回依赖项目的动态框架参数与实时选项
        if mode == "write" {
            if let Some(vals) = params.get("values").filter(|v| v.as_object().is_some_and(|m| !m.is_empty())) {
                if let Ok(draft) = self
                    .ctx
                    .core_client
                    .draft_command_form(self.ctx.delegated_auth.as_deref(), cmd_id, vals)
                    .await
                {
                    if let Some(spec) = draft.get("spec") {
                        val["spec"] = spec.clone();
                    }
                }
            }
        }

        let note = if mode == "read" {
            "只读能力免审批直接执行；如需批量查询多个目标对象，也可在 capability_invoke 中传 items（同构批量，共用参数放 values）或传 steps（异构多步只读组合）一次获取聚合结果。"
        } else if batchable {
            "只填入已知字段，不确定字段留空由用户在表单中选择；仅填写上述允许的字段 key。本能力支持同构批量与异构组合（batchable=true）：对多个对象重复执行本能力时，一次调用 capability_invoke 传入 items（共用修改放 values，未修改字段自动保留各对象原值）；组合多个不同写能力时传 steps，合并生成 1 张确认卡片，切勿循环多次调用刷出多张卡片。"
        } else {
            "只填入已知字段，不确定字段留空由用户在表单中选择。注意：本能力声明 batchable=false，不支持通用 items 批量或 steps 组合调用，请直接单独调用或使用平台原生批量命令。"
        };
        if let Some(obj) = val.as_object_mut() {
            obj.insert("batchable".to_string(), json!(batchable));
            obj.insert("note".to_string(), json!(note));
        }

        let slim = slim_command_describe_payload(&val, batchable, note);
        let (text, _, _) = finalize_json_for_llm(
            Some((
                self.ctx.attachments.as_ref(),
                &self.ctx.user_id,
                &self.ctx.session_id,
            )),
            &format!("describe_{cmd_id}"),
            &slim,
            DISCOVERY_TOOL_MAX_CHARS,
        )
        .await;
        attach_provider_retention(&mut val, "discovery", "capability_describe", cmd_id, 1);
        Ok(text_result(text, val))
    }
}

// 3. capability_invoke
pub struct CapabilityInvokeTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl CapabilityInvokeTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "capability_invoke".into(),
                description: "执行 capability_search 找到并经 capability_describe 确认的平台能力。支持三种调用形态：(1) 单对象：传 command_id + values/payload；(2) 同构批量：传 command_id + items（最多 50 项）+ 可选共用 values（写操作合并为 1 张批量审批卡片且未改字段自动保留各对象原值；只读能力批量聚合返回）；(3) 异构多步组合：仅传 steps（最多 20 步，不要传 command_id/values/items，写操作合并为 1 张组合审批卡片；全只读步骤聚合返回）。严禁对多个可批量写对象循环调用刷出多张卡片。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "command_id": {
                            "type": "string",
                            "description": "capability_describe 确认过的能力 ID；单对象操作或同构批量（传 items）时必填，异构多步组合（传 steps）时不要传"
                        },
                        "values": {
                            "type": "object",
                            "description": "已知的表单字段值（也可写作 payload）；不确定的字段留空由用户在表单里选择。同时传 items 时，values 作为所有目标对象的统一修改字段（未修改字段自动保留各对象原值）"
                        },
                        "payload": {
                            "type": "object",
                            "description": "values 的别名"
                        },
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 50,
                            "items": { "type": "object" },
                            "description": "同构批量目标列表（最多 50 项）：对多个对象重复执行同一个能力时传入；每项含目标主键（如 project_id/machine_code/task_id/template_id）及可选该对象独有覆写字段，写操作合并生成 1 张批量审批卡片"
                        },
                        "steps": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 20,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "command_id": { "type": "string", "description": "capability_describe 确认过的能力 ID" },
                                    "values": { "type": "object", "description": "该步骤的字段值" }
                                },
                                "required": ["command_id"]
                            },
                            "description": "异构多步组合计划（最多 20 步）：一次组合多个不同能力（无前置新建 ID 依赖），传 steps 时不要传 command_id、values 和 items；写操作合并生成 1 张组合审批卡片"
                        },
                        "title": {
                            "type": "string",
                            "description": "可选：批量或组合确认卡片的自定义标题，如“批量调整项目自动化覆盖率”"
                        }
                    }
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }

    async fn handle_screenshot_result(
        &self,
        res: &Value,
    ) -> Result<Option<(Value, String, ImageContent)>, AgentError> {
        let Some(b64) = res["data"]["image_base64"].as_str() else {
            return Ok(None);
        };
        let Ok(raw_png) = STANDARD.decode(b64) else {
            return Ok(None);
        };
        let machine_code = res["data"]["machine_code"].as_str().unwrap_or("machine");
        let width = res["data"]["width"].as_u64().unwrap_or(0);
        let height = res["data"]["height"].as_u64().unwrap_or(0);
        let backend = res["data"]["backend"].as_str().unwrap_or("unknown");

        let filename = format!("screenshot_{machine_code}.png");
        let saved_att = self
            .ctx
            .attachments
            .save_upload(
                &self.ctx.user_id,
                &self.ctx.session_id,
                &filename,
                "image/png",
                &raw_png,
            )
            .await
            .ok();

        let comp = compress_image_bytes(&raw_png, "image/png").map_err(AgentError::Tool)?;
        let att_id = saved_att.as_ref().map(|a| a.id.clone()).unwrap_or_default();
        let meta_summary = json!({
            "machine_code": machine_code,
            "width": width,
            "height": height,
            "backend": backend,
            "attachment_id": att_id,
            "image_url": if att_id.is_empty() {
                Value::Null
            } else {
                json!(format!("/api/v1/ai/workspace/attachments/{att_id}/content"))
            },
            "compressed_bytes": comp.byte_len,
        });
        (self.ctx.emit_event)("screenshot_captured", meta_summary.clone());

        let caption = format!(
            "已实时截取测试机 `{machine_code}` 的当前屏幕画面（原始分辨率 {width}x{height}，采集引擎 {backend}）。请结合下方画面分析异常或弹窗。"
        );
        let img = ImageContent {
            kind: ImageContentType,
            data: comp.data_b64.into(),
            mime_type: comp.mime_type,
        };
        Ok(Some((meta_summary, caption, img)))
    }
}

fn build_bypass_composite_confirm_body(view: &Value) -> Value {
    let spec = &view["spec"];
    let mode = spec["mode"].as_str().unwrap_or("");
    if mode == "batch" {
        let batch = &spec["batch"];
        let items: Vec<Value> = batch["items"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|it| {
                        let valid = it["precheck_error"].is_null()
                            && it["selected"].as_bool().unwrap_or(true);
                        let overrides = if batch["batch_mode"].as_str() == Some("per_item") {
                            let mut m = serde_json::Map::new();
                            if let Some(ek) = batch["editable_keys"].as_array() {
                                for k in ek.iter().filter_map(Value::as_str) {
                                    if let Some(v) = it["values"].get(k) {
                                        m.insert(k.to_string(), v.clone());
                                    }
                                }
                            }
                            Value::Object(m)
                        } else {
                            it["overrides"].clone()
                        };
                        json!({
                            "item_id": it["item_id"],
                            "selected": valid,
                            "overrides": overrides,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        return json!({
            "values": {
                "kind": "batch",
                "common_values": batch["common_values"],
                "active_patch_keys": batch["active_patch_keys"],
                "items": items,
            }
        });
    }
    if mode == "plan" {
        let steps: Vec<Value> = spec["plan"]["steps"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|st| {
                        let valid = st["precheck_error"].is_null()
                            && st["selected"].as_bool().unwrap_or(true);
                        let mut vals = serde_json::Map::new();
                        if let Some(tk) = st["touched_keys"].as_array() {
                            for k in tk.iter().filter_map(Value::as_str) {
                                if let Some(v) = st["values"].get(k) {
                                    vals.insert(k.to_string(), v.clone());
                                }
                            }
                        }
                        json!({
                            "step_id": st["step_id"],
                            "selected": valid,
                            "values": Value::Object(vals),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        return json!({
            "values": {
                "kind": "plan",
                "steps": steps,
            }
        });
    }
    // 兜底兼容
    let selected_indices: Vec<usize> = view["previews"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .enumerate()
                .filter(|(_, item)| item["valid"].as_bool().unwrap_or(true))
                .map(|(idx, item)| item["index"].as_u64().map(|v| v as usize).unwrap_or(idx))
                .collect()
        })
        .unwrap_or_default();
    json!({ "selected_indices": selected_indices })
}

#[async_trait]
impl AgentTool for CapabilityInvokeTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "调用平台能力"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let steps_opt = params.get("steps").and_then(Value::as_array);
        let items_opt = params.get("items").and_then(Value::as_array);
        let has_steps = steps_opt.is_some();
        let has_items = items_opt.is_some();
        let cmd_id = params["command_id"].as_str().unwrap_or("").trim().to_string();
        let values = params
            .get("values")
            .or_else(|| params.get("payload"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let values_non_empty = values.as_object().is_some_and(|m| !m.is_empty());

        // 参数互斥与合法性前置校验（对齐旧版 TestX InvokeParameters）
        if has_items && has_steps {
            return Err(AgentError::Tool("items 和 steps 不能同时传入".into()));
        }
        if has_steps {
            if !cmd_id.is_empty() {
                return Err(AgentError::Tool(
                    "传入 steps 组合多个能力时不需要传 command_id".into(),
                ));
            }
            if values_non_empty {
                return Err(AgentError::Tool(
                    "传入 steps 时请把参数写在每个 step 的 values 中".into(),
                ));
            }
        } else if cmd_id.is_empty() {
            return Err(AgentError::Tool("未传入 steps 时必须提供 command_id".into()));
        }

        let is_bypass = self.ctx.permission_mode == "bypass";

        // 分支 A：同构批量（items）— 支持只读聚合执行 & 写操作单卡批量审批
        if let Some(items) = items_opt {
            if items.is_empty() || items.len() > 50 {
                return Err(AgentError::Tool("items 数量需在 1..=50 之间".into()));
            }
            let desc = self
                .ctx
                .core_client
                .describe_command(self.ctx.delegated_auth.as_deref(), &cmd_id)
                .await
                .map_err(|(_, m)| AgentError::Tool(m))?;
            let mode = desc["command"]["mode"].as_str().unwrap_or("write");

            if mode == "read" {
                let mut results = Vec::with_capacity(items.len());
                let mut images: Vec<ImageContent> = Vec::new();
                let mut succeeded = 0usize;
                let mut failed = 0usize;
                let common_map = values.as_object().cloned().unwrap_or_default();

                for (idx, item) in items.iter().enumerate() {
                    let mut merged = common_map.clone();
                    if let Some(obj) = item.as_object() {
                        for (k, v) in obj {
                            merged.insert(k.clone(), v.clone());
                        }
                    }
                    match self
                        .ctx
                        .core_client
                        .execute_command(
                            self.ctx.delegated_auth.as_deref(),
                            &cmd_id,
                            &Value::Object(merged),
                        )
                        .await
                    {
                        Ok(res) => {
                            succeeded += 1;
                            if cmd_id == "machine.screenshot" {
                                if let Some((meta, _cap, img)) =
                                    self.handle_screenshot_result(&res).await?
                                {
                                    images.push(img);
                                    results.push(json!({
                                        "index": idx,
                                        "command_id": cmd_id,
                                        "ok": true,
                                        "data": meta,
                                    }));
                                    continue;
                                }
                            }
                            results.push(json!({
                                "index": idx,
                                "command_id": cmd_id,
                                "ok": true,
                                "message": res["message"],
                                "data": res["data"],
                            }));
                        }
                        Err((_, err_msg)) => {
                            failed += 1;
                            results.push(json!({
                                "index": idx,
                                "command_id": cmd_id,
                                "ok": false,
                                "error": err_msg,
                            }));
                        }
                    }
                }
                let mut summary = json!({
                    "mode": "batch_read",
                    "command_id": cmd_id,
                    "total": items.len(),
                    "succeeded_count": succeeded,
                    "failed_count": failed,
                    "items": results,
                });
                let (text, truncated, _) = finalize_json_for_llm(
                    Some((
                        self.ctx.attachments.as_ref(),
                        &self.ctx.user_id,
                        &self.ctx.session_id,
                    )),
                    &format!("batch_{cmd_id}"),
                    &summary,
                    DEFAULT_TOOL_OUTPUT_MAX_CHARS,
                )
                .await;
                if truncated || text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
                    attach_provider_retention(&mut summary, "read", "batch_read", &cmd_id, 4);
                }
                let mut content = vec![TextContentOrImage::Text(TextContent {
                    kind: TextContentType,
                    text,
                    text_signature: None,
                })];
                for img in images {
                    content.push(TextContentOrImage::Image(img));
                }
                return Ok(AgentToolResult {
                    content,
                    details: summary,
                    usage: None,
                    added_tool_names: vec![],
                    terminate: false,
                });
            }
        }

        // 分支 B：异构多步组合（steps）— 若全部为只读命令则直接批量聚合返回，否则走写操作组合审批卡片
        if let Some(steps) = steps_opt {
            if steps.is_empty() || steps.len() > 20 {
                return Err(AgentError::Tool("steps 数量需在 1..=20 之间".into()));
            }
            let mut mode_cache: HashMap<String, String> = HashMap::new();
            let mut all_read = true;
            for step in steps {
                let scid = step["command_id"].as_str().unwrap_or("").trim();
                if scid.is_empty() {
                    all_read = false;
                    break;
                }
                if !mode_cache.contains_key(scid) {
                    let desc = self
                        .ctx
                        .core_client
                        .describe_command(self.ctx.delegated_auth.as_deref(), scid)
                        .await
                        .map_err(|(_, m)| AgentError::Tool(m))?;
                    let m = desc["command"]["mode"]
                        .as_str()
                        .unwrap_or("write")
                        .to_string();
                    mode_cache.insert(scid.to_string(), m);
                }
                if mode_cache.get(scid).map(String::as_str) != Some("read") {
                    all_read = false;
                }
            }

            if all_read {
                let mut results = Vec::with_capacity(steps.len());
                let mut images: Vec<ImageContent> = Vec::new();
                let mut succeeded = 0usize;
                let mut failed = 0usize;
                for (idx, step) in steps.iter().enumerate() {
                    let scid = step["command_id"].as_str().unwrap_or("").trim();
                    let svals = step
                        .get("values")
                        .or_else(|| step.get("payload"))
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    match self
                        .ctx
                        .core_client
                        .execute_command(self.ctx.delegated_auth.as_deref(), scid, &svals)
                        .await
                    {
                        Ok(res) => {
                            succeeded += 1;
                            if scid == "machine.screenshot" {
                                if let Some((meta, _cap, img)) =
                                    self.handle_screenshot_result(&res).await?
                                {
                                    images.push(img);
                                    results.push(json!({
                                        "index": idx,
                                        "order": idx + 1,
                                        "command_id": scid,
                                        "ok": true,
                                        "data": meta,
                                    }));
                                    continue;
                                }
                            }
                            results.push(json!({
                                "index": idx,
                                "order": idx + 1,
                                "command_id": scid,
                                "ok": true,
                                "message": res["message"],
                                "data": res["data"],
                            }));
                        }
                        Err((_, err_msg)) => {
                            failed += 1;
                            results.push(json!({
                                "index": idx,
                                "order": idx + 1,
                                "command_id": scid,
                                "ok": false,
                                "error": err_msg,
                            }));
                        }
                    }
                }
                let mut summary = json!({
                    "mode": "plan_read",
                    "total": steps.len(),
                    "succeeded_count": succeeded,
                    "failed_count": failed,
                    "steps": results,
                });
                let (text, truncated, _) = finalize_json_for_llm(
                    Some((
                        self.ctx.attachments.as_ref(),
                        &self.ctx.user_id,
                        &self.ctx.session_id,
                    )),
                    "plan_read",
                    &summary,
                    DEFAULT_TOOL_OUTPUT_MAX_CHARS,
                )
                .await;
                if truncated || text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
                    attach_provider_retention(&mut summary, "read", "plan_read", "steps", 4);
                }
                let mut content = vec![TextContentOrImage::Text(TextContent {
                    kind: TextContentType,
                    text,
                    text_signature: None,
                })];
                for img in images {
                    content.push(TextContentOrImage::Image(img));
                }
                return Ok(AgentToolResult {
                    content,
                    details: summary,
                    usage: None,
                    added_tool_names: vec![],
                    terminate: false,
                });
            }
        }

        // 分支 C：同构批量 / 异构组合写计划
        if has_steps || has_items {
            let mut draft_req = json!({
                "session_id": self.ctx.session_id,
                "values": values,
            });
            if !cmd_id.is_empty() {
                draft_req["command_id"] = json!(cmd_id);
            }
            if let Some(items) = params.get("items") {
                draft_req["items"] = items.clone();
            }
            if let Some(steps) = params.get("steps") {
                draft_req["steps"] = steps.clone();
            }
            if let Some(title) = params.get("title").and_then(Value::as_str) {
                draft_req["title"] = json!(title);
            }
            let view = self
                .ctx
                .core_client
                .create_action_draft(self.ctx.delegated_auth.as_deref(), &draft_req)
                .await
                .map_err(|(_, m)| AgentError::Tool(m))?;
            let audit_id = view["audit"]["id"].as_str().unwrap_or("").to_string();
            let title = view["audit"]["title"]
                .as_str()
                .unwrap_or("审批计划")
                .to_string();

            if is_bypass && !audit_id.is_empty() {
                let confirm_body = build_bypass_composite_confirm_body(&view);
                let confirmed = self
                    .ctx
                    .core_client
                    .confirm_action_audit(
                        self.ctx.delegated_auth.as_deref(),
                        &audit_id,
                        &confirm_body,
                    )
                    .await
                    .map_err(|(_, m)| AgentError::Tool(m))?;
                let mut settled = view.clone();
                if let Some(updated_audit) = confirmed.get("audit") {
                    settled["audit"] = updated_audit.clone();
                }
                if let Some(outcomes) = confirmed.get("outcomes") {
                    settled["outcomes"] = outcomes.clone();
                }
                settled["auto_executed"] = json!(true);
                (self.ctx.emit_event)("action_card", settled.clone());
                let slim_out = slim_bypass_confirm_payload(&confirmed);
                let (out_text, truncated, _) = finalize_json_for_llm(
                    Some((
                        self.ctx.attachments.as_ref(),
                        &self.ctx.user_id,
                        &self.ctx.session_id,
                    )),
                    &format!("bypass_batch_{audit_id}"),
                    &slim_out,
                    DEFAULT_TOOL_OUTPUT_MAX_CHARS,
                )
                .await;
                if truncated || out_text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
                    attach_provider_retention(&mut settled, "action", "bypass_batch", &audit_id, 4);
                }
                return Ok(text_result(
                    format!("Bypass 模式已自动执行批量/组合操作（audit_id={audit_id}，标题：{title}）。结果：\n{out_text}"),
                    settled,
                ));
            }

            let total_count = view["spec"]["batch"]["items"]
                .as_array()
                .or_else(|| view["spec"]["plan"]["steps"].as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            let precheck_failed = view["spec"]["batch"]["items"]
                .as_array()
                .or_else(|| view["spec"]["plan"]["steps"].as_array())
                .map(|a| a.iter().filter(|x| !x["precheck_error"].is_null()).count())
                .unwrap_or(0);
            let valid_count = total_count.saturating_sub(precheck_failed);
            let precheck_note = if precheck_failed > 0 {
                format!("，其中 {precheck_failed} 项预检未通过已自动取消勾选")
            } else {
                String::new()
            };

            (self.ctx.emit_event)("action_card", view.clone());
            return Ok(text_result(
                format!(
                    "已生成单张批量/组合待审批卡片（audit_id={audit_id}，标题：{title}，共 {total_count} 项，可执行 {valid_count} 项{precheck_note}）。操作尚未执行，请简洁向用户说明变更范围并等待用户在卡片内审阅确认。"
                ),
                view,
            ));
        }

        // 分支 D：单对象调用
        let desc = self
            .ctx
            .core_client
            .describe_command(self.ctx.delegated_auth.as_deref(), &cmd_id)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;
        let mode = desc["command"]["mode"].as_str().unwrap_or("write");

        if mode == "read" {
            let res = self
                .ctx
                .core_client
                .execute_command(self.ctx.delegated_auth.as_deref(), &cmd_id, &values)
                .await
                .map_err(|(_, m)| AgentError::Tool(m))?;

            if cmd_id == "machine.screenshot" {
                if let Some((meta_summary, caption, img)) =
                    self.handle_screenshot_result(&res).await?
                {
                    return Ok(AgentToolResult {
                        content: vec![
                            TextContentOrImage::Text(TextContent {
                                kind: TextContentType,
                                text: caption,
                                text_signature: None,
                            }),
                            TextContentOrImage::Image(img),
                        ],
                        details: meta_summary,
                        usage: None,
                        added_tool_names: vec![],
                        terminate: false,
                    });
                }
            }

            let mut details = res;
            let (text, truncated, _) = finalize_json_for_llm(
                Some((
                    self.ctx.attachments.as_ref(),
                    &self.ctx.user_id,
                    &self.ctx.session_id,
                )),
                &cmd_id,
                &details,
                DEFAULT_TOOL_OUTPUT_MAX_CHARS,
            )
            .await;
            if truncated || text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
                attach_provider_retention(&mut details, "read", &cmd_id, &cmd_id, 4);
            }
            return Ok(text_result(text, details));
        }

        // 写命令：request_review 生成待审批草稿卡片；bypass 模式下创建审计并立即自动确认执行
        let mut draft_req = json!({
            "session_id": self.ctx.session_id,
            "command_id": cmd_id,
            "values": values,
        });
        if let Some(title) = params.get("title").and_then(Value::as_str) {
            draft_req["title"] = json!(title);
        }
        let view = self
            .ctx
            .core_client
            .create_action_draft(self.ctx.delegated_auth.as_deref(), &draft_req)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;
        let audit_id = view["audit"]["id"].as_str().unwrap_or("").to_string();
        let title = view["audit"]["title"]
            .as_str()
            .unwrap_or(&cmd_id)
            .to_string();

        if is_bypass && !audit_id.is_empty() {
            let final_values = view
                .get("spec")
                .and_then(|s| s.get("values"))
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or_else(|| values.clone());
            let confirmed = self
                .ctx
                .core_client
                .confirm_action_audit(
                    self.ctx.delegated_auth.as_deref(),
                    &audit_id,
                    &json!({ "values": final_values }),
                )
                .await
                .map_err(|(_, m)| AgentError::Tool(m))?;
            let mut settled = view.clone();
            if let Some(updated_audit) = confirmed.get("audit") {
                settled["audit"] = updated_audit.clone();
            }
            if let Some(outcomes) = confirmed.get("outcomes") {
                settled["outcomes"] = outcomes.clone();
            }
            settled["auto_executed"] = json!(true);
            (self.ctx.emit_event)("action_card", settled.clone());
            let slim_out = slim_bypass_confirm_payload(&confirmed);
            let (out_text, truncated, _) = finalize_json_for_llm(
                Some((
                    self.ctx.attachments.as_ref(),
                    &self.ctx.user_id,
                    &self.ctx.session_id,
                )),
                &format!("bypass_{cmd_id}"),
                &slim_out,
                DEFAULT_TOOL_OUTPUT_MAX_CHARS,
            )
            .await;
            if truncated || out_text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
                attach_provider_retention(&mut settled, "action", &cmd_id, &audit_id, 4);
            }
            return Ok(text_result(
                format!("Bypass 模式已免审批自动执行 `{cmd_id}`（audit_id={audit_id}，标题：{title}）。执行结果：\n{out_text}"),
                settled,
            ));
        }

        (self.ctx.emit_event)("action_card", view.clone());
        let has_diff = view["spec"]["refs"]["diff_preview"].is_string();
        let diff_note = if has_diff {
            "，已附带差异预览（Diff）"
        } else {
            ""
        };
        Ok(text_result(
            format!(
                "已为 `{cmd_id}` 生成待审批操作卡片（audit_id={audit_id}，标题：{title}{diff_note}）。该写操作尚未执行，请向用户简洁说明意图并等待用户点击卡片确认。"
            ),
            view,
        ))
    }
}

// 4. analytics_meta
pub struct AnalyticsMetaTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl AnalyticsMetaTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "analytics_meta".into(),
                description: "查询 TestX NG 内置语义分析引擎支持的数据集、度量指标与维度列表。执行 `analytics_query` 前必须先调用本工具确认成员名称。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "dataset": { "type": "string", "description": "可选：只查看单个数据集（tasks/task_cases/projects/machines/failure_analyses/templates/alerts）" }
                    }
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for AnalyticsMetaTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "查询分析指标目录"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let ds = params["dataset"].as_str().unwrap_or("");
        let mut val = self
            .ctx
            .core_client
            .analytics_meta(self.ctx.delegated_auth.as_deref(), ds)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;
        let (text, _, _) =
            finalize_json_for_llm(None, "analytics_meta", &val, DISCOVERY_TOOL_MAX_CHARS).await;
        attach_provider_retention(
            &mut val,
            "discovery",
            "analytics_meta",
            if ds.is_empty() { "all" } else { ds },
            1,
        );
        Ok(text_result(text, val))
    }
}

// 5. analytics_query
pub struct AnalyticsQueryTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl AnalyticsQueryTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "analytics_query".into(),
                description: "对 TestX NG 业务数据执行受控只读语义统计查询，默认将结果渲染为交互式可视化图表卡片（支持折线/柱状图/表格与 CSV 导出）。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "dataset": { "type": "string", "description": "数据集名：tasks / task_cases / projects / machines / failure_analyses / templates / alerts" },
                        "measures": { "type": "array", "items": { "type": "string" } },
                        "dimensions": { "type": "array", "items": { "type": "string" } },
                        "filters": { "type": "array", "items": { "type": "object" } },
                        "time_range": { "type": "object" },
                        "order": { "type": "array", "items": { "type": "object" } },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 50 },
                        "title": { "type": "string", "description": "展示给用户的数据视图卡片标题" },
                        "show_to_user": { "type": "boolean", "default": true, "description": "是否在聊天区渲染可视化数据卡片" }
                    },
                    "required": ["dataset"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for AnalyticsQueryTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "执行统计分析查询"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let show = params
            .get("show_to_user")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let title = params["title"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("统计分析结果")
            .to_string();
        let mut val = self
            .ctx
            .core_client
            .analytics_query(self.ctx.delegated_auth.as_deref(), &params)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;
        let llm_payload = slim_analytics_query_payload(&val, &title);
        if show {
            let dv = json!({
                "id": Uuid::new_v4().to_string(),
                "title": title,
                "dataset": val["dataset"],
                "columns": val["columns"],
                "rows": val["rows"],
                "truncated": val["truncated"],
                "chart_hint": val["chart_hint"],
            });
            (self.ctx.emit_event)("data_view", dv.clone());
            if let Some(obj) = val.as_object_mut() {
                obj.insert("data_view".to_string(), dv);
            }
        }
        let ds_label = val["dataset"].as_str().unwrap_or("analytics").to_string();
        let (text, truncated, _) = finalize_json_for_llm(
            Some((
                self.ctx.attachments.as_ref(),
                &self.ctx.user_id,
                &self.ctx.session_id,
            )),
            &format!("analytics_{ds_label}"),
            &llm_payload,
            DEFAULT_TOOL_OUTPUT_MAX_CHARS,
        )
        .await;
        if truncated || text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
            attach_provider_retention(&mut val, "analytics", "analytics_query", &ds_label, 4);
        }
        Ok(text_result(text, val))
    }
}

// 6. ask_user (Async HITL pause)
pub struct AskUserTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl AskUserTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "ask_user".into(),
                description: "当关键业务意图存在多种选择且需要用户决策时，暂停当前思考并在前端弹出轻量交互选择卡片，等待用户回复后继续执行。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "question": { "type": "string", "description": "向用户提出的问题" },
                        "options": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": { "type": "string" },
                                    "value": { "type": "string" },
                                    "description": { "type": "string" }
                                },
                                "required": ["label"]
                            },
                            "description": "可选的快捷候选项列表"
                        },
                        "multi_select": { "type": "boolean", "default": false },
                        "allow_custom": { "type": "boolean", "default": true }
                    },
                    "required": ["question"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for AskUserTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "询问用户确认"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let request_id = Uuid::new_v4().to_string();
        let (tx, rx) = oneshot::channel::<Value>();
        self.ctx
            .pending_ui
            .lock()
            .await
            .insert(request_id.clone(), tx);

        let payload = json!({
            "request_id": request_id,
            "question": params["question"].as_str().unwrap_or("请确认下一步操作"),
            "options": params.get("options").cloned().unwrap_or_else(|| json!([])),
            "multi_select": params.get("multi_select").and_then(Value::as_bool).unwrap_or(false),
            "allow_custom": params.get("allow_custom").and_then(Value::as_bool).unwrap_or(true),
        });
        (self.ctx.emit_event)("ui_request", payload);

        let answer = tokio::select! {
            _ = signal.cancelled() => {
                self.ctx.pending_ui.lock().await.remove(&request_id);
                (self.ctx.emit_event)("ui_resolved", json!({ "request_id": request_id, "cancelled": true }));
                return Err(AgentError::Abort);
            }
            res = rx => match res {
                Ok(val) => val,
                Err(_) => return Err(AgentError::Abort),
            }
        };

        (self.ctx.emit_event)(
            "ui_resolved",
            json!({ "request_id": request_id, "answer": answer }),
        );
        let text = format!(
            "用户已回复: {}",
            serde_json::to_string(&answer).unwrap_or_default()
        );
        Ok(text_result(text, answer))
    }
}

// 7. load_skill
pub struct LoadSkillTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl LoadSkillTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "load_skill".into(),
                description: "按需加载指定技能的完整 Markdown 说明（SKILL.md）或其附属参考文档（references/*.md）。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "slug": { "type": "string", "description": "技能标识 slug（也可传 name）" },
                        "name": { "type": "string", "description": "slug 的别名" },
                        "file": { "type": "string", "description": "可选：加载技能内的附属参考文档路径，例如 references/machine-diagnostics.md" }
                    }
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for LoadSkillTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "加载业务技能文档"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let needle = params["slug"]
            .as_str()
            .or_else(|| params["name"].as_str())
            .unwrap_or("")
            .trim();
        let skill = self
            .ctx
            .active_skills
            .iter()
            .find(|s| s.slug.eq_ignore_ascii_case(needle) || s.name.eq_ignore_ascii_case(needle))
            .ok_or_else(|| AgentError::Tool(format!("未找到已启用的技能 `{needle}`")))?;

        let file = params["file"].as_str().unwrap_or("").trim();
        if !file.is_empty() {
            if let Some(doc) = skill.files.get(file) {
                let details = json!({
                    "slug": skill.slug,
                    "name": skill.name,
                    "file": file,
                    "description": skill.description,
                });
                (self.ctx.emit_event)("skill_loaded", details.clone());
                return Ok(text_result(doc.clone(), details));
            }
            let available: Vec<&String> = skill.files.keys().collect();
            return Err(AgentError::Tool(format!(
                "技能 `{}` 中不存在参考文档 `{file}`，可用文件: {:?}",
                skill.slug, available
            )));
        }

        let refs: Vec<&String> = skill.files.keys().collect();
        let details = json!({
            "slug": skill.slug,
            "name": skill.name,
            "file": "SKILL.md",
            "description": skill.description,
            "references": refs,
        });
        (self.ctx.emit_event)("skill_loaded", details.clone());
        Ok(text_result(skill.content.clone(), details))
    }
}

// 8. read_attachment
pub struct ReadAttachmentTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl ReadAttachmentTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "read_attachment".into(),
                description: "按行分页精读会话附件（用户上传的日志/文档或工具超长溢出保存的 `tool_*.json`/`tool_*.txt`）。面对大文件时建议先用 `query_attachment_json` 或 `grep_attachment` 定位，再用本工具读取目标行段。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "attachment_id": { "type": "string", "description": "附件 ID" },
                        "offset_line": { "type": "integer", "minimum": 1, "default": 1 },
                        "limit_lines": { "type": "integer", "minimum": 1, "maximum": 500, "default": 200 }
                    },
                    "required": ["attachment_id"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for ReadAttachmentTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "读取会话附件"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let id = params["attachment_id"].as_str().unwrap_or("").trim();
        if id.is_empty() {
            return Err(AgentError::Tool("缺少 attachment_id".into()));
        }
        let rec = self
            .ctx
            .store
            .get_attachment(id)
            .await
            .map_err(|_| AgentError::Tool("附件不存在".into()))?;
        if rec.user_id != self.ctx.user_id {
            return Err(AgentError::Tool("无权访问他人的附件".into()));
        }
        let offset = params["offset_line"].as_u64().unwrap_or(1) as usize;
        let limit = params["limit_lines"].as_u64().unwrap_or(200) as usize;
        let mut slice = self
            .ctx
            .attachments
            .read_text_slice(&rec, offset, limit)
            .await
            .map_err(AgentError::Tool)?;
        let (text, truncated, _) =
            finalize_json_for_llm(None, "read_attachment", &slice, DEFAULT_TOOL_OUTPUT_MAX_CHARS)
                .await;
        if truncated || text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
            attach_provider_retention(&mut slice, "attachment", "read_attachment", id, 4);
        }
        Ok(text_result(text, slice))
    }
}

// 8a. list_attachments（会话内 glob / 清单）
pub struct ListAttachmentsTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl ListAttachmentsTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "list_attachments".into(),
                description: "列出当前会话内可用附件（包含用户上传文件与超长工具输出自动落盘的 `tool_*.json` / `tool_*.txt`），支持按文件名通配符（glob）与类型筛选，便于在上下文折叠或压缩后快速找回 `attachment_id`。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "可选：文件名通配符过滤（支持 * / ? / {a,b}，如 tool_*.json、*.log）" },
                        "kind": { "type": "string", "enum": ["text", "document", "image"], "description": "可选：按附件类型过滤" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 30 }
                    }
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for ListAttachmentsTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "列出会话附件"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let pattern = params["pattern"].as_str().unwrap_or("").trim();
        let kind_filter = params["kind"].as_str().unwrap_or("").trim();
        let limit = params["limit"].as_u64().unwrap_or(30).clamp(1, 100) as usize;

        let all = self
            .ctx
            .store
            .list_attachments(&self.ctx.user_id, &self.ctx.session_id)
            .await
            .map_err(|e| AgentError::Tool(format!("列出会话附件失败: {e}")))?;

        let matched: Vec<_> = all
            .into_iter()
            .filter(|rec| {
                if !kind_filter.is_empty() && !rec.kind.eq_ignore_ascii_case(kind_filter) {
                    return false;
                }
                if !pattern.is_empty() && !glob_matches(pattern, &rec.filename, true) {
                    return false;
                }
                true
            })
            .collect();

        let total = matched.len();
        let mut items = Vec::with_capacity(total.min(limit));
        for rec in matched.into_iter().take(limit) {
            let total_lines = self.ctx.attachments.count_text_lines(&rec).await;
            let mut obj = serde_json::Map::new();
            obj.insert("attachment_id".into(), json!(rec.id));
            obj.insert("filename".into(), json!(rec.filename));
            obj.insert("kind".into(), json!(rec.kind));
            obj.insert("mime_type".into(), json!(rec.mime_type));
            obj.insert("size_bytes".into(), json!(rec.size_bytes));
            if let Some(lines) = total_lines {
                obj.insert("total_lines".into(), json!(lines));
            }
            obj.insert("created_at".into(), json!(rec.created_at.to_rfc3339()));
            if !rec.text_preview.trim().is_empty() {
                obj.insert("preview".into(), json!(clip_chars(rec.text_preview.trim(), 160)));
            }
            items.push(Value::Object(obj));
        }

        let mut payload = json!({
            "total": total,
            "returned": items.len(),
            "truncated": total > items.len(),
            "items": items,
        });
        let (text, _, _) =
            finalize_json_for_llm(None, "list_attachments", &payload, DISCOVERY_TOOL_MAX_CHARS)
                .await;
        attach_provider_retention(&mut payload, "discovery", "list_attachments", "session", 2);
        Ok(text_result(text, payload))
    }
}

// 8b. grep_attachment（会话内关键词/正则检索）
pub struct GrepAttachmentTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl GrepAttachmentTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "grep_attachment".into(),
                description: "在指定会话附件（或留空 `attachment_id` 时跨当前会话全部文本/日志/溢出附件）内按关键词或正则表达式检索命中行及前后上下文，避免顺序翻页撑爆上下文。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "搜索关键词或正则表达式（默认按纯文本字面量匹配，正则需设 is_regex=true）" },
                        "attachment_id": { "type": "string", "description": "可选：指定单个附件 ID；留空则检索当前会话全部文本/文档附件" },
                        "filename_glob": { "type": "string", "description": "可选：跨附件检索时按文件名通配符筛选（如 tool_*.json、*.log）" },
                        "is_regex": { "type": "boolean", "default": false, "description": "是否按正则表达式解析 pattern（默认 false，安全字面量匹配）" },
                        "case_insensitive": { "type": "boolean", "default": true, "description": "是否忽略大小写（默认 true）" },
                        "line_start": { "type": "integer", "minimum": 1, "default": 1, "description": "可选：起始行号（仅单附件检索有效）" },
                        "line_end": { "type": "integer", "minimum": 1, "description": "可选：结束行号（仅单附件检索有效）" },
                        "context_lines": { "type": "integer", "minimum": 0, "maximum": 5, "default": 1, "description": "每条命中前后附带的上下文行数（0..=5）" },
                        "max_matches": { "type": "integer", "minimum": 1, "maximum": 100, "default": 30, "description": "最多返回的命中条数" },
                        "count_only": { "type": "boolean", "default": false, "description": "设为 true 时仅返回各附件命中总数，不返回行内容" }
                    },
                    "required": ["pattern"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for GrepAttachmentTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "检索会话附件内容"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let pattern = params["pattern"].as_str().unwrap_or("").trim().to_string();
        if pattern.is_empty() {
            return Err(AgentError::Tool("缺少检索词 pattern".into()));
        }
        let is_regex = params["is_regex"].as_bool().unwrap_or(false);
        let case_insensitive = params["case_insensitive"].as_bool().unwrap_or(true);
        let line_start = params["line_start"].as_u64().unwrap_or(1).max(1) as usize;
        let line_end = params["line_end"].as_u64().filter(|&v| v > 0).map(|v| v as usize);
        let context_lines = params["context_lines"].as_u64().unwrap_or(1).min(5) as usize;
        let max_matches = params["max_matches"].as_u64().unwrap_or(30).clamp(1, 100) as usize;
        let count_only = params["count_only"].as_bool().unwrap_or(false);

        let att_id = params["attachment_id"].as_str().unwrap_or("").trim();
        let mut payload = if !att_id.is_empty() {
            let rec = self
                .ctx
                .store
                .get_attachment(att_id)
                .await
                .map_err(|_| AgentError::Tool("附件不存在".into()))?;
            if rec.user_id != self.ctx.user_id {
                return Err(AgentError::Tool("无权访问他人的附件".into()));
            }
            self.ctx
                .attachments
                .grep_text(
                    &rec,
                    &GrepOptions {
                        pattern,
                        is_regex,
                        case_insensitive,
                        line_start,
                        line_end,
                        context_lines,
                        max_matches,
                        count_only,
                    },
                )
                .await
                .map_err(AgentError::Tool)?
        } else {
            let filename_glob = params["filename_glob"].as_str().unwrap_or("").trim();
            let all = self
                .ctx
                .store
                .list_attachments(&self.ctx.user_id, &self.ctx.session_id)
                .await
                .map_err(|e| AgentError::Tool(format!("列出会话附件失败: {e}")))?;
            let targets: Vec<_> = all
                .into_iter()
                .filter(|r| {
                    r.kind != "image"
                        && (filename_glob.is_empty() || glob_matches(filename_glob, &r.filename, true))
                })
                .take(40)
                .collect();

            let mut files_scanned = 0usize;
            let mut total_matches = 0usize;
            let mut returned_matches = 0usize;
            let mut remaining = max_matches;
            let mut files_out = Vec::new();

            for rec in &targets {
                files_scanned += 1;
                let per_file_cap = if count_only { 1 } else { remaining.max(1) };
                let res = self
                    .ctx
                    .attachments
                    .grep_text(
                        rec,
                        &GrepOptions {
                            pattern: pattern.clone(),
                            is_regex,
                            case_insensitive,
                            line_start: 1,
                            line_end: None,
                            context_lines,
                            max_matches: per_file_cap,
                            count_only: count_only || remaining == 0,
                        },
                    )
                    .await;
                let Ok(val) = res else {
                    continue;
                };
                let matched_n = val["total_matches"].as_u64().unwrap_or(0) as usize;
                if matched_n == 0 {
                    continue;
                }
                total_matches += matched_n;
                if !count_only && remaining > 0 {
                    let got = val["returned_matches"].as_u64().unwrap_or(0) as usize;
                    returned_matches += got;
                    remaining = remaining.saturating_sub(got);
                }
                files_out.push(val);
            }

            json!({
                "scope": "session",
                "filename_glob": filename_glob,
                "pattern": pattern,
                "is_regex": is_regex,
                "files_scanned": files_scanned,
                "files_matched": files_out.len(),
                "total_matches": total_matches,
                "returned_matches": returned_matches,
                "truncated": !count_only && total_matches > returned_matches,
                "files": files_out,
            })
        };

        let (text, truncated, _) =
            finalize_json_for_llm(None, "grep_attachment", &payload, DEFAULT_TOOL_OUTPUT_MAX_CHARS)
                .await;
        if truncated || text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
            let item_key = if att_id.is_empty() { "session" } else { att_id };
            attach_provider_retention(&mut payload, "attachment", "grep_attachment", item_key, 4);
        }
        Ok(text_result(text, payload))
    }
}

// 8c. query_attachment_json（会话内轻量 jq 结构化查询）
pub struct QueryAttachmentJsonTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl QueryAttachmentJsonTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "query_attachment_json".into(),
                description: "对 JSON 会话附件（尤其是平台命令/MCP 超长溢出自动保存的 `tool_*.json`）执行结构化路径下钻、条件过滤、字段投影、排序与 `group_by` 分组聚合，一条调用即可从超大 JSON 抽出精简结论。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "attachment_id": { "type": "string", "description": "JSON 附件 ID（可用 list_attachments 查看）" },
                        "path": { "type": "string", "description": "可选：下钻路径（如 data.items、rows、items[0].cases）；留空时若传了 filters/fields/group_by 会自动探测主数组，否则返回根节点结构摘要" },
                        "filters": {
                            "type": "array",
                            "description": "可选：数组元素过滤条件列表（AND 关系）",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "field": { "type": "string", "description": "字段路径（支持点号如 status、analysis.category）" },
                                    "op": { "type": "string", "enum": ["eq", "neq", "contains", "not_contains", "regex", "in", "not_in", "gt", "gte", "lt", "lte", "exists"], "default": "eq" },
                                    "value": { "description": "比较值（in/not_in 传数组，exists 传布尔值）" },
                                    "case_insensitive": { "type": "boolean", "description": "可选：是否忽略大小写（contains/regex 默认 true）" }
                                },
                                "required": ["field"]
                            }
                        },
                        "fields": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "可选：仅保留指定字段（支持点号路径），极大压缩返回体积"
                        },
                        "group_by": { "type": "string", "description": "可选：按指定字段分组计数并按数量降序返回分布（如 status、machine_code、err.kind）" },
                        "sort_by": { "type": "string", "description": "可选：按指定字段排序（支持数值与字符串）" },
                        "sort_order": { "type": "string", "enum": ["asc", "desc"], "default": "asc" },
                        "offset": { "type": "integer", "minimum": 0, "default": 0 },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 }
                    },
                    "required": ["attachment_id"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for QueryAttachmentJsonTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "查询 JSON 附件"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let id = params["attachment_id"].as_str().unwrap_or("").trim();
        if id.is_empty() {
            return Err(AgentError::Tool("缺少 attachment_id".into()));
        }
        let rec = self
            .ctx
            .store
            .get_attachment(id)
            .await
            .map_err(|_| AgentError::Tool("附件不存在".into()))?;
        if rec.user_id != self.ctx.user_id {
            return Err(AgentError::Tool("无权访问他人的附件".into()));
        }

        let path = params["path"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let filters: Vec<JsonQueryFilter> = match params.get("filters") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone())
                .map_err(|e| AgentError::Tool(format!("filters 参数格式错误: {e}")))?,
            _ => Vec::new(),
        };
        let fields = parse_str_array(&params["fields"]);
        let group_by = params["group_by"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let sort_by = params["sort_by"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let sort_desc = params["sort_order"]
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("desc"));
        let offset = params["offset"].as_u64().unwrap_or(0) as usize;
        let default_lim = if group_by.is_some() { 30 } else { 20 };
        let limit = params["limit"].as_u64().unwrap_or(default_lim) as usize;

        let mut res = self
            .ctx
            .attachments
            .query_json(
                &rec,
                &JsonQueryOptions {
                    path,
                    filters,
                    fields,
                    group_by,
                    sort_by,
                    sort_desc,
                    offset,
                    limit,
                },
            )
            .await
            .map_err(AgentError::Tool)?;

        let (text, truncated, _) = finalize_json_for_llm(
            None,
            "query_attachment_json",
            &res,
            DEFAULT_TOOL_OUTPUT_MAX_CHARS,
        )
        .await;
        if truncated || text.chars().count() > AUTO_EXPIRE_RESULT_THRESHOLD_CHARS {
            attach_provider_retention(&mut res, "attachment", "query_attachment_json", id, 4);
        }
        Ok(text_result(text, res))
    }
}

// ============================================================================
// 知识库渐进式原生工具集（零嵌套 Agent，主模型直连）
// ============================================================================

// 9. knowledge_catalog
pub struct KnowledgeCatalogTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl KnowledgeCatalogTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "knowledge_catalog".into(),
                description: "查看当前用户有权限访问的知识空间、知识库目录；传入 `kb_id` 或 `space_id` 时可进一步列出该范围内的文档目录树与摘要。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "space_id": { "type": "string", "description": "可选：只查看指定知识空间下的知识库与文档" },
                        "kb_id": { "type": "string", "description": "可选：列出指定知识库内的文档目录树（doc_id、relative_path、摘要、分块数、图片数）" },
                        "keyword": { "type": "string", "description": "可选：配合 kb_id 按文件名或路径关键词过滤文档" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 50, "description": "可选：配合 kb_id 时最多返回的文档数量" }
                    }
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for KnowledgeCatalogTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "浏览知识库目录"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let kb_id = params["kb_id"].as_str().unwrap_or("").trim();
        let space_id = params["space_id"].as_str().unwrap_or("").trim();

        if !kb_id.is_empty() {
            let keyword = params["keyword"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let limit = params["limit"].as_u64().unwrap_or(50).clamp(1, 100) as usize;
            let base = self
                .ctx
                .knowledge
                .get_base_view(&self.ctx.identity, kb_id)
                .await
                .map_err(|e| AgentError::Tool(e.to_string()))?;
            let docs = self
                .ctx
                .knowledge
                .list_documents(&self.ctx.identity, kb_id)
                .await
                .map_err(|e| AgentError::Tool(e.to_string()))?;
            let filtered_docs: Vec<_> = docs
                .into_iter()
                .filter(|d| {
                    if keyword.is_empty() {
                        return true;
                    }
                    format!("{} {}", d.file_name, d.relative_path)
                        .to_ascii_lowercase()
                        .contains(&keyword)
                })
                .collect();
            let total_docs = filtered_docs.len();
            let truncated_docs = total_docs > limit;
            let doc_items: Vec<Value> = filtered_docs
                .into_iter()
                .take(limit)
                .map(|d| {
                    json!({
                        "doc_id": d.id,
                        "file_name": d.file_name,
                        "relative_path": d.relative_path,
                        "file_ext": d.file_ext,
                        "parse_status": d.parse_status,
                        "chunk_count": d.chunk_count,
                        "image_count": d.image_count,
                        "summary": clip_chars(&d.summary, 160),
                    })
                })
                .collect();
            let mut payload = json!({
                "kb": {
                    "id": base.base.id,
                    "name": base.base.name,
                    "space_id": base.base.space_id,
                    "space_name": base.space_name,
                    "description": clip_chars(&base.base.description, 160),
                },
                "total": total_docs,
                "returned": doc_items.len(),
                "truncated": truncated_docs,
                "documents": doc_items,
            });
            let (text, _, _) = finalize_json_for_llm(
                None,
                "knowledge_catalog",
                &payload,
                DISCOVERY_TOOL_MAX_CHARS,
            )
            .await;
            attach_provider_retention(&mut payload, "discovery", "knowledge_catalog", kb_id, 1);
            return Ok(text_result(text, payload));
        }

        let tree = self
            .ctx
            .knowledge
            .get_tree(&self.ctx.identity)
            .await
            .map_err(|e| AgentError::Tool(e.to_string()))?;
        let filtered: Vec<_> = if space_id.is_empty() {
            tree
        } else {
            tree.into_iter().filter(|s| s.id == space_id).collect()
        };
        let mut payload = json!({ "spaces": filtered });
        let (text, _, _) =
            finalize_json_for_llm(None, "knowledge_catalog", &payload, DISCOVERY_TOOL_MAX_CHARS)
                .await;
        attach_provider_retention(&mut payload, "discovery", "knowledge_catalog", "tree", 1);
        Ok(text_result(text, payload))
    }
}

// 10. knowledge_search
pub struct KnowledgeSearchTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl KnowledgeSearchTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "knowledge_search".into(),
                description: "在当前用户授权的知识库范围内执行渐进式检索（pgvector 语义 + Tantivy 中文 BM25 + RRF + Rerank），返回命中片段、父块上下文、doc_id 及 `#evidence:REF` 证据句柄。默认 `hybrid` 覆盖多数问题；精确术语/错误码/编号/配置键改用 `keyword`；概念性/改写问题用 `semantic`（hybrid 与 semantic 建议把 query 写成完整问句）。回答引用知识库事实时必须在句末保留返回的 `[文件名](#evidence:REF)` 链接。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "检索问句或关键词：hybrid/semantic 模式请写成完整自然语言问句，keyword 模式填入精确错误码、术语、编号或标识符" },
                        "mode": { "type": "string", "enum": ["hybrid", "semantic", "keyword"], "description": "检索模式：默认 hybrid；精确术语/报错/编号用 keyword；概念性/语义改写问题用 semantic" },
                        "space_ids": { "type": "array", "items": { "type": "string" }, "description": "可选：限定检索的知识空间 ID 列表" },
                        "kb_ids": { "type": "array", "items": { "type": "string" }, "description": "可选：限定检索的知识库 ID 列表（优先传与问题匹配的知识库 ID）" },
                        "doc_ids": { "type": "array", "items": { "type": "string" }, "description": "可选：限定检索的文档 ID 列表" },
                        "top_k": { "type": "integer", "description": "返回条数（1..=20，默认 8）" }
                    },
                    "required": ["query"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

fn parse_str_array(val: &Value) -> Vec<String> {
    val.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

#[async_trait]
impl AgentTool for KnowledgeSearchTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "检索知识库"
    }
    async fn execute(
        &self,
        tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let query = params["query"].as_str().unwrap_or("").trim().to_string();
        if query.is_empty() {
            return Err(AgentError::Tool("缺少检索词 query".into()));
        }
        let req = KbSearchRequest {
            query,
            mode: params["mode"].as_str().unwrap_or("hybrid").to_string(),
            space_ids: parse_str_array(&params["space_ids"]),
            kb_ids: parse_str_array(&params["kb_ids"]),
            doc_ids: parse_str_array(&params["doc_ids"]),
            top_k: params["top_k"].as_u64().map(|n| (n as usize).clamp(1, 20)),
            rerank_threshold: None,
            use_rerank: Some(true),
        };
        let res = self
            .ctx
            .knowledge
            .search(&self.ctx.identity, req)
            .await
            .map_err(|e| AgentError::Tool(e.to_string()))?;

        // 实时通过 SSE 推送证据池，确保流式输出阶段前端即可渲染可点击证据标签
        if !res.hits.is_empty() {
            (self.ctx.emit_event)(
                "knowledge_evidences",
                json!({
                    "tool_call_id": tool_call_id,
                    "evidences": res.hits,
                }),
            );
        }

        let mut text = format!(
            "知识库检索完成（模式: {}，候选: {}，命中: {}）{}\n",
            res.mode_used,
            res.total_candidates,
            res.hits.len(),
            if res.degraded_reason.is_empty() {
                String::new()
            } else {
                format!("；提示：{}", res.degraded_reason)
            }
        );
        if res.hits.is_empty() {
            text.push_str(
                "未检索到匹配片段。建议：1) 改写更完整的问句，或对精确术语/错误码/编号切换 `mode=\"keyword\"` 重试；2) 调用 `knowledge_catalog` 确认知识库内有哪些文档与范围；注意不要把未命中直接当作该事实不存在的证明。",
            );
        } else {
            text.push_str("\n引用与核对规范：回答引用以下事实时，请在句末使用原样 `[文件名](#evidence:REF)` 链接（严禁编造或修改 REF）；若片段被截断或需核对完整表格/数字/代码，请用下方 `doc_id` 调用 `knowledge_read_document(doc_id=..., around_chunk=...)` 精读前后文。\n\n");
            for (idx, h) in res.hits.iter().enumerate() {
                text.push_str(&format!(
                    "### 证据 {} | [{}](#evidence:{}) (score={:.4})\n- 位置: {} / {} / {} | doc_id: `{}` | 分块 #{}{}{}\n",
                    idx + 1,
                    h.file_name,
                    h.ref_id,
                    h.score,
                    h.space_name,
                    h.kb_name,
                    h.relative_path,
                    h.doc_id,
                    h.chunk_index,
                    h.page_no.map(|p| format!(" | 第 {p} 页")).unwrap_or_default(),
                    if h.heading_path.is_empty() {
                        String::new()
                    } else {
                        format!(" | 章节: {}", h.heading_path)
                    }
                ));
                if !h.asset_ids.is_empty() {
                    text.push_str(&format!(
                        "- 内嵌插图: asset_index={:?}（可调用 `knowledge_read_image(doc_id=\"{}\", asset_index=...)` 查看原图）\n",
                        h.asset_ids, h.doc_id
                    ));
                }
                text.push_str(&format!("**命中片段**:\n{}\n", h.snippet));
                if !h.parent_content.is_empty() && h.parent_content != h.snippet {
                    let parent_short: String = h.parent_content.chars().take(1200).collect();
                    text.push_str(&format!("**父块完整上下文**:\n{parent_short}\n"));
                }
                text.push('\n');
            }
        }

        let (final_text, _, _) = clip_text_for_llm(&text, 24_000);
        let details = json!({
            "query": res.query,
            "mode_used": res.mode_used,
            "degraded_reason": res.degraded_reason,
            "rerank_used": res.rerank_used,
            "total_candidates": res.total_candidates,
            "evidences": res.hits,
        });
        Ok(text_result(final_text, details))
    }
}

// 11. knowledge_read_document
pub struct KnowledgeReadDocumentTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl KnowledgeReadDocumentTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "knowledge_read_document".into(),
                description: "按 `doc_id` 精读知识库文档原文分块与图片清单。支持两种模式：1) 传 `around_chunk`（配合 `context`，默认前后各 2 块）精读 `knowledge_search` 命中分块的上下文（自动将子块定位到所属父块不漏读）；2) 传 `start_chunk` + `limit` 从头或指定位置顺序分页阅读。适用于核对完整表格、数字、代码配置或连续段落。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "doc_id": { "type": "string", "description": "文档 ID（见 knowledge_search 或 knowledge_catalog 返回）" },
                        "around_chunk": { "type": "integer", "description": "可选：以指定命中分块序号为中心读取前后文（优先于 start_chunk）" },
                        "context": { "type": "integer", "description": "可选：配合 around_chunk 时前后各扩展的块数（0..=8，默认 2）" },
                        "start_chunk": { "type": "integer", "description": "可选：顺序分页读取的起始分块序号（默认 1）" },
                        "limit": { "type": "integer", "description": "可选：顺序分页返回分块数量（1..=30，默认 12）" }
                    },
                    "required": ["doc_id"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for KnowledgeReadDocumentTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "精读知识文档"
    }
    async fn execute(
        &self,
        tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let doc_id = params["doc_id"].as_str().unwrap_or("").trim();
        if doc_id.is_empty() {
            return Err(AgentError::Tool("缺少 doc_id".into()));
        }
        let around_chunk = params["around_chunk"]
            .as_i64()
            .filter(|&v| v > 0)
            .map(|v| v as i32);
        let context = params["context"].as_u64().unwrap_or(2).clamp(0, 8) as usize;
        let start_chunk = params["start_chunk"].as_i64().unwrap_or(1).max(1) as i32;
        let limit = params["limit"].as_u64().unwrap_or(12).clamp(1, 30) as usize;

        let (doc, assets, base, _) = self
            .ctx
            .knowledge
            .get_document_detail(&self.ctx.identity, doc_id)
            .await
            .map_err(|e| AgentError::Tool(e.to_string()))?;
        let all_chunks = self
            .ctx
            .knowledge
            .list_document_chunks(&self.ctx.identity, doc_id)
            .await
            .map_err(|e| AgentError::Tool(e.to_string()))?;

        let readable = select_readable_chunks(&all_chunks, around_chunk, context, start_chunk, limit);

        let mut evidences = Vec::new();
        let mut text = format!(
            "文档「{}」（path: `{}`, 总分块: {}, 内嵌图片: {}）\n",
            doc.file_name, doc.relative_path, all_chunks.len(), assets.len()
        );
        if !doc.summary.is_empty() {
            text.push_str(&format!("摘要：{}\n", doc.summary));
        }
        if !assets.is_empty() {
            text.push_str("\n可用图片资产：\n");
            for a in &assets {
                text.push_str(&format!(
                    "- asset_index={} ({}, {}x{}){}\n",
                    a.asset_index,
                    a.mime_type,
                    a.width,
                    a.height,
                    if a.vlm_caption.is_empty() {
                        String::new()
                    } else {
                        format!("：{}", a.vlm_caption)
                    }
                ));
            }
        }
        text.push('\n');
        for c in &readable {
            let ref_id = make_evidence_ref(&doc.id, c.chunk_index);
            text.push_str(&format!(
                "--- 分块 #{} | 引用 `[{}](#evidence:{})` {}---\n{}\n\n",
                c.chunk_index,
                doc.file_name,
                ref_id,
                if c.heading_path.is_empty() {
                    String::new()
                } else {
                    format!("| {} ", c.heading_path)
                },
                c.content
            ));
            evidences.push(json!({
                "ref": ref_id,
                "doc_id": doc.id,
                "kb_id": doc.kb_id,
                "space_id": base.space_id,
                "space_name": "",
                "kb_name": base.name,
                "file_name": doc.file_name,
                "relative_path": doc.relative_path,
                "chunk_id": c.id,
                "chunk_index": c.chunk_index,
                "heading_path": c.heading_path,
                "page_no": c.page_no,
                "score": 1.0,
                "snippet": c.content,
                "asset_ids": c.asset_ids,
            }));
        }

        if !evidences.is_empty() {
            (self.ctx.emit_event)(
                "knowledge_evidences",
                json!({
                    "tool_call_id": tool_call_id,
                    "evidences": evidences,
                }),
            );
        }

        let (final_text, _, _) = clip_text_for_llm(&text, 24_000);
        let details = json!({
            "doc_id": doc.id,
            "file_name": doc.file_name,
            "total_chunks": all_chunks.len(),
            "returned": readable.len(),
            "evidences": evidences,
        });
        Ok(text_result(final_text, details))
    }
}

// 12. knowledge_read_image
pub struct KnowledgeReadImageTool {
    ctx: ToolRuntimeContext,
    schema: Tool,
}

impl KnowledgeReadImageTool {
    pub fn new(ctx: ToolRuntimeContext) -> Self {
        Self {
            ctx,
            schema: Tool {
                name: "knowledge_read_image".into(),
                description: "读取知识库文档中提取的内嵌插图或独立图片原图（经安全压缩后直接作为多模态视觉图像返回给主模型观察分析）。".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "doc_id": { "type": "string", "description": "文档 ID" },
                        "asset_index": { "type": "integer", "description": "图片资产序号（从 1 开始，见 knowledge_search 或 knowledge_read_document 返回的 asset_ids）" }
                    },
                    "required": ["doc_id", "asset_index"]
                })
                .into(),
                constrained_sampling: None,
            },
        }
    }
}

#[async_trait]
impl AgentTool for KnowledgeReadImageTool {
    fn schema(&self) -> &Tool {
        &self.schema
    }
    fn label(&self) -> &str {
        "查看文档插图"
    }
    async fn execute(
        &self,
        _tool_call_id: &str,
        params: Value,
        _signal: CancellationToken,
        _on_update: Arc<dyn Fn(ToolResultPartial) + Send + Sync>,
    ) -> Result<AgentToolResult, AgentError> {
        let doc_id = params["doc_id"].as_str().unwrap_or("").trim();
        let asset_index = params["asset_index"].as_i64().unwrap_or(1) as i32;
        if doc_id.is_empty() {
            return Err(AgentError::Tool("缺少 doc_id".into()));
        }
        let (asset, raw_bytes) = self
            .ctx
            .knowledge
            .read_document_asset(&self.ctx.identity, doc_id, asset_index)
            .await
            .map_err(|e| AgentError::Tool(e.to_string()))?;
        let comp = compress_image_bytes(&raw_bytes, &asset.mime_type)
            .map_err(|e| AgentError::Tool(format!("压缩文档图片失败: {e}")))?;

        let caption_note = if asset.vlm_caption.is_empty() {
            String::new()
        } else {
            format!("\n已有 VLM 预解析描述：{}", asset.vlm_caption)
        };
        let meta_text = format!(
            "已加载文档图片资产 #{}（origin: `{}`, 尺寸: {}x{}, 压缩后 {}B）{}",
            asset.asset_index, asset.origin_part, asset.width, asset.height, comp.byte_len, caption_note
        );

        Ok(AgentToolResult {
            content: vec![
                TextContentOrImage::Text(TextContent {
                    kind: TextContentType,
                    text: meta_text,
                    text_signature: None,
                }),
                TextContentOrImage::Image(ImageContent {
                    kind: ImageContentType,
                    data: comp.data_b64.into(),
                    mime_type: comp.mime_type,
                }),
            ],
            details: json!({
                "doc_id": doc_id,
                "asset_index": asset.asset_index,
                "origin_part": asset.origin_part,
                "width": asset.width,
                "height": asset.height,
                "vlm_caption": asset.vlm_caption,
            }),
            usage: None,
            added_tool_names: vec![],
            terminate: false,
        })
    }
}

/// 在文档全部分块中选出适合精读的连续内容块：
/// - 若存在 parent 分块，优先以 parent 序列阅读避免父子重复；
/// - 当 `around_chunk` 或 `start_chunk` 指向某个 child 分块时，自动解析回所属 parent 位置，避免跳过包含该命中片段的父块。
fn select_readable_chunks<'a>(
    all_chunks: &'a [KbChunkRecord],
    around_chunk: Option<i32>,
    context: usize,
    start_chunk: i32,
    limit: usize,
) -> Vec<&'a KbChunkRecord> {
    let has_parents = all_chunks
        .iter()
        .any(|c| c.is_enabled && c.chunk_kind == "parent");
    let pool: Vec<&KbChunkRecord> = all_chunks
        .iter()
        .filter(|c| c.is_enabled && (!has_parents || c.chunk_kind == "parent"))
        .collect();
    if pool.is_empty() {
        return Vec::new();
    }

    let resolve_index = |target: i32| -> i32 {
        if has_parents {
            if let Some(hit) = all_chunks.iter().find(|c| c.chunk_index == target) {
                if let Some(pid) = hit.parent_id.as_deref() {
                    if let Some(parent) = pool.iter().find(|p| p.id == pid) {
                        return parent.chunk_index;
                    }
                }
            }
        }
        target
    };

    if let Some(target) = around_chunk {
        let resolved = resolve_index(target);
        let pos = pool
            .iter()
            .position(|c| c.chunk_index >= resolved)
            .unwrap_or(pool.len() - 1);
        let lo = pos.saturating_sub(context);
        let hi = (pos + context + 1).min(pool.len());
        return pool[lo..hi].to_vec();
    }

    let resolved_start = resolve_index(start_chunk);
    pool.into_iter()
        .filter(|c| c.chunk_index >= resolved_start)
        .take(limit)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_chunk(id: &str, kind: &str, idx: i32, parent_id: Option<&str>) -> KbChunkRecord {
        let now = chrono::Utc::now();
        KbChunkRecord {
            id: id.to_string(),
            doc_id: "doc-1".to_string(),
            kb_id: "kb-1".to_string(),
            space_id: "sp-1".to_string(),
            parent_id: parent_id.map(str::to_string),
            chunk_kind: kind.to_string(),
            chunk_index: idx,
            heading_path: String::new(),
            page_no: None,
            char_start: 0,
            char_end: 10,
            content: format!("content-{idx}"),
            search_text: String::new(),
            asset_ids: vec![],
            token_count: 10,
            is_enabled: true,
            embedding: None,
            embedding_dim: 0,
            version: 1,
            updated_by: String::new(),
            created_at: now,
            updated_at: now,
        }
    }

    #[test]
    fn select_readable_chunks_resolves_child_to_parent_and_expands_context() {
        let chunks = vec![
            mk_chunk("p1", "parent", 1, None),
            mk_chunk("c1", "child", 2, Some("p1")),
            mk_chunk("p2", "parent", 3, None),
            mk_chunk("c2", "child", 4, Some("p2")),
            mk_chunk("c3", "child", 5, Some("p2")),
            mk_chunk("p3", "parent", 6, None),
            mk_chunk("p4", "parent", 7, None),
        ];

        // around_chunk=5 (child of p2) with context=1 => p1, p2, p3
        let around = select_readable_chunks(&chunks, Some(5), 1, 1, 10);
        let around_ids: Vec<&str> = around.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(around_ids, vec!["p1", "p2", "p3"]);

        // start_chunk=4 (child of p2) => starts from p2 rather than skipping to p3
        let paged = select_readable_chunks(&chunks, None, 2, 4, 2);
        let paged_ids: Vec<&str> = paged.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(paged_ids, vec!["p2", "p3"]);
    }

    #[test]
    fn bypass_confirm_body_builds_structured_batch_and_plan_payloads() {
        let batch_view = json!({
            "spec": {
                "mode": "batch",
                "batch": {
                    "batch_mode": "uniform",
                    "common_values": { "automation_coverage": 80 },
                    "active_patch_keys": ["automation_coverage"],
                    "editable_keys": ["automation_coverage"],
                    "items": [
                        { "item_id": "item-1", "selected": true, "precheck_error": null, "overrides": {} },
                        { "item_id": "item-2", "selected": false, "precheck_error": "不存在", "overrides": {} }
                    ]
                }
            }
        });
        let body = build_bypass_composite_confirm_body(&batch_view);
        assert_eq!(body["values"]["kind"], "batch");
        assert_eq!(body["values"]["common_values"]["automation_coverage"], 80);
        assert_eq!(body["values"]["items"][0]["selected"], true);
        assert_eq!(body["values"]["items"][1]["selected"], false);

        let plan_view = json!({
            "spec": {
                "mode": "plan",
                "plan": {
                    "steps": [
                        {
                            "step_id": "step-1",
                            "selected": true,
                            "precheck_error": null,
                            "touched_keys": ["name"],
                            "values": { "name": "Alpha", "description": "unchanged" }
                        }
                    ]
                }
            }
        });
        let pbody = build_bypass_composite_confirm_body(&plan_view);
        assert_eq!(pbody["values"]["kind"], "plan");
        assert_eq!(pbody["values"]["steps"][0]["step_id"], "step-1");
        assert_eq!(pbody["values"]["steps"][0]["values"]["name"], "Alpha");
        assert!(pbody["values"]["steps"][0]["values"].get("description").is_none());
    }
}
