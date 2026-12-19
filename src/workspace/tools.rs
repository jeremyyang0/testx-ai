//! 内置智测工作台工具集（直接挂载到 `rpi-harness`）：
//! - `capability_search` / `capability_describe` / `capability_invoke`
//!   - 只读命令（含 `machine.file_list` / `machine.file_read` / `machine.screenshot`）直接免审批执行；
//!   - `machine.screenshot` 自动经 `gateway::vision::compress_image_bytes` 压缩，存为会话附件并向模型返回原生多模态 `ImageContent`；
//!   - 写命令（含 `machine.exec` / `machine.file_write` / `machine.file_edit` 及批量/组合计划）调用 `testx-ng` 审批草稿接口并向 SSE 推送 `action_card` 事件；
//! - `analytics_meta` / `analytics_query`（支持自动推送交互式 `data_view` 图表卡片）；
//! - `ask_user`（异步 HITL 挂起，等待前端提交 `ui_response` 或 `CancellationToken` 中止）；
//! - `load_skill`（纯 Markdown 渐进式披露）；
//! - `read_attachment`（分页读取用户上传的文本/日志/解析后文档）。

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

use crate::attachments::AttachmentService;
use crate::domain::SkillRecord;
use crate::gateway::vision::compress_image_bytes;
use crate::store::AiStore;
use crate::testx_client::TestXCoreClient;

pub type EventCallback = Arc<dyn Fn(&str, Value) + Send + Sync>;

#[derive(Clone)]
pub struct ToolRuntimeContext {
    pub session_id: String,
    pub user_id: String,
    pub permission_mode: String,
    pub delegated_auth: Option<String>,
    pub core_client: TestXCoreClient,
    pub store: Arc<dyn AiStore>,
    pub attachments: Arc<AttachmentService>,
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
        let val = self
            .ctx
            .core_client
            .search_commands(self.ctx.delegated_auth.as_deref(), keyword, domain, mode)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;
        let text = serde_json::to_string_pretty(&val).unwrap_or_default();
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

        let text = serde_json::to_string_pretty(&val).unwrap_or_default();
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
                let summary = json!({
                    "mode": "batch_read",
                    "command_id": cmd_id,
                    "total": items.len(),
                    "succeeded_count": succeeded,
                    "failed_count": failed,
                    "items": results,
                });
                let text = serde_json::to_string_pretty(&summary).unwrap_or_default();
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
                let summary = json!({
                    "mode": "plan_read",
                    "total": steps.len(),
                    "succeeded_count": succeeded,
                    "failed_count": failed,
                    "steps": results,
                });
                let text = serde_json::to_string_pretty(&summary).unwrap_or_default();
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
                let out_text = serde_json::to_string_pretty(&confirmed).unwrap_or_default();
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

            let text = serde_json::to_string_pretty(&res).unwrap_or_default();
            return Ok(text_result(text, res));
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
            let out_text = serde_json::to_string_pretty(&confirmed).unwrap_or_default();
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
        let val = self
            .ctx
            .core_client
            .analytics_meta(self.ctx.delegated_auth.as_deref(), ds)
            .await
            .map_err(|(_, m)| AgentError::Tool(m))?;
        let text = serde_json::to_string_pretty(&val).unwrap_or_default();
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
        let text = serde_json::to_string_pretty(&val).unwrap_or_default();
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
                description: "分页读取当前会话用户上传的日志、脚本、JSON/CSV 或已解析文档附件。".into(),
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
        let slice = self
            .ctx
            .attachments
            .read_text_slice(&rec, offset, limit)
            .await
            .map_err(AgentError::Tool)?;
        let text = serde_json::to_string_pretty(&slice).unwrap_or_default();
        Ok(text_result(text, slice))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
