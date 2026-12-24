//! 工具输出上下文预算护栏、载荷精简与 `rpi.providerContext` 过期策略。
//!
//! 职责：
//! - 统一以紧凑 JSON（去掉 pretty 缩进）输出给模型，直接节省 30%~50% token；
//! - 对 `capability_search` / `capability_describe` / `analytics_query` / Bypass 审批结果做针对性去重与瘦身；
//! - 对所有工具结果强制执行字符预算上限：超限时先按数组/长字符串结构化裁剪，并将完整内容落盘为临时文本附件
//!   （多行 JSON 方便 `read_attachment` 分页阅读）；
//! - 挂载 `rpi-agent` 原生的 `rpi.providerContext` 保留轮次指令，让低持久价值或大体积查询结果在 N 轮后自动在发往
//!   LLM 的投影中折叠，而数据库会话记录与前端展示不受影响。

use serde_json::{json, Map, Value};

use crate::attachments::AttachmentService;

pub const DISCOVERY_TOOL_MAX_CHARS: usize = 10_000;
pub const DEFAULT_TOOL_OUTPUT_MAX_CHARS: usize = 16_000;
pub const AUTO_EXPIRE_RESULT_THRESHOLD_CHARS: usize = 2_500;
pub const PERSISTENT_CONTEXT_RETENTION_TURNS: u8 = 24;
pub const DESCRIBE_MAX_OPTIONS_INLINE: usize = 20;
pub const DESCRIBE_OPTIONS_SAMPLE: usize = 15;
const MAX_OVERFLOW_ATTACHMENT_BYTES: usize = 2 * 1024 * 1024;
pub const PROVIDER_CONTEXT_DIRECTIVE_KEY: &str = "rpi.providerContext";

/// 判断是否为任务排查/执行阶段的高持久价值命令（含执行流水线、框架配方、前置脚本、排障机与终端会话信息）。
/// 此类命令结果未溢出时不挂载 4 轮短期过期指令，防止 AI 在排查中途丢失驱动框架、项目工作目录与虚拟环境脚本。
pub fn is_persistent_context_command(cmd_id: &str) -> bool {
    matches!(
        cmd_id.trim(),
        "execution.get"
            | "framework.get"
            | "template.get"
            | "project.get"
            | "machine.diagnostic_acquire"
            | "machine.terminal_open"
    )
}

/// 为工具结果 `details` 注入 `rpi-agent` 原生的 `rpi.providerContext` 保留轮次指令。
/// 超过 `additional_turns` 个助手回合后，发往模型时会替换为 `[Tool result content expired.]`，
/// 历史落库与前端 UI 保持完整不变。
pub fn attach_provider_retention(
    details: &mut Value,
    group: &str,
    target: &str,
    item: &str,
    additional_turns: u8,
) {
    let directive = json!({
        "action": "retain",
        "group": group,
        "target": target,
        "items": [item],
        "additionalTurns": additional_turns,
    });
    if let Some(obj) = details.as_object_mut() {
        obj.insert(PROVIDER_CONTEXT_DIRECTIVE_KEY.to_string(), directive);
    } else {
        let prev = std::mem::take(details);
        let mut obj = Map::new();
        obj.insert("value".to_string(), prev);
        obj.insert(PROVIDER_CONTEXT_DIRECTIVE_KEY.to_string(), directive);
        *details = Value::Object(obj);
    }
}

/// 生成供前端展示的 `details` 副本（剔除内部 `rpi.providerContext` 指令字段）。
pub fn strip_internal_details(details: &Value) -> Value {
    match details {
        Value::Object(map) if map.contains_key(PROVIDER_CONTEXT_DIRECTIVE_KEY) => {
            let mut copy = map.clone();
            copy.remove(PROVIDER_CONTEXT_DIRECTIVE_KEY);
            Value::Object(copy)
        }
        other => other.clone(),
    }
}

/// 精简 `capability_search` 返回载荷（去除关键词/权限/表单标题等冗余元数据）。
pub fn slim_command_search_payload(val: &Value) -> Value {
    let items: Vec<Value> = val
        .get("items")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|it| {
                    let mut obj = Map::new();
                    if let Some(v) = it.get("id") {
                        obj.insert("id".into(), v.clone());
                    }
                    if let Some(v) = it.get("domain") {
                        obj.insert("domain".into(), v.clone());
                    }
                    if let Some(v) = it.get("label") {
                        obj.insert("label".into(), v.clone());
                    }
                    if let Some(v) = it.get("mode") {
                        obj.insert("mode".into(), v.clone());
                    }
                    if it.get("danger").and_then(Value::as_bool) == Some(true) {
                        obj.insert("danger".into(), json!(true));
                    }
                    if it.get("batchable").and_then(Value::as_bool) == Some(false) {
                        obj.insert("batchable".into(), json!(false));
                    }
                    if let Some(s) = it.get("summary").and_then(Value::as_str) {
                        if !s.trim().is_empty() {
                            obj.insert("summary".into(), json!(clip_chars(s.trim(), 160)));
                        }
                    }
                    Value::Object(obj)
                })
                .collect()
        })
        .unwrap_or_default();

    json!({
        "total": items.len(),
        "items": items,
    })
}

/// 精简 `capability_describe` 返回载荷：
/// - 写命令去掉 `command.input_schema` 与 `spec.fields` 的双份重复；
/// - 字段选项超过 20 项时仅返回前 15 项示例 + `options_total`，避免几百台机器/用例撑爆上下文。
pub fn slim_command_describe_payload(val: &Value, batchable: bool, note: &str) -> Value {
    let cmd = &val["command"];
    let mode = cmd["mode"].as_str().unwrap_or("write");
    let mut cmd_summary = Map::new();
    for key in ["id", "domain", "label", "summary", "mode"] {
        if let Some(v) = cmd.get(key) {
            if !v.is_null() && v.as_str() != Some("") {
                cmd_summary.insert(key.into(), v.clone());
            }
        }
    }
    if cmd.get("danger").and_then(Value::as_bool) == Some(true) {
        cmd_summary.insert("danger".into(), json!(true));
    }
    cmd_summary.insert("batchable".into(), json!(batchable));

    let mut out = Map::new();
    out.insert("command".into(), Value::Object(cmd_summary));
    out.insert("batchable".into(), json!(batchable));

    if mode == "read" {
        if let Some(schema) = cmd.get("input_schema").filter(|v| !v.is_null()) {
            out.insert("parameters".into(), schema.clone());
        }
        out.insert("note".into(), json!(note));
        return Value::Object(out);
    }

    if let Some(spec) = val.get("spec").and_then(Value::as_object) {
        if let Some(fields) = spec.get("fields").and_then(Value::as_array) {
            let slim_fields: Vec<Value> = fields.iter().map(slim_form_field).collect();
            out.insert("fields".into(), Value::Array(slim_fields));
        }
        if let Some(vals) = spec.get("values").and_then(Value::as_object) {
            if !vals.is_empty() {
                out.insert("defaults".into(), Value::Object(vals.clone()));
            }
        }
        if let Some(notices) = spec.get("notices").and_then(Value::as_array) {
            if !notices.is_empty() {
                out.insert("notices".into(), Value::Array(notices.clone()));
            }
        }
    } else if let Some(schema) = cmd.get("input_schema").filter(|v| !v.is_null()) {
        out.insert("parameters".into(), schema.clone());
    }

    out.insert("note".into(), json!(note));
    Value::Object(out)
}

fn slim_form_field(f: &Value) -> Value {
    let mut obj = Map::new();
    for key in ["key", "label", "widget"] {
        if let Some(v) = f.get(key) {
            obj.insert(key.into(), v.clone());
        }
    }
    if f.get("required").and_then(Value::as_bool) == Some(true) {
        obj.insert("required".into(), json!(true));
    }
    if f.get("readonly").and_then(Value::as_bool) == Some(true) {
        obj.insert("readonly".into(), json!(true));
    }
    if let Some(def) = f.get("default").filter(|v| !v.is_null()) {
        obj.insert("default".into(), def.clone());
    }
    if let Some(desc) = f.get("description").and_then(Value::as_str) {
        if !desc.trim().is_empty() {
            obj.insert("description".into(), json!(clip_chars(desc.trim(), 160)));
        }
    }
    for map_key in ["required_when", "visible_when", "rules"] {
        if let Some(m) = f.get(map_key).and_then(Value::as_object) {
            if !m.is_empty() {
                obj.insert(map_key.into(), Value::Object(m.clone()));
            }
        }
    }
    if let Some(deps) = f.get("depends_on").and_then(Value::as_array) {
        if !deps.is_empty() {
            obj.insert("depends_on".into(), Value::Array(deps.clone()));
        }
    }
    if let Some(opts) = f.get("options").and_then(Value::as_array) {
        if !opts.is_empty() {
            let compact_opt = |o: &Value| -> Value {
                let val = o.get("value").cloned().unwrap_or(Value::Null);
                let lbl = o.get("label").and_then(Value::as_str).unwrap_or("");
                if val.as_str().is_some_and(|s| s == lbl) || lbl.is_empty() {
                    val
                } else {
                    json!({ "value": val, "label": clip_chars(lbl, 80) })
                }
            };
            if opts.len() <= DESCRIBE_MAX_OPTIONS_INLINE {
                let list: Vec<Value> = opts.iter().map(compact_opt).collect();
                obj.insert("options".into(), Value::Array(list));
            } else {
                let sample: Vec<Value> = opts
                    .iter()
                    .take(DESCRIBE_OPTIONS_SAMPLE)
                    .map(compact_opt)
                    .collect();
                obj.insert("options_total".into(), json!(opts.len()));
                obj.insert("options_sample".into(), Value::Array(sample));
                obj.insert("options_truncated".into(), json!(true));
                obj.insert(
                    "options_hint".into(),
                    json!("候选项较多已截断，请通过列表过滤查询或用户 @ 提及获取精确 ID"),
                );
            }
        }
    }
    Value::Object(obj)
}

/// 精简 `analytics_query` 发给模型的载荷（彻底去除重复的 `data_view` 与回显 `query`）。
pub fn slim_analytics_query_payload(val: &Value, title: &str) -> Value {
    let cols: Vec<Value> = val
        .get("columns")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|c| {
                    let mut m = Map::new();
                    if let Some(k) = c.get("key") {
                        m.insert("key".into(), k.clone());
                    }
                    if let Some(l) = c.get("label") {
                        m.insert("label".into(), l.clone());
                    }
                    Value::Object(m)
                })
                .collect()
        })
        .unwrap_or_default();

    let rows = val.get("rows").cloned().unwrap_or_else(|| json!([]));
    let row_count = rows.as_array().map(|a| a.len()).unwrap_or(0);
    json!({
        "title": title,
        "dataset": val["dataset"],
        "columns": cols,
        "row_count": row_count,
        "rows": rows,
        "truncated": val["truncated"],
        "chart_hint": val["chart_hint"],
    })
}

/// 精简 Bypass 模式自动确认写操作的返回给模型的载荷（去除 `audit.request_data` / `submitted_data` / `result_data` 重复）。
pub fn slim_bypass_confirm_payload(confirmed: &Value) -> Value {
    let mut out = Map::new();
    if let Some(v) = confirmed.get("ok") {
        out.insert("ok".into(), v.clone());
    }
    if let Some(v) = confirmed.get("message") {
        out.insert("message".into(), v.clone());
    }
    if let Some(audit) = confirmed.get("audit").and_then(Value::as_object) {
        if let Some(id) = audit.get("id") {
            out.insert("audit_id".into(), id.clone());
        }
        if let Some(st) = audit.get("status") {
            out.insert("status".into(), st.clone());
        }
        if let Some(err) = audit.get("error_message").and_then(Value::as_str) {
            if !err.trim().is_empty() {
                out.insert("error_message".into(), json!(clip_chars(err, 400)));
            }
        }
    }
    if let Some(outcomes) = confirmed.get("outcomes") {
        out.insert("outcomes".into(), outcomes.clone());
    }
    Value::Object(out)
}

/// 将任意 JSON 压缩序列化并在超出 `max_chars` 时执行渐进结构化裁剪。
/// 返回 `(compact_text, was_truncated, raw_char_count)`。
pub fn compact_json_for_llm(val: &Value, max_chars: usize) -> (String, bool, usize) {
    let raw = serde_json::to_string(val).unwrap_or_default();
    let raw_chars = raw.chars().count();
    if raw_chars <= max_chars {
        return (raw, false, raw_chars);
    }

    // 预留少量空间给裁剪说明
    let target = max_chars.saturating_sub(220).max(512);
    for &(arr_cap, str_cap) in &[
        (50usize, 2000usize),
        (25, 1000),
        (12, 600),
        (6, 300),
        (3, 180),
    ] {
        let shrunk = shrink_json_value(val, arr_cap, str_cap, 0);
        let text = serde_json::to_string(&shrunk).unwrap_or_default();
        if text.chars().count() <= target {
            return (text, true, raw_chars);
        }
    }

    let clipped = clip_chars(&raw, target);
    (clipped, true, raw_chars)
}

fn shrink_json_value(val: &Value, arr_cap: usize, str_cap: usize, depth: usize) -> Value {
    if depth >= 8 {
        return json!("…");
    }
    match val {
        Value::String(s) => {
            if s.chars().count() > str_cap {
                json!(clip_chars(s, str_cap))
            } else {
                Value::String(s.clone())
            }
        }
        Value::Array(arr) => {
            if arr.len() > arr_cap {
                let mut out: Vec<Value> = arr
                    .iter()
                    .take(arr_cap)
                    .map(|v| shrink_json_value(v, arr_cap, str_cap, depth + 1))
                    .collect();
                out.push(json!({
                    "_truncated": true,
                    "total": arr.len(),
                    "shown": arr_cap,
                    "omitted": arr.len() - arr_cap,
                }));
                Value::Array(out)
            } else {
                Value::Array(
                    arr.iter()
                        .map(|v| shrink_json_value(v, arr_cap, str_cap, depth + 1))
                        .collect(),
                )
            }
        }
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if k == PROVIDER_CONTEXT_DIRECTIVE_KEY {
                    continue;
                }
                out.insert(k.clone(), shrink_json_value(v, arr_cap, str_cap, depth + 1));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// 纯文本工具结果上限裁剪，返回 `(text, was_truncated, raw_char_count)`。
pub fn clip_text_for_llm(text: &str, max_chars: usize) -> (String, bool, usize) {
    let raw_chars = text.chars().count();
    if raw_chars <= max_chars {
        return (text.to_string(), false, raw_chars);
    }
    let keep = max_chars.saturating_sub(180).max(512);
    let head: String = text.chars().take(keep).collect();
    let omitted = raw_chars.saturating_sub(keep);
    (
        format!("{head}\n…[已截断约 {omitted} 字符，原始共 {raw_chars} 字符]"),
        true,
        raw_chars,
    )
}

/// 统一完成 JSON 工具结果序列化、预算裁剪及超限自动落盘为会话文本附件（多行 JSON 便于分页读）。
/// 返回 `(final_text, was_truncated, overflow_attachment_id)`。
pub async fn finalize_json_for_llm(
    attachments: Option<(&AttachmentService, &str, &str)>,
    label: &str,
    val: &Value,
    max_chars: usize,
) -> (String, bool, Option<String>) {
    let (mut text, truncated, raw_chars) = compact_json_for_llm(val, max_chars);
    if !truncated {
        return (text, false, None);
    }

    let mut att_id: Option<String> = None;
    if let Some((svc, user_id, session_id)) = attachments {
        if !user_id.is_empty() && !session_id.is_empty() {
            // 落盘为多行美化 JSON，方便模型通过 `read_attachment(offset_line, limit_lines)` 按行分页精读
            let pretty = serde_json::to_string_pretty(val)
                .unwrap_or_else(|_| serde_json::to_string(val).unwrap_or_default());
            if !pretty.is_empty() && pretty.len() <= MAX_OVERFLOW_ATTACHMENT_BYTES {
                let safe: String = label
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                            c
                        } else {
                            '_'
                        }
                    })
                    .take(48)
                    .collect();
                let filename = format!(
                    "tool_{}.json",
                    if safe.is_empty() { "output" } else { &safe }
                );
                if let Ok(rec) = svc
                    .save_upload(
                        user_id,
                        session_id,
                        &filename,
                        "application/json",
                        pretty.as_bytes(),
                    )
                    .await
                {
                    att_id = Some(rec.id);
                }
            }
        }
    }

    if let Some(ref id) = att_id {
        text.push_str(&format!(
            "\n[输出已按上下文预算裁剪（原始约 {raw_chars} 字符），完整结果已保存为会话附件 attachment_id={id}，可优先调用 query_attachment_json（结构化过滤/分组/抽字段）或 grep_attachment（关键词/正则检索）精准查询，必要时用 read_attachment 分页查看]"
        ));
    } else {
        text.push_str(&format!(
            "\n[输出已按上下文预算裁剪（原始约 {raw_chars} 字符），请增加过滤/分页条件或改用 analytics_query 聚合查询]"
        ));
    }
    (text, true, att_id)
}

/// 统一完成纯文本工具结果的预算裁剪，并在超限时自动落盘为会话文本附件（供 `grep_attachment` / `read_attachment` 检索）。
/// 若文本本身是合法 JSON，自动美化后以 `.json` 落盘，同时支持 `query_attachment_json`。
pub async fn finalize_text_for_llm(
    attachments: Option<(&AttachmentService, &str, &str)>,
    label: &str,
    raw_text: &str,
    max_chars: usize,
) -> (String, bool, Option<String>) {
    let raw_chars = raw_text.chars().count();
    if raw_chars <= max_chars {
        return (raw_text.to_string(), false, None);
    }

    let (mut text, _, _) = clip_text_for_llm(raw_text, max_chars);
    let mut att_id: Option<String> = None;
    let mut saved_as_json = false;

    if let Some((svc, user_id, session_id)) = attachments {
        if !user_id.is_empty() && !session_id.is_empty() {
            let safe: String = label
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                        c
                    } else {
                        '_'
                    }
                })
                .take(48)
                .collect();
            let base = if safe.is_empty() { "output" } else { &safe };

            let (filename, mime, content): (String, &str, String) =
                if let Ok(parsed) = serde_json::from_str::<Value>(raw_text) {
                    saved_as_json = true;
                    let pretty = serde_json::to_string_pretty(&parsed)
                        .unwrap_or_else(|_| raw_text.to_string());
                    (format!("tool_{base}.json"), "application/json", pretty)
                } else {
                    (format!("tool_{base}.txt"), "text/plain", raw_text.to_string())
                };

            if !content.is_empty() && content.len() <= MAX_OVERFLOW_ATTACHMENT_BYTES {
                if let Ok(rec) = svc
                    .save_upload(user_id, session_id, &filename, mime, content.as_bytes())
                    .await
                {
                    att_id = Some(rec.id);
                }
            }
        }
    }

    if let Some(ref id) = att_id {
        if saved_as_json {
            text.push_str(&format!(
                "\n[完整结果已保存为会话附件 attachment_id={id}，可优先调用 query_attachment_json 或 grep_attachment 精准检索，必要时用 read_attachment 分页查看]"
            ));
        } else {
            text.push_str(&format!(
                "\n[完整结果已保存为会话附件 attachment_id={id}，可优先调用 grep_attachment 检索关键词/正则，必要时用 read_attachment 分页查看]"
            ));
        }
    }
    (text, true, att_id)
}

pub fn clip_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let head: String = s.chars().take(max_chars).collect();
    format!("{head}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slim_describe_deduplicates_schema_and_caps_large_option_lists() {
        let opts: Vec<Value> = (0..120)
            .map(|i| json!({ "value": format!("m-{i:03}"), "label": format!("Host-{i:03} (m-{i:03})") }))
            .collect();
        let raw = json!({
            "command": {
                "id": "execution.create",
                "domain": "execution",
                "label": "新建测试任务",
                "summary": "创建任务",
                "mode": "write",
                "batchable": true,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "preferred_machine_code": { "type": "string", "enum": (0..120).map(|i| format!("m-{i:03}")).collect::<Vec<_>>() }
                    }
                }
            },
            "spec": {
                "fields": [
                    {
                        "key": "preferred_machine_code",
                        "label": "指定执行机",
                        "widget": "select",
                        "required": false,
                        "options": opts
                    }
                ],
                "values": { "parallelism": 1 }
            }
        });

        let slim = slim_command_describe_payload(&raw, true, "test note");
        assert!(slim.get("parameters").is_none(), "write describe must not duplicate input_schema");
        let fields = slim["fields"].as_array().unwrap();
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0]["options_total"], json!(120));
        assert_eq!(fields[0]["options_sample"].as_array().unwrap().len(), DESCRIBE_OPTIONS_SAMPLE);
        assert_eq!(fields[0]["options_truncated"], json!(true));
        let raw_len = serde_json::to_string_pretty(&raw).unwrap().len();
        let slim_len = serde_json::to_string(&slim).unwrap().len();
        assert!(slim_len * 5 < raw_len, "expected >5x reduction: raw={raw_len}, slim={slim_len}");
    }

    #[test]
    fn slim_analytics_query_does_not_duplicate_rows() {
        let val = json!({
            "dataset": "machines",
            "columns": [{ "key": "os_type", "label": "系统", "kind": "dimension", "value_type": "string" }],
            "rows": [{ "os_type": "windows", "count": 42 }],
            "truncated": false,
            "chart_hint": "bar",
            "query": { "dataset": "machines" },
            "data_view": {
                "id": "dv-1",
                "rows": [{ "os_type": "windows", "count": 42 }]
            }
        });
        let slim = slim_analytics_query_payload(&val, "机器分布");
        assert!(slim.get("data_view").is_none());
        assert!(slim.get("query").is_none());
        assert_eq!(slim["row_count"], json!(1));
        assert_eq!(slim["rows"][0]["count"], json!(42));
    }

    #[test]
    fn compact_json_for_llm_structurally_shrinks_huge_arrays() {
        let big_items: Vec<Value> = (0..500)
            .map(|i| json!({ "id": i, "payload": "x".repeat(200) }))
            .collect();
        let val = json!({ "total": 500, "items": big_items });
        let (out, truncated, raw_chars) = compact_json_for_llm(&val, 4000);
        assert!(truncated);
        assert!(raw_chars > 100_000);
        assert!(out.chars().count() <= 4000);
        assert!(out.contains("\"_truncated\":true"));
        let parsed: Value = serde_json::from_str(&out).expect("structurally shrunk output stays valid JSON");
        assert_eq!(parsed["total"], json!(500));
    }

    #[test]
    fn provider_retention_directive_attaches_and_strips_cleanly() {
        let mut details = json!({ "total": 10 });
        attach_provider_retention(&mut details, "discovery", "capability_search", "search", 1);
        assert_eq!(details[PROVIDER_CONTEXT_DIRECTIVE_KEY]["action"], json!("retain"));
        assert_eq!(details[PROVIDER_CONTEXT_DIRECTIVE_KEY]["additionalTurns"], json!(1));
        let cleaned = strip_internal_details(&details);
        assert!(cleaned.get(PROVIDER_CONTEXT_DIRECTIVE_KEY).is_none());
        assert_eq!(cleaned["total"], json!(10));
    }

    #[test]
    fn persistent_context_commands_cover_execution_pipeline_and_exclude_bulk_lists() {
        for cmd in [
            "execution.get",
            "framework.get",
            "template.get",
            "project.get",
            "machine.diagnostic_acquire",
            "machine.terminal_open",
        ] {
            assert!(
                is_persistent_context_command(cmd),
                "{cmd} should be exempt from 4-turn expiry"
            );
        }
        for cmd in [
            "execution.cases",
            "execution.logs",
            "machine.list",
            "machine.file_read",
            "machine.terminal_exec",
        ] {
            assert!(
                !is_persistent_context_command(cmd),
                "{cmd} should remain subject to short-term expiry when large"
            );
        }
    }
}
