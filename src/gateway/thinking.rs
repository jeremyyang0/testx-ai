//! 模型正文 `<think>...</think>`、`thinking_prefill` 与 `delta.thinking` 流式归一化状态机。
//!
//! 将各类私有化推理模型（DeepSeek/Qwen/vLLM/SGLang/Ollama 等）的思考标签增量拆分为标准
//! OpenAI SSE `delta.reasoning_content`，使上游 `rpi-ai` 无需任何私有协议分叉即可原生渲染思考链。

use serde_json::{json, Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentKind {
    Thinking,
    Text,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Prefix,
    Thinking,
    Text,
}

pub struct ThinkingContentParser {
    prefilled: bool,
    state: ParserState,
    pending: String,
    has_thinking: bool,
    has_emitted_text: bool,
}

const OPEN_TAG: &str = "<think>";
const CLOSE_TAG: &str = "</think>";

impl ThinkingContentParser {
    pub fn new(prefilled: bool) -> Self {
        Self {
            prefilled,
            state: ParserState::Prefix,
            pending: String::new(),
            has_thinking: false,
            has_emitted_text: false,
        }
    }

    pub fn use_structured_reasoning(&mut self) {
        self.prefilled = false;
        if self.state == ParserState::Prefix {
            self.state = ParserState::Text;
        }
    }

    pub fn mark_text_emitted(&mut self, text: &str) {
        if !text.trim().is_empty() {
            self.has_emitted_text = true;
        }
    }

    pub fn has_emitted_text(&self) -> bool {
        self.has_emitted_text
    }

    pub fn has_thinking(&self) -> bool {
        self.has_thinking
    }

    fn emit_thinking(&mut self, mut content: String) -> Vec<(ContentKind, String)> {
        if !self.has_thinking {
            content = content.trim_start().to_string();
        }
        if content.is_empty() {
            return Vec::new();
        }
        self.has_thinking = true;
        vec![(ContentKind::Thinking, content)]
    }

    pub fn feed(&mut self, chunk: &str) -> Vec<(ContentKind, String)> {
        self.pending.push_str(chunk);

        if self.state == ParserState::Prefix {
            let trimmed = self.pending.trim_start();
            if OPEN_TAG.starts_with(trimmed) && trimmed.len() < OPEN_TAG.len() {
                if self.pending.len() <= 1024 {
                    return Vec::new();
                }
            }
            if let Some(rest) = trimmed.strip_prefix(OPEN_TAG) {
                self.pending = rest.to_string();
                self.state = ParserState::Thinking;
            } else {
                self.state = if self.prefilled {
                    ParserState::Thinking
                } else {
                    ParserState::Text
                };
            }
        }

        if self.state == ParserState::Text {
            let text = std::mem::take(&mut self.pending);
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![(ContentKind::Text, text)]
            };
        }

        if let Some(end_idx) = self.pending.find(CLOSE_TAG) {
            let think_part = self.pending[..end_idx].to_string();
            let text_part = self.pending[end_idx + CLOSE_TAG.len()..].to_string();
            self.pending.clear();
            self.state = ParserState::Text;
            let mut out = self.emit_thinking(think_part);
            if !text_part.is_empty() {
                out.push((ContentKind::Text, text_part));
            }
            return out;
        }

        let mut keep = 0usize;
        let max_keep = self.pending.len().min(CLOSE_TAG.len() - 1);
        for size in 1..=max_keep {
            if self.pending.ends_with(&CLOSE_TAG[..size]) {
                keep = size;
            }
        }
        let split_at = self.pending.len() - keep;
        let think_part = self.pending[..split_at].to_string();
        self.pending = self.pending[split_at..].to_string();
        self.emit_thinking(think_part)
    }

    pub fn finish(&mut self) -> Vec<(ContentKind, String)> {
        let rest = std::mem::take(&mut self.pending);
        let is_thinking =
            self.state == ParserState::Thinking || (self.state == ParserState::Prefix && self.prefilled);
        self.state = ParserState::Text;
        if is_thinking {
            self.emit_thinking(rest)
        } else if rest.is_empty() {
            Vec::new()
        } else {
            vec![(ContentKind::Text, rest)]
        }
    }
}

/// 对单条 OpenAI ChatCompletions SSE `data:` JSON 帧执行思考字段归一化：
/// 1. 将 `delta.thinking` 映射为 `delta.reasoning_content`；
/// 2. 通过 `ThinkingContentParser` 剥离正文 `<think>...</think>` 与 `thinking_prefill`；
/// 3. 在 `finish_reason` 出现或工具调用开始时刷新残片。
pub fn normalize_sse_chat_chunk(chunk_json: &mut Value, parser: &mut ThinkingContentParser) {
    let Some(choices) = chunk_json.get_mut("choices").and_then(Value::as_array_mut) else {
        return;
    };
    let Some(first) = choices.first_mut().and_then(Value::as_object_mut) else {
        return;
    };
    let has_finish = first
        .get("finish_reason")
        .map(|v| !v.is_null())
        .unwrap_or(false);

    let Some(delta) = first.get_mut("delta").and_then(Value::as_object_mut) else {
        return;
    };

    // 统一 delta.thinking -> delta.reasoning_content
    if let Some(thinking_val) = delta.remove("thinking") {
        if let Some(s) = thinking_val.as_str() {
            if !s.is_empty() && (!s.trim().is_empty() || (parser.has_thinking() && !parser.has_emitted_text())) {
                parser.use_structured_reasoning();
                append_delta_field(delta, "reasoning_content", s);
            }
        }
    }

    // 检测到已有结构化 reasoning_content / reasoning / reasoning_text 时关闭 prefill 猜测，
    // 若正文已开始输出且当前帧仅携带纯空白思考增量（如尾随 "\n"），直接丢弃避免割裂前端正文块。
    let mut has_structured = false;
    for key in ["reasoning_content", "reasoning", "reasoning_text"] {
        let Some(val_str) = delta.get(key).and_then(Value::as_str).map(str::to_string) else {
            continue;
        };
        if val_str.is_empty() {
            continue;
        }
        if val_str.trim().is_empty() && (parser.has_emitted_text() || !parser.has_thinking()) {
            delta.remove(key);
            continue;
        }
        has_structured = true;
        parser.has_thinking = true;
    }
    if has_structured {
        parser.use_structured_reasoning();
    }

    let has_tool_calls = delta
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let mut extracted_thinking = String::new();
    let mut extracted_text = String::new();
    let mut had_content = false;

    if let Some(content_str) = delta.get("content").and_then(Value::as_str).map(str::to_string) {
        had_content = true;
        for (kind, seg) in parser.feed(&content_str) {
            match kind {
                ContentKind::Thinking => extracted_thinking.push_str(&seg),
                ContentKind::Text => extracted_text.push_str(&seg),
            }
        }
    }

    if has_tool_calls || has_finish {
        for (kind, seg) in parser.finish() {
            match kind {
                ContentKind::Thinking => extracted_thinking.push_str(&seg),
                ContentKind::Text => extracted_text.push_str(&seg),
            }
        }
    }

    if !extracted_thinking.is_empty() {
        append_delta_field(delta, "reasoning_content", &extracted_thinking);
    }
    if had_content || !extracted_text.is_empty() {
        if extracted_text.is_empty() {
            delta.remove("content");
        } else {
            parser.mark_text_emitted(&extracted_text);
            delta.insert("content".to_string(), json!(extracted_text));
        }
    }
}

/// 在 `normalize_sse_chat_chunk` 基础上，若归一化后的同一帧同时携带思考字段与正文/工具调用，
/// 显式拆分为「先思考帧、后正文帧」两条有序 SSE 帧，确保任意下游 OpenAI 客户端均按先思考后正文消费。
pub fn normalize_sse_chat_chunk_frames(
    mut chunk_json: Value,
    parser: &mut ThinkingContentParser,
) -> Vec<Value> {
    normalize_sse_chat_chunk(&mut chunk_json, parser);

    let (has_reasoning, has_content_or_tools) = chunk_json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|first| first.get("delta"))
        .and_then(Value::as_object)
        .map(|delta| {
            let r = ["reasoning_content", "reasoning", "reasoning_text"]
                .iter()
                .any(|k| {
                    delta
                        .get(*k)
                        .and_then(Value::as_str)
                        .map(|s| !s.is_empty())
                        .unwrap_or(false)
                });
            let c = delta
                .get("content")
                .and_then(Value::as_str)
                .map(|s| !s.is_empty())
                .unwrap_or(false)
                || delta
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
            (r, c)
        })
        .unwrap_or((false, false));

    if !(has_reasoning && has_content_or_tools) {
        return vec![chunk_json];
    }

    let mut thinking_frame = chunk_json.clone();
    if let Some(obj) = thinking_frame.as_object_mut() {
        obj.remove("usage");
    }
    if let Some(first) = thinking_frame
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .and_then(|c| c.first_mut())
        .and_then(Value::as_object_mut)
    {
        first.insert("finish_reason".to_string(), Value::Null);
        first.remove("usage");
        if let Some(delta) = first.get_mut("delta").and_then(Value::as_object_mut) {
            delta.remove("content");
            delta.remove("tool_calls");
        }
    }

    if let Some(delta) = chunk_json
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .and_then(|c| c.first_mut())
        .and_then(|first| first.get_mut("delta"))
        .and_then(Value::as_object_mut)
    {
        delta.remove("reasoning_content");
        delta.remove("reasoning");
        delta.remove("reasoning_text");
    }

    vec![thinking_frame, chunk_json]
}

fn append_delta_field(delta: &mut Map<String, Value>, key: &str, extra: &str) {
    if let Some(existing) = delta.get(key).and_then(Value::as_str) {
        let mut combined = String::with_capacity(existing.len() + extra.len());
        combined.push_str(existing);
        combined.push_str(extra);
        delta.insert(key.to_string(), json!(combined));
    } else {
        delta.insert(key.to_string(), json!(extra));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_split_think_tags_across_sse_chunks() {
        let mut p = ThinkingContentParser::new(false);
        assert!(p.feed("  <thi").is_empty());
        assert_eq!(
            p.feed("nk>推理中"),
            vec![(ContentKind::Thinking, "推理中".to_string())]
        );
        assert_eq!(
            p.feed("步骤2</thi"),
            vec![(ContentKind::Thinking, "步骤2".to_string())]
        );
        assert_eq!(
            p.feed("nk>最终回答"),
            vec![(ContentKind::Text, "最终回答".to_string())]
        );
        assert!(p.finish().is_empty());
    }

    #[test]
    fn parses_prefilled_thinking_without_opening_tag() {
        let mut p = ThinkingContentParser::new(true);
        assert_eq!(
            p.feed("分析日志</think>结论如下"),
            vec![
                (ContentKind::Thinking, "分析日志".to_string()),
                (ContentKind::Text, "结论如下".to_string())
            ]
        );
    }

    #[test]
    fn normalizes_delta_thinking_to_reasoning_content() {
        let mut p = ThinkingContentParser::new(false);
        let mut chunk = json!({
            "choices": [{
                "index": 0,
                "delta": { "thinking": "先看报错" },
                "finish_reason": null
            }]
        });
        normalize_sse_chat_chunk(&mut chunk, &mut p);
        assert_eq!(chunk["choices"][0]["delta"]["reasoning_content"], json!("先看报错"));
        assert!(chunk["choices"][0]["delta"].get("thinking").is_none());
    }

    #[test]
    fn splits_combined_reasoning_and_content_into_ordered_frames() {
        let mut p = ThinkingContentParser::new(false);
        let frames = normalize_sse_chat_chunk_frames(
            json!({
                "id": "chatcmpl-1",
                "choices": [{
                    "index": 0,
                    "delta": { "content": "<think>最后一步</think>复" },
                    "finish_reason": null
                }]
            }),
            &mut p,
        );
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0]["choices"][0]["delta"]["reasoning_content"], json!("最后一步"));
        assert!(frames[0]["choices"][0]["delta"].get("content").is_none());
        assert_eq!(frames[1]["choices"][0]["delta"]["content"], json!("复"));
        assert!(frames[1]["choices"][0]["delta"].get("reasoning_content").is_none());

        // Upstream structured chunk containing both fields is also split cleanly
        let mut p2 = ThinkingContentParser::new(false);
        let frames2 = normalize_sse_chat_chunk_frames(
            json!({
                "id": "chatcmpl-2",
                "choices": [{
                    "index": 0,
                    "delta": { "reasoning_content": "尾段", "content": "根" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            }),
            &mut p2,
        );
        assert_eq!(frames2.len(), 2);
        assert_eq!(frames2[0]["choices"][0]["delta"]["reasoning_content"], json!("尾段"));
        assert!(frames2[0]["choices"][0]["finish_reason"].is_null());
        assert!(frames2[0].get("usage").is_none());
        assert_eq!(frames2[1]["choices"][0]["delta"]["content"], json!("根"));
        assert_eq!(frames2[1]["choices"][0]["finish_reason"], json!("stop"));
        assert!(frames2[1].get("usage").is_some());
    }

    #[test]
    fn drops_whitespace_only_reasoning_after_text_started() {
        let mut p = ThinkingContentParser::new(false);
        let f1 = normalize_sse_chat_chunk_frames(
            json!({ "choices": [{ "index": 0, "delta": { "content": "复" }, "finish_reason": null }] }),
            &mut p,
        );
        assert_eq!(f1[0]["choices"][0]["delta"]["content"], json!("复"));

        let f2 = normalize_sse_chat_chunk_frames(
            json!({ "choices": [{ "index": 0, "delta": { "reasoning_content": "\n" }, "finish_reason": null }] }),
            &mut p,
        );
        assert!(f2[0]["choices"][0]["delta"].get("reasoning_content").is_none());
    }
}
