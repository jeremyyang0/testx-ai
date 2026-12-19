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
        }
    }

    pub fn use_structured_reasoning(&mut self) {
        self.prefilled = false;
        if self.state == ParserState::Prefix {
            self.state = ParserState::Text;
        }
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
            if !s.is_empty() {
                parser.use_structured_reasoning();
                append_delta_field(delta, "reasoning_content", s);
            }
        }
    }

    // 检测到已有结构化 reasoning_content / reasoning / reasoning_text 时关闭 prefill 猜测
    let has_structured = ["reasoning_content", "reasoning", "reasoning_text"]
        .iter()
        .any(|k| {
            delta
                .get(*k)
                .and_then(Value::as_str)
                .map(|s| !s.is_empty())
                .unwrap_or(false)
        });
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
            delta.insert("content".to_string(), json!(extracted_text));
        }
    }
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
}
