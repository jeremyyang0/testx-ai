//! 模型服务商 11 项预设、兼容性规则、请求体锁定字段与生效调用预览。

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

pub const DEFAULT_PROVIDER: &str = "custom";
pub const THINKING_FORMATS: &[&str] = &[
    "openai",
    "deepseek",
    "zai",
    "qwen",
    "qwen-chat-template",
    "openrouter",
];
pub const MAX_TOKENS_FIELDS: &[&str] = &["max_tokens", "max_completion_tokens"];
pub const MODEL_TYPES: &[&str] = &["chat", "embedding", "rerank"];

pub const RESERVED_BODY_KEYS: &[&str] = &[
    "model",
    "messages",
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "stream",
    "stream_options",
    "store",
    "n",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "previous_response_id",
    "background",
    "conversation",
    "prompt",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCompat {
    pub thinking_format: String,
    pub max_tokens_field: String,
    pub supports_developer_role: bool,
    pub supports_reasoning_effort: bool,
    pub supports_usage_in_streaming: bool,
    pub supports_store: bool,
    pub requires_reasoning_content: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderPresetInfo {
    pub key: &'static str,
    pub label: &'static str,
    pub base_url: &'static str,
    pub compat: ModelCompat,
    pub supports_images: bool,
    pub supports_reasoning: bool,
    pub thinking_levels: &'static [&'static str],
    pub default_thinking_level: &'static str,
    pub note: &'static str,
    pub model_types: &'static [&'static str],
}

fn compat(
    thinking_format: &str,
    max_tokens_field: &str,
    developer: bool,
    effort: bool,
    usage: bool,
    store: bool,
    reasoning_content: bool,
) -> ModelCompat {
    ModelCompat {
        thinking_format: thinking_format.to_string(),
        max_tokens_field: max_tokens_field.to_string(),
        supports_developer_role: developer,
        supports_reasoning_effort: effort,
        supports_usage_in_streaming: usage,
        supports_store: store,
        requires_reasoning_content: reasoning_content,
    }
}

pub fn provider_presets() -> Vec<ProviderPresetInfo> {
    vec![
        ProviderPresetInfo {
            key: "openai",
            label: "OpenAI",
            base_url: "https://api.openai.com/v1",
            compat: compat("openai", "max_completion_tokens", true, true, true, true, false),
            supports_images: true,
            supports_reasoning: true,
            thinking_levels: &["off", "minimal", "low", "medium", "high", "xhigh"],
            default_thinking_level: "medium",
            note: "支持 developer 角色与 store，可选 Responses 协议与图片输入",
            model_types: &["chat", "embedding"],
        },
        ProviderPresetInfo {
            key: "deepseek",
            label: "DeepSeek",
            base_url: "https://api.deepseek.com/v1",
            compat: compat("deepseek", "max_tokens", false, true, true, false, true),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "medium", "high"],
            default_thinking_level: "medium",
            note: "助手消息多轮工具调用需回传 reasoning_content",
            model_types: &["chat"],
        },
        ProviderPresetInfo {
            key: "zhipu",
            label: "智谱 GLM",
            base_url: "https://open.bigmodel.cn/api/paas/v4",
            compat: compat("zai", "max_tokens", false, false, true, false, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "medium", "high"],
            default_thinking_level: "medium",
            note: "不发送 reasoning_effort，兼容 thinking 开关",
            model_types: &["chat", "embedding", "rerank"],
        },
        ProviderPresetInfo {
            key: "qwen",
            label: "通义千问",
            base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
            compat: compat("qwen", "max_tokens", false, false, true, false, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "low", "medium", "high"],
            default_thinking_level: "medium",
            note: "不发送 reasoning_effort，支持 DashScope OpenAI 兼容模式",
            model_types: &["chat", "embedding"],
        },
        ProviderPresetInfo {
            key: "moonshot",
            label: "Moonshot Kimi",
            base_url: "https://api.moonshot.cn/v1",
            compat: compat("openai", "max_tokens", false, false, true, false, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "low", "medium", "high"],
            default_thinking_level: "medium",
            note: "不发送 reasoning_effort",
            model_types: &["chat"],
        },
        ProviderPresetInfo {
            key: "volcengine",
            label: "火山方舟",
            base_url: "https://ark.cn-beijing.volces.com/api/v3",
            compat: compat("deepseek", "max_tokens", false, false, true, false, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "low", "medium", "high"],
            default_thinking_level: "medium",
            note: "模型标识填写模型 ID 或推理接入点 ID",
            model_types: &["chat"],
        },
        ProviderPresetInfo {
            key: "siliconflow",
            label: "硅基流动",
            base_url: "https://api.siliconflow.cn/v1",
            compat: compat("qwen", "max_tokens", false, false, true, false, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "low", "medium", "high"],
            default_thinking_level: "medium",
            note: "不发送 reasoning_effort，支持对话/向量/重排",
            model_types: &["chat", "embedding", "rerank"],
        },
        ProviderPresetInfo {
            key: "openrouter",
            label: "OpenRouter",
            base_url: "https://openrouter.ai/api/v1",
            compat: compat("openrouter", "max_completion_tokens", false, true, true, true, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "minimal", "low", "medium", "high", "xhigh"],
            default_thinking_level: "medium",
            note: "思考强度写入 reasoning.effort",
            model_types: &["chat", "embedding"],
        },
        ProviderPresetInfo {
            key: "vllm",
            label: "vLLM / SGLang",
            base_url: "http://127.0.0.1:8000/v1",
            compat: compat("qwen-chat-template", "max_tokens", false, false, true, false, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "low", "medium", "high"],
            default_thinking_level: "medium",
            note: "私有化部署，可开启 thinking_prefill 解析省略 <think> 开标签的输出",
            model_types: &["chat", "embedding", "rerank"],
        },
        ProviderPresetInfo {
            key: "ollama",
            label: "Ollama",
            base_url: "http://127.0.0.1:11434/v1",
            compat: compat("openai", "max_tokens", false, true, true, false, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "low", "medium", "high"],
            default_thinking_level: "medium",
            note: "本机或内网部署，通常无需 API Key",
            model_types: &["chat", "embedding"],
        },
        ProviderPresetInfo {
            key: DEFAULT_PROVIDER,
            label: "自定义 / 外部代理",
            base_url: "",
            compat: compat("openai", "max_tokens", false, true, true, true, false),
            supports_images: false,
            supports_reasoning: true,
            thinking_levels: &["off", "minimal", "low", "medium", "high", "xhigh"],
            default_thinking_level: "medium",
            note: "兼容任意 OpenAI 接口或外部代理（如 Magpie/LiteLLM/OneAPI）",
            model_types: MODEL_TYPES,
        },
    ]
}

pub fn find_preset(provider: &str) -> ProviderPresetInfo {
    let key = provider.trim().to_ascii_lowercase();
    provider_presets()
        .into_iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| {
            provider_presets()
                .into_iter()
                .find(|p| p.key == DEFAULT_PROVIDER)
                .unwrap()
        })
}

pub fn resolve_compat(provider: &str, overrides: &Map<String, Value>) -> ModelCompat {
    let mut base = find_preset(provider).compat;
    if let Some(tf) = overrides.get("thinking_format").and_then(Value::as_str) {
        if THINKING_FORMATS.contains(&tf) {
            base.thinking_format = tf.to_string();
        }
    }
    if let Some(mtf) = overrides.get("max_tokens_field").and_then(Value::as_str) {
        if MAX_TOKENS_FIELDS.contains(&mtf) {
            base.max_tokens_field = mtf.to_string();
        }
    }
    if let Some(b) = overrides
        .get("supports_developer_role")
        .and_then(Value::as_bool)
    {
        base.supports_developer_role = b;
    }
    if let Some(b) = overrides
        .get("supports_reasoning_effort")
        .and_then(Value::as_bool)
    {
        base.supports_reasoning_effort = b;
    }
    if let Some(b) = overrides
        .get("supports_usage_in_streaming")
        .and_then(Value::as_bool)
    {
        base.supports_usage_in_streaming = b;
    }
    if let Some(b) = overrides.get("supports_store").and_then(Value::as_bool) {
        base.supports_store = b;
    }
    if let Some(b) = overrides
        .get("requires_reasoning_content")
        .and_then(Value::as_bool)
    {
        base.requires_reasoning_content = b;
    }
    base
}

/// 过滤掉网关锁定字段，确保自定义请求覆盖无法破坏流式协议或消息体结构。
pub fn scrub_request_overrides(
    raw: &Map<String, Value>,
    wire_api: &str,
) -> Map<String, Value> {
    let mut out = Map::new();
    for (k, v) in raw {
        if RESERVED_BODY_KEYS.contains(&k.as_str()) {
            continue;
        }
        if wire_api == "responses" && matches!(k.as_str(), "presence_penalty" | "frequency_penalty")
        {
            continue;
        }
        out.insert(k.clone(), v.clone());
    }
    out
}

pub fn build_call_preview(
    provider: &str,
    model_type: &str,
    wire_api: &str,
    base_url: &str,
    model_id: &str,
    compat_overrides: &Map<String, Value>,
    request_overrides: &Map<String, Value>,
    thinking_prefill: bool,
) -> Value {
    let preset = find_preset(provider);
    let eff_base = if base_url.trim().is_empty() {
        preset.base_url.to_string()
    } else {
        base_url.trim().trim_end_matches('/').to_string()
    };
    let eff_compat = resolve_compat(provider, compat_overrides);
    let eff_overrides = scrub_request_overrides(request_overrides, wire_api);
    let path = match model_type {
        "embedding" => "/embeddings",
        "rerank" => "/rerank",
        _ if wire_api == "responses" => "/responses",
        _ => "/chat/completions",
    };
    let target_url = if eff_base.is_empty() {
        path.to_string()
    } else {
        format!("{eff_base}{path}")
    };
    json!({
        "provider": preset.key,
        "provider_label": preset.label,
        "target_url": target_url,
        "wire_api": wire_api,
        "model_id": model_id,
        "compat": eff_compat,
        "thinking_prefill": thinking_prefill,
        "effective_request_overrides": eff_overrides,
        "note": preset.note,
    })
}
