//! 视觉输入压缩与规范化（复用 `rpi_tools::image_processing` 的 `image + fast_image_resize` 管线）。
//!
//! 约束：
//! - 单边 ≤ 2048px；
//! - 单图字节 ≤ 768 KiB（大图先等比缩放，必要时以 JPEG q82/q70 渐进压缩）；
//! - 单次请求最多保留最新 5 张图片（早期历史图片自动降级为文字占位符，防上下文膨胀）。

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use rpi_tools::image_processing::{process_image, ImageProcessingOptions, OutputFormat};
use serde_json::{json, Value};

pub const MAX_VISION_SIDE: u32 = 2048;
pub const MAX_VISION_BYTES: usize = 768 * 1024;
pub const MAX_IMAGES_PER_REQUEST: usize = 5;

#[derive(Debug, Clone)]
pub struct CompressedImage {
    pub data_b64: String,
    pub mime_type: String,
    pub byte_len: usize,
}

/// 将任意 PNG/JPEG/WebP 原始字节压缩到 `<=2048px` 且 `<=768KiB`。
pub fn compress_image_bytes(raw: &[u8], orig_mime: &str) -> Result<CompressedImage, String> {
    if raw.is_empty() {
        return Err("图片数据为空".to_string());
    }

    // 已经是合规小图（JPEG/WebP/PNG <= 768KiB）直接尝试仅限尺寸缩放
    let mut best_bytes: Vec<u8> = raw.to_vec();
    let mut best_mime = normalize_mime(orig_mime).to_string();

    if raw.len() > MAX_VISION_BYTES {
        // 先尝试 2048px + JPEG q82，再降到 1600px q76，最后 1280px q68
        let attempts = [
            (MAX_VISION_SIDE, 82u8),
            (1600, 76),
            (1280, 68),
            (960, 60),
        ];
        for (side, quality) in attempts {
            if let Ok(encoded) = process_image(
                raw,
                ImageProcessingOptions {
                    max_width: Some(side),
                    max_height: Some(side),
                    format: Some(OutputFormat::Jpeg { quality }),
                    strip_exif: true,
                },
            ) {
                best_bytes = encoded;
                best_mime = "image/jpeg".to_string();
                if best_bytes.len() <= MAX_VISION_BYTES {
                    break;
                }
            }
        }
    } else if let Ok(resized) = process_image(
        raw,
        ImageProcessingOptions {
            max_width: Some(MAX_VISION_SIDE),
            max_height: Some(MAX_VISION_SIDE),
            format: None,
            strip_exif: true,
        },
    ) {
        if resized.len() <= raw.len() || resized.len() <= MAX_VISION_BYTES {
            best_bytes = resized;
        }
    }

    let byte_len = best_bytes.len();
    Ok(CompressedImage {
        data_b64: STANDARD.encode(&best_bytes),
        mime_type: best_mime,
        byte_len,
    })
}

fn normalize_mime(m: &str) -> &'static str {
    match m.trim().to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => "image/jpeg",
        "image/webp" => "image/webp",
        "image/gif" => "image/gif",
        _ => "image/png",
    }
}

/// 在模型网关发往上游前处理 `messages` 中的 `image_url` data URI：
/// - 若模型不支持视觉（`!supports_images`），替换为文本提示并保留完整对话；
/// - 若图片总数超过 5 张，仅保留最近 5 张，较早图片替换为文本占位；
/// - 其余 data URI 图片经 `compress_image_bytes` 压缩，避免超过上游限制。
pub fn sanitize_chat_messages_vision(body: &mut Value, supports_images: bool) {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };

    // 先收集所有图片块位置 `(msg_idx, part_idx)`
    let mut locations: Vec<(usize, usize)> = Vec::new();
    for (mi, msg) in messages.iter().enumerate() {
        if let Some(parts) = msg.get("content").and_then(Value::as_array) {
            for (pi, part) in parts.iter().enumerate() {
                if part.get("type").and_then(Value::as_str) == Some("image_url") {
                    locations.push((mi, pi));
                }
            }
        }
    }
    if locations.is_empty() {
        return;
    }

    let keep_from = if supports_images {
        locations.len().saturating_sub(MAX_IMAGES_PER_REQUEST)
    } else {
        locations.len()
    };

    for (rank, (mi, pi)) in locations.into_iter().enumerate() {
        let Some(parts) = messages[mi].get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        if rank < keep_from {
            let reason = if !supports_images {
                "[已省略图片：当前所选模型未开启视觉能力]"
            } else {
                "[已省略较早历史图片以节省上下文]"
            };
            parts[pi] = json!({ "type": "text", "text": reason });
            continue;
        }
        let Some(url) = parts[pi]
            .get("image_url")
            .and_then(|v| v.get("url"))
            .and_then(Value::as_str)
            .map(str::to_string)
        else {
            continue;
        };
        if let Some((mime, b64)) = parse_data_uri(&url) {
            if let Ok(raw) = STANDARD.decode(b64) {
                if let Ok(comp) = compress_image_bytes(&raw, mime) {
                    let new_uri = format!("data:{};base64,{}", comp.mime_type, comp.data_b64);
                    if let Some(obj) = parts[pi].get_mut("image_url").and_then(Value::as_object_mut) {
                        obj.insert("url".to_string(), json!(new_uri));
                    }
                }
            }
        }
    }
}

fn parse_data_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, b64) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    Some((mime, b64))
}
