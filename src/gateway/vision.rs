//! 视觉输入压缩与规范化（复用 `rpi_tools::image_processing` 的 `image + fast_image_resize` 管线）。
//!
//! 约束：
//! - 单边 ≤ 1920px（严格低于 `rpi-tools::INLINE_IMAGE_MAX_SIDE = 2000`，确保 `rpi-harness` 直接零成本透传，
//!   不会触发二次缩放、JPEG 被重新膨胀为 PNG，也不会向用户消息注入 `[Image converted/resized]` 英文提示）；
//! - 单图字节 ≤ 768 KiB（大图先等比缩放，RGBA 自动合成白底再以 JPEG q82/q76/q68/q60 渐进压缩）；
//! - 单次请求最多保留最新 5 张图片（早期历史图片自动降级为文字占位符，防上下文膨胀）。

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use rpi_tools::image_processing::{
    detect_image_mime, get_image_dimensions, has_exif_orientation_transform, process_image,
    ImageProcessingOptions, OutputFormat,
};
use serde_json::{json, Value};

pub const MAX_VISION_SIDE: u32 = 1920;
pub const MAX_VISION_BYTES: usize = 768 * 1024;
pub const MAX_IMAGES_PER_REQUEST: usize = 5;

#[derive(Debug, Clone)]
pub struct CompressedImage {
    pub data_b64: String,
    pub mime_type: String,
    pub byte_len: usize,
}

/// 将任意 PNG/JPEG/WebP/BMP/GIF 原始字节压缩规范到 `<=1920px`、`<=768KiB`、无 EXIF 旋转且 MIME 与魔数一致。
pub fn compress_image_bytes(raw: &[u8], orig_mime: &str) -> Result<CompressedImage, String> {
    if raw.is_empty() {
        return Err("图片数据为空".to_string());
    }

    let detected_mime = detect_image_mime(raw);
    let dims = get_image_dimensions(raw).ok();
    let needs_orient = has_exif_orientation_transform(raw);
    let supported_passthrough = matches!(
        detected_mime,
        Some("image/png" | "image/jpeg" | "image/webp" | "image/gif")
    );
    let within_dims = dims
        .map(|(w, h)| w <= MAX_VISION_SIDE && h <= MAX_VISION_SIDE)
        .unwrap_or(false);

    // 已经合规的小图（格式受支持、单边 <= 1920px、字节 <= 768KiB、无 EXIF 旋转）：原样保留零损透传
    if supported_passthrough && within_dims && raw.len() <= MAX_VISION_BYTES && !needs_orient {
        return Ok(CompressedImage {
            data_b64: STANDARD.encode(raw),
            mime_type: detected_mime.unwrap().to_string(),
            byte_len: raw.len(),
        });
    }

    let mut best_bytes: Option<Vec<u8>> = None;
    let mut best_mime = normalize_mime(detected_mime.unwrap_or(orig_mime)).to_string();

    // 若原图本身是 PNG/WebP/BMP，先尝试仅缩放到 <= 1920px 保持无损 PNG（若体积 <= 768KiB 直接采用，文字截图更锐利）
    if !matches!(detected_mime, Some("image/jpeg")) {
        if let Ok(png_bytes) = process_image(
            raw,
            ImageProcessingOptions {
                max_width: Some(MAX_VISION_SIDE),
                max_height: Some(MAX_VISION_SIDE),
                format: Some(OutputFormat::Png),
                strip_exif: true,
            },
        ) {
            if png_bytes.len() <= MAX_VISION_BYTES {
                return Ok(CompressedImage {
                    byte_len: png_bytes.len(),
                    data_b64: STANDARD.encode(&png_bytes),
                    mime_type: "image/png".to_string(),
                });
            }
            best_bytes = Some(png_bytes);
            best_mime = "image/png".to_string();
        }
    }

    // 体积超限或源图为大尺寸 JPEG：逐档缩放 + JPEG 压缩（process_image 内置 RGBA 白底合成与 EXIF 方向校正）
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
            let len = encoded.len();
            best_bytes = Some(encoded);
            best_mime = "image/jpeg".to_string();
            if len <= MAX_VISION_BYTES {
                break;
            }
        }
    }

    let final_bytes = best_bytes.unwrap_or_else(|| raw.to_vec());
    let final_mime = detect_image_mime(&final_bytes)
        .map(str::to_string)
        .unwrap_or(best_mime);
    let byte_len = final_bytes.len();
    Ok(CompressedImage {
        data_b64: STANDARD.encode(&final_bytes),
        mime_type: final_mime,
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

#[cfg(test)]
mod tests {
    use super::*;
    use rpi_tools::image_processing::prepare_inline_image;

    fn make_noisy_rgba_png(w: u32, h: u32) -> Vec<u8> {
        // 用简单 PNG 生成器构造大于 768KiB 且尺寸超过 2000px 的测试图（经 process_image 编码）
        // 这里构造 2400x1300 的最小 BMP 再交给 process_image 编码为 PNG，保证测试零额外依赖
        let row_stride = ((w * 3 + 3) / 4) * 4;
        let pixel_bytes = (row_stride * h) as usize;
        let file_size = 54 + pixel_bytes;
        let mut bmp = Vec::with_capacity(file_size);
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&(file_size as u32).to_le_bytes());
        bmp.extend_from_slice(&[0u8; 4]);
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&(w as i32).to_le_bytes());
        bmp.extend_from_slice(&(h as i32).to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&[0u8; 24]);
        let mut seed: u32 = 0x1234_5678;
        for _y in 0..h {
            for _x in 0..w {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                bmp.push((seed & 0xff) as u8);
                bmp.push(((seed >> 8) & 0xff) as u8);
                bmp.push(((seed >> 16) & 0xff) as u8);
            }
            for _ in (w * 3)..row_stride {
                bmp.push(0);
            }
        }
        process_image(
            &bmp,
            ImageProcessingOptions {
                max_width: None,
                max_height: None,
                format: Some(OutputFormat::Png),
                strip_exif: true,
            },
        )
        .expect("encode test png")
    }

    #[test]
    fn compressed_large_image_passes_rpi_inline_without_reencode_or_hints() {
        let big_png = make_noisy_rgba_png(2400, 1300);
        assert!(big_png.len() > MAX_VISION_BYTES);

        let comp = compress_image_bytes(&big_png, "image/png").expect("compress big png");
        assert!(comp.byte_len <= MAX_VISION_BYTES, "compressed len={} exceeds limit", comp.byte_len);
        assert_eq!(comp.mime_type, "image/jpeg");

        let decoded = STANDARD.decode(&comp.data_b64).expect("decode b64");
        let (w, h) = get_image_dimensions(&decoded).expect("dims");
        assert!(w <= MAX_VISION_SIDE && h <= MAX_VISION_SIDE, "got {w}x{h}");

        // 核心回归验证：rpi-harness 内部的 prepare_inline_image 必须直接零损耗透传，
        // 绝不把 JPEG 重新转回 PNG，也绝不产生 `[Image converted/resized]` 污染提示！
        let inline = prepare_inline_image(&decoded).expect("prepare_inline_image");
        assert!(
            inline.hints.is_empty(),
            "unexpected rpi hints: {:?}",
            inline.hints
        );
        assert_eq!(inline.mime_type, "image/jpeg");
        assert_eq!(inline.data, comp.data_b64);
    }
}
