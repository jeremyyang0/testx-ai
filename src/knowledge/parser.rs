//! 多格式文档解析器：
//! - Office / PDF / EPUB / ODT / ODS / ODP / RTF / CSV：纯 Rust `anydoc`（零 Python/C 依赖）；
//! - 扫描 PDF（`ConvertError::NeedsOcr`）：自动路由至管理员配置的外部 OCR HTTP 解析服务，未配置时给出清晰指引；
//! - HTML / Markdown / 纯文本 / 代码 / 日志：UTF-8 / GB18030 自动解码；
//! - 独立图片：直接落盘为 Asset #1 供 VLM 生成视觉描述；
//! - 电子表格（XLSX / XLS / ODS / CSV）：通过 `calamine` 提取结构化多 Sheet JSON 供前端预览。

use anydoc::model::{
    Block, CellSlot, Document, ImageSource, Inline, LinkTarget, List, MarkerKind, Table,
};
use anydoc::{ConvertError, Format};
use calamine::{open_workbook_auto_from_rs, Data, Reader};
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use std::io::Cursor;
use std::sync::OnceLock;
use std::time::Duration;

use crate::knowledge::domain::guess_mime_from_ext;

#[derive(Debug, Clone)]
pub struct ParsedAsset {
    pub asset_index: i32,
    pub origin_part: String,
    pub mime_type: String,
    pub bytes: Vec<u8>,
    pub width: i32,
    pub height: i32,
    pub page_no: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct ParsedDocument {
    pub markdown: String,
    pub assets: Vec<ParsedAsset>,
    pub is_standalone_image: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct OcrParserConfig {
    pub url: String,
    pub token: String,
    pub vlm_pdf_fallback_enabled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpreadsheetSheet {
    pub name: String,
    pub rows: Vec<Vec<String>>,
    pub total_rows: usize,
    pub truncated: bool,
}

pub fn is_image_ext(ext: &str) -> bool {
    matches!(
        ext.trim().trim_start_matches('.').to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp"
    )
}

pub fn is_spreadsheet_ext(ext: &str) -> bool {
    matches!(
        ext.trim().trim_start_matches('.').to_ascii_lowercase().as_str(),
        "xlsx" | "xlsm" | "xlsb" | "xls" | "ods" | "csv"
    )
}

/// 统一多格式解析入口（在异步上下文中运行，CPU 密集型 anydoc 解析自动 offload 到 `spawn_blocking`）。
pub async fn parse_document_bytes(
    file_name: &str,
    file_ext: &str,
    mime_type: &str,
    bytes: Vec<u8>,
    ocr_cfg: &OcrParserConfig,
) -> Result<ParsedDocument, String> {
    let ext = file_ext
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase();

    // 1. 独立图片文件
    if is_image_ext(&ext) || mime_type.starts_with("image/") {
        let mime = if mime_type.starts_with("image/") {
            mime_type.to_string()
        } else {
            guess_mime_from_ext(&ext).to_string()
        };
        let (width, height) = detect_image_dimensions(&bytes);
        let asset = ParsedAsset {
            asset_index: 1,
            origin_part: file_name.to_string(),
            mime_type: mime,
            bytes,
            width,
            height,
            page_no: Some(1),
        };
        let markdown = format!("# {file_name}\n\n![{file_name}](kb-asset://1)\n");
        return Ok(ParsedDocument {
            markdown,
            assets: vec![asset],
            is_standalone_image: true,
            warnings: Vec::new(),
        });
    }

    // 2. HTML 轻量清洗为 Markdown
    if matches!(ext.as_str(), "html" | "htm") {
        let raw = decode_text_bytes(&bytes);
        let md = html_to_markdown(&raw);
        if md.trim().is_empty() {
            return Err("HTML 文档解析后内容为空".to_string());
        }
        return Ok(ParsedDocument {
            markdown: md,
            assets: Vec::new(),
            is_standalone_image: false,
            warnings: Vec::new(),
        });
    }

    // 3. anydoc 支持的富文档格式（Office / PDF / EPUB / ODT / ODS / ODP / RTF / CSV）
    let anydoc_fmt = Format::from_extension(&ext).or_else(|| Format::from_bytes(&bytes));
    if let Some(fmt) = anydoc_fmt {
        let raw_for_ocr = if fmt == Format::Pdf {
            Some(bytes.clone())
        } else {
            None
        };
        let parsed_res = tokio::task::spawn_blocking(move || parse_with_anydoc(&bytes, fmt))
            .await
            .map_err(|e| format!("文档解析工作线程异常: {e}"))?;

        match parsed_res {
            Ok(doc) => return Ok(doc),
            Err(AnydocFailure::NeedsOcr { pages, page_count }) => {
                if !ocr_cfg.url.trim().is_empty() {
                    let pdf_bytes = raw_for_ocr.unwrap_or_default();
                    let md = call_external_ocr(
                        &ocr_cfg.url,
                        &ocr_cfg.token,
                        file_name,
                        "application/pdf",
                        pdf_bytes,
                    )
                    .await?;
                    return Ok(ParsedDocument {
                        markdown: md,
                        assets: Vec::new(),
                        is_standalone_image: false,
                        warnings: vec![format!(
                            "PDF 第 {:?} 页（共 {} 页）为扫描页，已通过外部 OCR 服务解析",
                            pages, page_count
                        )],
                    });
                }
                let sample: Vec<String> = pages.iter().take(8).map(|p| p.to_string()).collect();
                let suffix = if pages.len() > 8 { "..." } else { "" };
                return Err(format!(
                    "该 PDF 为扫描件或纯图页面（共 {page_count} 页，需 OCR 页码: {}{suffix}）。请前往「系统设置 → AI 配置 → 知识库配置」配置外部 OCR 解析服务地址后重新解析。",
                    sample.join(", ")
                ));
            }
            Err(AnydocFailure::Other(msg)) => {
                // CSV/RTF 等若 anydoc 失败可回退纯文本，PDF/二进制 Office 直接报明确错误
                if ext == "csv" {
                    let txt = decode_text_bytes(&raw_for_ocr.unwrap_or_default());
                    if !txt.trim().is_empty() {
                        return Ok(ParsedDocument {
                            markdown: txt,
                            assets: Vec::new(),
                            is_standalone_image: false,
                            warnings: vec![format!("CSV 使用纯文本回退解析: {msg}")],
                        });
                    }
                }
                return Err(msg);
            }
        }
    }

    // 4. 原生纯文本 / Markdown / 代码 / JSON / YAML / XML / 日志
    let txt = decode_text_bytes(&bytes);
    if txt.trim().is_empty() {
        return Err("文档内容为空，无法切分入库".to_string());
    }
    let normalized = txt.replace("\r\n", "\n").replace('\r', "\n");
    Ok(ParsedDocument {
        markdown: normalized,
        assets: Vec::new(),
        is_standalone_image: false,
        warnings: Vec::new(),
    })
}

enum AnydocFailure {
    NeedsOcr { pages: Vec<u32>, page_count: u32 },
    Other(String),
}

fn parse_with_anydoc(bytes: &[u8], fmt: Format) -> Result<ParsedDocument, AnydocFailure> {
    if fmt == Format::Pdf {
        match anydoc::to_markdown_bytes(bytes, Some(Format::Pdf)) {
            Ok(md) => {
                if md.trim().is_empty() {
                    return Err(AnydocFailure::Other("PDF 未提取到有效文本内容".to_string()));
                }
                return Ok(ParsedDocument {
                    markdown: md.replace("\r\n", "\n"),
                    assets: Vec::new(),
                    is_standalone_image: false,
                    warnings: Vec::new(),
                });
            }
            Err(ConvertError::NeedsOcr { pages, page_count }) => {
                return Err(AnydocFailure::NeedsOcr { pages, page_count });
            }
            Err(ConvertError::Encrypted) => {
                return Err(AnydocFailure::Other("文档已加密或受密码保护，无法解析".to_string()));
            }
            Err(err) => {
                return Err(AnydocFailure::Other(format!("PDF 解析失败: {err}")));
            }
        }
    }

    match anydoc::to_document(bytes, Some(fmt)) {
        Ok(doc) => {
            // 收集有效图片资产并重新编号（1-based），同时记录旧 AssetId -> 新 asset_index 映射
            let mut assets: Vec<ParsedAsset> = Vec::new();
            let mut id_map: Vec<Option<i32>> = vec![None; doc.assets.len()];
            for (raw_idx, asset) in doc.assets.iter().enumerate() {
                if asset.bytes.is_empty() || !asset.media_type.starts_with("image/") {
                    continue;
                }
                let next_index = (assets.len() + 1) as i32;
                let (w, h) = detect_image_dimensions(&asset.bytes);
                assets.push(ParsedAsset {
                    asset_index: next_index,
                    origin_part: asset.origin_part.clone(),
                    mime_type: asset.media_type.clone(),
                    bytes: asset.bytes.clone(),
                    width: w,
                    height: h,
                    page_no: None,
                });
                id_map[raw_idx] = Some(next_index);
            }

            let mut md = render_anydoc_document(&doc, &id_map);
            if md.trim().is_empty() {
                if let Ok(fallback) = anydoc::to_markdown_bytes(bytes, Some(fmt)) {
                    md = fallback;
                }
            }
            if md.trim().is_empty() && assets.is_empty() {
                return Err(AnydocFailure::Other("文档未提取到有效文本或图片内容".to_string()));
            }
            Ok(ParsedDocument {
                markdown: md.replace("\r\n", "\n"),
                assets,
                is_standalone_image: false,
                warnings: Vec::new(),
            })
        }
        Err(ConvertError::Encrypted) => {
            Err(AnydocFailure::Other("文档已加密或受密码保护，无法解析".to_string()))
        }
        Err(err) => Err(AnydocFailure::Other(format!("文档解析失败: {err}"))),
    }
}

/// 将 `anydoc::model::Document` 渲染为保留 `![alt](kb-asset://N)` 内联图片定位的 GFM Markdown。
fn render_anydoc_document(doc: &Document, asset_map: &[Option<i32>]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for block in &doc.blocks {
        if let Some(rendered) = render_block(block, asset_map, 0) {
            if !rendered.trim().is_empty() {
                parts.push(rendered);
            }
        }
    }
    if !doc.notes.is_empty() {
        let mut note_lines = Vec::new();
        for (idx, note) in doc.notes.iter().enumerate() {
            let body: Vec<String> = note
                .blocks
                .iter()
                .filter_map(|b| render_block(b, asset_map, 0))
                .filter(|s| !s.trim().is_empty())
                .collect();
            if !body.is_empty() {
                note_lines.push(format!("[^{}]: {}", idx + 1, body.join(" ")));
            }
        }
        if !note_lines.is_empty() {
            parts.push(note_lines.join("\n"));
        }
    }
    let mut out = parts.join("\n\n");
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn render_block(block: &Block, asset_map: &[Option<i32>], indent: usize) -> Option<String> {
    match block {
        Block::Heading { level, content, .. } => {
            let txt = render_inlines(content, asset_map).trim().to_string();
            if txt.is_empty() {
                return None;
            }
            let lvl = (*level).clamp(1, 6) as usize;
            Some(format!("{} {}", "#".repeat(lvl), txt))
        }
        Block::Paragraph(inlines) => {
            let txt = render_inlines(inlines, asset_map);
            let trimmed = txt.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Block::List(list) => render_list(list, asset_map, indent),
        Block::Table(table) => render_table(table, asset_map),
        Block::BlockQuote(inner) => {
            let body: Vec<String> = inner
                .iter()
                .filter_map(|b| render_block(b, asset_map, 0))
                .collect();
            if body.is_empty() {
                return None;
            }
            let quoted = body
                .join("\n\n")
                .lines()
                .map(|l| format!("> {l}"))
                .collect::<Vec<_>>()
                .join("\n");
            Some(quoted)
        }
        Block::CodeBlock { lang, text } => {
            let l = lang.as_deref().unwrap_or("").trim();
            Some(format!("```{l}\n{}\n```", text.trim_end_matches('\n')))
        }
        Block::Rule => Some("---".to_string()),
        Block::Math(tex) => {
            let t = tex.trim();
            if t.is_empty() {
                None
            } else {
                Some(format!("$$\n{t}\n$$"))
            }
        }
    }
}

fn render_list(list: &List, asset_map: &[Option<i32>], indent: usize) -> Option<String> {
    let pad = "  ".repeat(indent);
    let mut lines: Vec<String> = Vec::new();
    for (idx, item) in list.items.iter().enumerate() {
        let marker = match list.marker {
            MarkerKind::Bullet => "-".to_string(),
            MarkerKind::Decimal
            | MarkerKind::LowerAlpha
            | MarkerKind::UpperAlpha
            | MarkerKind::LowerRoman
            | MarkerKind::UpperRoman => format!("{}.", list.start as usize + idx),
        };
        let mut item_parts: Vec<String> = Vec::new();
        for b in &item.blocks {
            if let Some(s) = render_block(b, asset_map, indent + 1) {
                if !s.trim().is_empty() {
                    item_parts.push(s);
                }
            }
        }
        if item_parts.is_empty() {
            continue;
        }
        let first = &item_parts[0];
        lines.push(format!("{pad}{marker} {first}"));
        for extra in item_parts.iter().skip(1) {
            for l in extra.lines() {
                lines.push(format!("{pad}  {l}"));
            }
        }
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

fn render_table(table: &Table, asset_map: &[Option<i32>]) -> Option<String> {
    let mut rows_text: Vec<Vec<String>> = Vec::new();
    let mut max_cols = 0usize;
    for row in &table.grid {
        let mut cells: Vec<String> = Vec::new();
        for slot in row {
            match slot {
                CellSlot::Origin(cell) => {
                    let body: Vec<String> = cell
                        .blocks
                        .iter()
                        .filter_map(|b| render_block(b, asset_map, 0))
                        .collect();
                    let cleaned = body
                        .join(" ")
                        .replace('\n', " ")
                        .replace('|', "\\|")
                        .trim()
                        .to_string();
                    cells.push(cleaned);
                }
                CellSlot::Covered { .. } => {
                    cells.push(String::new());
                }
            }
        }
        max_cols = max_cols.max(cells.len());
        rows_text.push(cells);
    }
    if rows_text.is_empty() || max_cols == 0 {
        return None;
    }
    let mut lines: Vec<String> = Vec::with_capacity(rows_text.len() + 1);
    for (r_idx, mut row) in rows_text.into_iter().enumerate() {
        row.resize(max_cols, String::new());
        lines.push(format!("| {} |", row.join(" | ")));
        if r_idx == 0 {
            let sep = vec!["---"; max_cols].join(" | ");
            lines.push(format!("| {sep} |"));
        }
    }
    Some(lines.join("\n"))
}

fn render_inlines(inlines: &[Inline], asset_map: &[Option<i32>]) -> String {
    let mut out = String::new();
    for inline in inlines {
        match inline {
            Inline::Text { text, style } => {
                if text.is_empty() {
                    continue;
                }
                if style.code {
                    out.push('`');
                    out.push_str(text);
                    out.push('`');
                } else if style.bold && style.italic {
                    out.push_str("***");
                    out.push_str(text);
                    out.push_str("***");
                } else if style.bold {
                    out.push_str("**");
                    out.push_str(text);
                    out.push_str("**");
                } else if style.italic {
                    out.push('*');
                    out.push_str(text);
                    out.push('*');
                } else {
                    out.push_str(text);
                }
            }
            Inline::Link { content, target } => {
                let label = render_inlines(content, asset_map);
                match target {
                    LinkTarget::External(u) | LinkTarget::Relative(u) => {
                        if label.trim().is_empty() {
                            out.push_str(u);
                        } else {
                            out.push_str(&format!("[{label}]({u})"));
                        }
                    }
                    LinkTarget::Anchor(_) => out.push_str(&label),
                }
            }
            Inline::Image { alt, source } => match source {
                ImageSource::Asset(aid) => {
                    if let Some(Some(idx)) = asset_map.get(aid.0) {
                        let clean_alt = alt.replace(['\r', '\n', '[', ']'], " ");
                        let label = if clean_alt.trim().is_empty() {
                            format!("图片 #{idx}")
                        } else {
                            clean_alt.trim().to_string()
                        };
                        out.push_str(&format!("![{label}](kb-asset://{idx})"));
                    } else if !alt.trim().is_empty() {
                        out.push_str(alt.trim());
                    }
                }
                ImageSource::External(url) => {
                    out.push_str(&format!("![{}]({url})", alt.trim()));
                }
                ImageSource::Unavailable => {
                    if !alt.trim().is_empty() {
                        out.push_str(alt.trim());
                    }
                }
            },
            Inline::NoteRef(id) => {
                out.push_str(&format!("[^{id}]"));
            }
            Inline::LineBreak => out.push('\n'),
            Inline::Math(tex) => {
                let t = tex.trim();
                if !t.is_empty() {
                    out.push_str(&format!("${t}$"));
                }
            }
            Inline::Checkbox(checked) => {
                out.push_str(if *checked { "[x] " } else { "[ ] " });
            }
            Inline::Anchor(_) => {}
        }
    }
    out
}

/// 调用外部 OCR / 文档解析 HTTP 服务（兼容 MinerU / Docling / 自定义 `/parse` multipart 协议）。
pub async fn call_external_ocr(
    url: &str,
    token: &str,
    file_name: &str,
    mime_type: &str,
    bytes: Vec<u8>,
) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|e| format!("创建 OCR HTTP 客户端失败: {e}"))?;

    let part = reqwest::multipart::Part::bytes(bytes)
        .file_name(file_name.to_string())
        .mime_str(mime_type)
        .map_err(|e| format!("构造 OCR 上传分片失败: {e}"))?;
    let form = reqwest::multipart::Form::new().part("file", part);

    let mut req = client.post(url.trim()).multipart(form);
    if !token.trim().is_empty() {
        req = req.bearer_auth(token.trim());
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("请求外部 OCR 服务失败: {e}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        let short: String = text.trim().chars().take(300).collect();
        return Err(format!("外部 OCR 服务返回 HTTP {}: {short}", status.as_u16()));
    }
    if let Ok(val) = serde_json::from_str::<Value>(&text) {
        let extracted = val
            .get("markdown")
            .or_else(|| val.get("text"))
            .or_else(|| val.get("content"))
            .or_else(|| val.get("data").and_then(|d| d.get("markdown").or_else(|| d.get("text"))))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !extracted.trim().is_empty() {
            return Ok(extracted.to_string());
        }
    }
    if text.trim().is_empty() {
        return Err("外部 OCR 服务返回空内容".to_string());
    }
    Ok(text)
}

/// 测试外部 OCR 解析服务连通性（发送最小健康检查或 OPTIONS/GET 探测）。
pub async fn test_external_ocr_connection(url: &str, token: &str) -> Result<(u16, String), String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err("请先填写外部 OCR 解析服务地址".to_string());
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(12))
        .build()
        .map_err(|e| format!("构建 HTTP 客户端失败: {e}"))?;
    let mut rb = client.get(trimmed);
    if !token.trim().is_empty() {
        rb = rb.bearer_auth(token.trim());
    }
    match rb.send().await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            // 许多 OCR 接口仅接受 POST，GET 返回 405 也代表端点可达且已鉴权
            if (200..300).contains(&code) || code == 405 {
                Ok((code, format!("外部 OCR 服务端点可达（HTTP {code}）")))
            } else {
                let body = resp.text().await.unwrap_or_default();
                let short: String = body.trim().chars().take(200).collect();
                Err(format!("外部 OCR 服务返回 HTTP {code}: {short}"))
            }
        }
        Err(err) => Err(format!("连接外部 OCR 服务失败: {err}")),
    }
}

/// 电子表格多 Sheet 提取（供前端 XLSX/XLS/ODS/CSV 在线表格预览，单 Sheet 最多 500 行防卡顿）。
pub fn extract_spreadsheet_sheets(ext: &str, bytes: &[u8]) -> Result<Vec<SpreadsheetSheet>, String> {
    const MAX_PREVIEW_ROWS: usize = 500;
    let ext_lower = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    if ext_lower == "csv" {
        let text = decode_text_bytes(bytes);
        let mut rows: Vec<Vec<String>> = Vec::new();
        let mut total = 0usize;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            total += 1;
            if rows.len() < MAX_PREVIEW_ROWS {
                rows.push(parse_csv_line(line));
            }
        }
        return Ok(vec![SpreadsheetSheet {
            name: "CSV".to_string(),
            truncated: total > MAX_PREVIEW_ROWS,
            total_rows: total,
            rows,
        }]);
    }

    let mut wb = open_workbook_auto_from_rs(Cursor::new(bytes))
        .map_err(|e| format!("打开表格文件失败: {e}"))?;
    let names = wb.sheet_names();
    let mut sheets = Vec::with_capacity(names.len());
    for name in names {
        let Ok(range) = wb.worksheet_range(&name) else {
            continue;
        };
        let total_rows = range.height();
        let mut rows: Vec<Vec<String>> = Vec::new();
        for row in range.rows().take(MAX_PREVIEW_ROWS) {
            rows.push(row.iter().map(cell_data_to_string).collect());
        }
        sheets.push(SpreadsheetSheet {
            name,
            truncated: total_rows > MAX_PREVIEW_ROWS,
            total_rows,
            rows,
        });
    }
    Ok(sheets)
}

fn cell_data_to_string(cell: &Data) -> String {
    match cell {
        Data::Empty => String::new(),
        Data::String(s) => s.clone(),
        Data::Int(i) => i.to_string(),
        Data::Float(f) => {
            if f.fract().abs() < 1e-9 {
                format!("{:.0}", f)
            } else {
                f.to_string()
            }
        }
        Data::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_string(),
        Data::DateTime(dt) => dt.to_string(),
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => format!("#{e:?}"),
    }
}

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut cols = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            cols.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    cols.push(cur.trim().to_string());
    cols
}

/// 智能文本解码：优先 UTF-8（去 BOM），否则使用 GB18030 解码常见中文 Windows 文档/日志。
pub fn decode_text_bytes(bytes: &[u8]) -> String {
    let stripped = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if let Ok(s) = std::str::from_utf8(stripped) {
        return s.to_string();
    }
    let (decoded, _, _) = encoding_rs::GB18030.decode(stripped);
    decoded.into_owned()
}

fn html_to_markdown(html: &str) -> String {
    static RE_SCRIPT: OnceLock<Regex> = OnceLock::new();
    static RE_STYLE: OnceLock<Regex> = OnceLock::new();
    static RE_TAGS: OnceLock<Regex> = OnceLock::new();
    static RE_BLANKS: OnceLock<Regex> = OnceLock::new();

    let re_script = RE_SCRIPT.get_or_init(|| Regex::new("(?is)<script[^>]*>.*?</script>").unwrap());
    let re_style = RE_STYLE.get_or_init(|| Regex::new("(?is)<style[^>]*>.*?</style>").unwrap());
    let re_tags = RE_TAGS.get_or_init(|| Regex::new("(?is)<[^>]+>").unwrap());
    let re_blanks = RE_BLANKS.get_or_init(|| Regex::new("\n{3,}").unwrap());

    let mut s = re_script.replace_all(html, "").into_owned();
    s = re_style.replace_all(&s, "").into_owned();
    for (tag, prefix) in [
        ("<h1", "\n# "),
        ("<h2", "\n## "),
        ("<h3", "\n### "),
        ("<h4", "\n#### "),
        ("<li", "\n- "),
        ("<p", "\n\n"),
        ("<br", "\n"),
        ("<tr", "\n"),
        ("</tr", "\n"),
        ("</div", "\n"),
    ] {
        s = s.replace(tag, prefix);
        s = s.replace(&tag.to_ascii_uppercase(), prefix);
    }
    let stripped = re_tags.replace_all(&s, "");
    let unescaped = stripped
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    re_blanks
        .replace_all(&unescaped, "\n\n")
        .trim()
        .to_string()
}

/// 零依赖读取 PNG / GIF / JPEG / WebP 原始宽高（失败时返回 (0, 0)）。
pub fn detect_image_dimensions(bytes: &[u8]) -> (i32, i32) {
    // PNG: 8-byte sig + IHDR length(4) + "IHDR"(4) + width(4) + height(4)
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as i32;
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as i32;
        return (w, h);
    }
    // GIF
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        let w = u16::from_le_bytes([bytes[6], bytes[7]]) as i32;
        let h = u16::from_le_bytes([bytes[8], bytes[9]]) as i32;
        return (w, h);
    }
    // JPEG SOF0/SOF2
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 9 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            let marker = bytes[i + 1];
            if matches!(marker, 0xC0 | 0xC1 | 0xC2) {
                let h = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as i32;
                let w = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]) as i32;
                return (w, h);
            }
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if seg_len < 2 {
                break;
            }
            i += 2 + seg_len;
        }
    }
    (0, 0)
}
