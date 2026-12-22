//! 多策略结构感知分块器（与老版 TestX / WeKnora 策略对齐）：
//! - `auto`（自动）：分析文档结构，自动在 `heading` / `heuristic` / `legacy` 间择优；
//! - `heading`（按标题切分）：按 Markdown ATX (`#`..`######`) 与 Setext (`===`/`---`) 标题边界切分，
//!   支持配置 `heading_max_level` (1..=6) 控制切分深度，空父标题自动向下归并并保留完整标题路径面包屑
//!   （`heading_path`，如 `第1章 架构 > 1.2 检索引擎`）；单节超长时按优先级分隔符递归细分并继承标题路径；
//! - `heuristic`（结构感知）：针对无 Markdown 标题的 PDF / Word / 文本，识别分页符、中文章节编号
//!   （`第一章`、`一、`）、数字大纲编号（`1.`、`1.2 `）及全大写英文标题行；
//! - `legacy`（按长度切分）：忽略标题结构，纯按字符窗口、重叠长度和自定义分隔符列表切分；
//! - 全策略均支持父子分块（Parent-Child）与扁平分块（Flat），追踪页码与 `kb-asset://N` 图片引用。

use chrono::Utc;
use regex::Regex;
use std::collections::HashMap;
use std::sync::OnceLock;
use uuid::Uuid;

use crate::knowledge::domain::{estimate_token_count, KbBaseConfig, KbChunkRecord};

#[derive(Debug, Clone)]
struct SectionBlock {
    heading_path: String,
    page_no: Option<i32>,
    text: String,
    char_start: usize,
    _char_end: usize,
}

/// 根据配置与文档内容判定最终生效的分块策略。
pub fn resolve_effective_strategy(markdown: &str, requested: &str) -> &'static str {
    match requested.trim().to_ascii_lowercase().as_str() {
        "heading" => "heading",
        "heuristic" => "heuristic",
        "legacy" => "legacy",
        _ => analyze_document_strategy(markdown),
    }
}

/// 自动文档分析器：扫描代码块外的结构特征。
fn analyze_document_strategy(markdown: &str) -> &'static str {
    let lines: Vec<&str> = markdown.lines().collect();
    let mut in_fence = false;
    let mut md_headings = 0usize;
    let mut heuristic_signals = 0usize;

    for (idx, raw) in lines.iter().enumerate() {
        let trimmed = raw.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if raw.contains('\x0C') {
            heuristic_signals += 1;
            continue;
        }
        if parse_atx_heading(trimmed).is_some() {
            md_headings += 1;
            if md_headings >= 1 {
                return "heading";
            }
            continue;
        }
        if idx + 1 < lines.len() && parse_setext_heading(trimmed, lines[idx + 1].trim()).is_some() {
            return "heading";
        }
        if parse_heuristic_heading(trimmed).is_some() {
            heuristic_signals += 1;
        }
    }

    if heuristic_signals >= 2 {
        "heuristic"
    } else {
        "legacy"
    }
}

/// 将文档 Markdown 切分为可入库的 `KbChunkRecord` 列表（含 `parent` + `child` 或 `flat`）。
pub fn chunk_markdown(
    doc_id: &str,
    kb_id: &str,
    space_id: &str,
    markdown: &str,
    cfg: &KbBaseConfig,
    asset_captions: &HashMap<i32, String>,
    updated_by: &str,
) -> Vec<KbChunkRecord> {
    let mut clean_cfg = cfg.clone();
    clean_cfg.sanitize();
    let separators = clean_cfg.effective_separators();
    let strategy = resolve_effective_strategy(markdown, &clean_cfg.chunk_strategy);

    let sections = match strategy {
        "heading" => split_by_markdown_headings(markdown, clean_cfg.heading_max_level),
        "heuristic" => split_by_heuristic_structure(markdown),
        _ => split_legacy_pages(markdown),
    };
    if sections.is_empty() {
        return Vec::new();
    }

    let now = Utc::now();
    let mut out: Vec<KbChunkRecord> = Vec::new();
    let mut next_index: i32 = 1;

    if !clean_cfg.parent_child_enabled {
        // 扁平切分模式
        for sec in &sections {
            let pieces = split_text_window(
                &sec.text,
                sec.char_start,
                clean_cfg.chunk_size,
                clean_cfg.chunk_overlap,
                &separators,
            );
            for (piece, c_start, c_end) in pieces {
                if piece.trim().is_empty() {
                    continue;
                }
                let asset_ids = extract_asset_indices(&piece);
                let search_text =
                    build_search_text(&sec.heading_path, &piece, &asset_ids, asset_captions);
                out.push(KbChunkRecord {
                    id: Uuid::new_v4().to_string(),
                    doc_id: doc_id.to_string(),
                    kb_id: kb_id.to_string(),
                    space_id: space_id.to_string(),
                    parent_id: None,
                    chunk_kind: "flat".to_string(),
                    chunk_index: next_index,
                    heading_path: sec.heading_path.clone(),
                    page_no: sec.page_no,
                    char_start: c_start as i32,
                    char_end: c_end as i32,
                    token_count: estimate_token_count(&piece),
                    content: piece,
                    search_text,
                    asset_ids,
                    is_enabled: true,
                    embedding: None,
                    embedding_dim: 0,
                    version: 1,
                    updated_by: updated_by.to_string(),
                    created_at: now,
                    updated_at: now,
                });
                next_index += 1;
            }
        }
        return out;
    }

    // 父子分块模式：先切较大的父块（parent_chunk_size），再在每个父块内切较小的子块（chunk_size + overlap）
    for sec in &sections {
        let parent_pieces = split_text_window(
            &sec.text,
            sec.char_start,
            clean_cfg.parent_chunk_size,
            clean_cfg.chunk_overlap,
            &separators,
        );
        for (p_text, p_start, p_end) in parent_pieces {
            if p_text.trim().is_empty() {
                continue;
            }
            let parent_id = Uuid::new_v4().to_string();
            let p_assets = extract_asset_indices(&p_text);
            let p_search =
                build_search_text(&sec.heading_path, &p_text, &p_assets, asset_captions);
            out.push(KbChunkRecord {
                id: parent_id.clone(),
                doc_id: doc_id.to_string(),
                kb_id: kb_id.to_string(),
                space_id: space_id.to_string(),
                parent_id: None,
                chunk_kind: "parent".to_string(),
                chunk_index: next_index,
                heading_path: sec.heading_path.clone(),
                page_no: sec.page_no,
                char_start: p_start as i32,
                char_end: p_end as i32,
                token_count: estimate_token_count(&p_text),
                content: p_text.clone(),
                search_text: p_search,
                asset_ids: p_assets,
                is_enabled: true,
                embedding: None,
                embedding_dim: 0,
                version: 1,
                updated_by: updated_by.to_string(),
                created_at: now,
                updated_at: now,
            });
            next_index += 1;

            let child_pieces = split_text_window(
                &p_text,
                p_start,
                clean_cfg.chunk_size,
                clean_cfg.chunk_overlap,
                &separators,
            );
            for (c_text, c_start, c_end) in child_pieces {
                if c_text.trim().is_empty() {
                    continue;
                }
                let c_assets = extract_asset_indices(&c_text);
                let c_search =
                    build_search_text(&sec.heading_path, &c_text, &c_assets, asset_captions);
                out.push(KbChunkRecord {
                    id: Uuid::new_v4().to_string(),
                    doc_id: doc_id.to_string(),
                    kb_id: kb_id.to_string(),
                    space_id: space_id.to_string(),
                    parent_id: Some(parent_id.clone()),
                    chunk_kind: "child".to_string(),
                    chunk_index: next_index,
                    heading_path: sec.heading_path.clone(),
                    page_no: sec.page_no,
                    char_start: c_start as i32,
                    char_end: c_end as i32,
                    token_count: estimate_token_count(&c_text),
                    content: c_text,
                    search_text: c_search,
                    asset_ids: c_assets,
                    is_enabled: true,
                    embedding: None,
                    embedding_dim: 0,
                    version: 1,
                    updated_by: updated_by.to_string(),
                    created_at: now,
                    updated_at: now,
                });
                next_index += 1;
            }
        }
    }

    out
}

/// 组装用于向量化与 BM25 索引的 `search_text`（拼入标题面包屑 + 正文 + 关联图片 VLM 描述）。
pub fn build_search_text(
    heading_path: &str,
    content: &str,
    asset_ids: &[i32],
    asset_captions: &HashMap<i32, String>,
) -> String {
    let mut buf = String::new();
    if !heading_path.trim().is_empty() {
        buf.push_str(heading_path.trim());
        buf.push('\n');
    }
    buf.push_str(content.trim());
    for aid in asset_ids {
        if let Some(cap) = asset_captions.get(aid) {
            let trimmed = cap.trim();
            if !trimmed.is_empty() {
                buf.push_str(&format!("\n[图片 #{aid} 描述]: {trimmed}"));
            }
        }
    }
    buf
}

/// 从 Markdown 文本中提取引用的 `kb-asset://N` 资产编号。
pub fn extract_asset_indices(text: &str) -> Vec<i32> {
    static RE_ASSET: OnceLock<Regex> = OnceLock::new();
    let re = RE_ASSET.get_or_init(|| Regex::new(r"kb-asset://(\d+)").unwrap());
    let mut ids = Vec::new();
    for caps in re.captures_iter(text) {
        if let Ok(n) = caps[1].parse::<i32>() {
            if !ids.contains(&n) {
                ids.push(n);
            }
        }
    }
    ids
}

fn page_comment_re() -> &'static Regex {
    static RE_PAGE_COMMENT: OnceLock<Regex> = OnceLock::new();
    RE_PAGE_COMMENT.get_or_init(|| Regex::new(r"(?i)<!--\s*page[:\s]+(\d+)\s*-->").unwrap())
}

fn format_heading_path(stack: &[(usize, String)]) -> String {
    stack
        .iter()
        .map(|(_, title)| title.as_str())
        .collect::<Vec<_>>()
        .join(" > ")
}

/// 策略 1：`heading`（按 Markdown 标题分块，支持 ATX & Setext、`heading_max_level` 与空父标题归并）。
fn split_by_markdown_headings(markdown: &str, max_level: usize) -> Vec<SectionBlock> {
    let re_page = page_comment_re();
    let raw_lines: Vec<&str> = markdown.split_inclusive('\n').collect();

    let mut sections: Vec<SectionBlock> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut cur_buf = String::new();
    let mut cur_has_body = false;
    let mut cur_start: usize = 0;
    let mut cur_page: Option<i32> = None;
    let mut in_code_fence = false;
    let mut char_cursor: usize = 0;

    let flush = |sections: &mut Vec<SectionBlock>,
                 buf: &mut String,
                 has_body: &mut bool,
                 stack: &[(usize, String)],
                 page_no: Option<i32>,
                 start: usize,
                 end: usize| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            sections.push(SectionBlock {
                heading_path: format_heading_path(stack),
                page_no,
                text: trimmed.to_string(),
                char_start: start,
                _char_end: end,
            });
        }
        buf.clear();
        *has_body = false;
    };

    let mut i = 0usize;
    while i < raw_lines.len() {
        let raw_line = raw_lines[i];
        let line_chars = raw_line.chars().count();
        let trimmed = raw_line.trim();

        // 分页符 / 页码注释
        if raw_line.contains('\x0C') {
            flush(
                &mut sections,
                &mut cur_buf,
                &mut cur_has_body,
                &heading_stack,
                cur_page,
                cur_start,
                char_cursor,
            );
            cur_page = Some(cur_page.unwrap_or(1) + 1);
            cur_start = char_cursor;
            let cleaned = raw_line.replace('\x0C', "");
            if !cleaned.trim().is_empty() {
                cur_buf.push_str(&cleaned);
                cur_has_body = true;
            }
            char_cursor += line_chars;
            i += 1;
            continue;
        }
        if let Some(caps) = re_page.captures(trimmed) {
            if let Ok(p) = caps[1].parse::<i32>() {
                flush(
                    &mut sections,
                    &mut cur_buf,
                    &mut cur_has_body,
                    &heading_stack,
                    cur_page,
                    cur_start,
                    char_cursor,
                );
                cur_page = Some(p);
                cur_start = char_cursor + line_chars;
                char_cursor += line_chars;
                i += 1;
                continue;
            }
        }

        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_code_fence = !in_code_fence;
            if cur_buf.is_empty() {
                cur_start = char_cursor;
            }
            cur_buf.push_str(raw_line);
            cur_has_body = true;
            char_cursor += line_chars;
            i += 1;
            continue;
        }

        if !in_code_fence {
            // 优先匹配 ATX 标题（#..######），其次 Setext 标题（=== / ---）
            let mut heading_hit: Option<(usize, String, usize)> = None;
            if let Some((lvl, title)) = parse_atx_heading(trimmed) {
                heading_hit = Some((lvl, title, 1));
            } else if i + 1 < raw_lines.len() {
                let next_trimmed = raw_lines[i + 1].trim();
                if let Some((lvl, title)) = parse_setext_heading(trimmed, next_trimmed) {
                    heading_hit = Some((lvl, title, 2));
                }
            }

            if let Some((lvl, title, consumed_lines)) = heading_hit {
                let consumed_chars: usize = raw_lines[i..i + consumed_lines]
                    .iter()
                    .map(|l| l.chars().count())
                    .sum();
                let heading_text: String = raw_lines[i..i + consumed_lines].concat();

                if lvl <= max_level {
                    // 若当前缓冲仅有上级标题而尚无正文（例如 `# 第一章\n## 1.1 概述`），不产出空标题碎块，直接归并向下携带
                    let prev_top = heading_stack.last().map(|(l, _)| *l).unwrap_or(0);
                    let is_empty_parent_carry = !cur_has_body && !cur_buf.trim().is_empty() && lvl > prev_top;
                    if !is_empty_parent_carry {
                        flush(
                            &mut sections,
                            &mut cur_buf,
                            &mut cur_has_body,
                            &heading_stack,
                            cur_page,
                            cur_start,
                            char_cursor,
                        );
                        cur_start = char_cursor;
                    }
                    while let Some((top_lvl, _)) = heading_stack.last() {
                        if *top_lvl >= lvl {
                            heading_stack.pop();
                        } else {
                            break;
                        }
                    }
                    heading_stack.push((lvl, title));
                    cur_buf.push_str(&heading_text);
                } else {
                    // 超过 max_level 的深层子标题留在当前节正文中，防止过度切碎
                    if cur_buf.is_empty() {
                        cur_start = char_cursor;
                    }
                    cur_buf.push_str(&heading_text);
                    cur_has_body = true;
                }

                char_cursor += consumed_chars;
                i += consumed_lines;
                continue;
            }
        }

        if cur_buf.is_empty() {
            cur_start = char_cursor;
        }
        cur_buf.push_str(raw_line);
        if !trimmed.is_empty() {
            cur_has_body = true;
        }
        char_cursor += line_chars;
        i += 1;
    }

    flush(
        &mut sections,
        &mut cur_buf,
        &mut cur_has_body,
        &heading_stack,
        cur_page,
        cur_start,
        char_cursor,
    );
    sections
}

/// 策略 2：`heuristic`（结构感知分块：识别分页符、Markdown 标题、中文编号章节、数字编号大纲与全大写标题）。
fn split_by_heuristic_structure(markdown: &str) -> Vec<SectionBlock> {
    let re_page = page_comment_re();
    let mut sections: Vec<SectionBlock> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut cur_buf = String::new();
    let mut cur_has_body = false;
    let mut cur_start: usize = 0;
    let mut cur_page: Option<i32> = None;
    let mut in_code_fence = false;
    let mut char_cursor: usize = 0;

    let flush = |sections: &mut Vec<SectionBlock>,
                 buf: &mut String,
                 has_body: &mut bool,
                 stack: &[(usize, String)],
                 page_no: Option<i32>,
                 start: usize,
                 end: usize| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            sections.push(SectionBlock {
                heading_path: format_heading_path(stack),
                page_no,
                text: trimmed.to_string(),
                char_start: start,
                _char_end: end,
            });
        }
        buf.clear();
        *has_body = false;
    };

    for raw_line in markdown.split_inclusive('\n') {
        let line_chars = raw_line.chars().count();
        let trimmed = raw_line.trim();

        if raw_line.contains('\x0C') {
            flush(
                &mut sections,
                &mut cur_buf,
                &mut cur_has_body,
                &heading_stack,
                cur_page,
                cur_start,
                char_cursor,
            );
            cur_page = Some(cur_page.unwrap_or(1) + 1);
            cur_start = char_cursor;
            let cleaned = raw_line.replace('\x0C', "");
            if !cleaned.trim().is_empty() {
                cur_buf.push_str(&cleaned);
                cur_has_body = true;
            }
            char_cursor += line_chars;
            continue;
        }
        if let Some(caps) = re_page.captures(trimmed) {
            if let Ok(p) = caps[1].parse::<i32>() {
                flush(
                    &mut sections,
                    &mut cur_buf,
                    &mut cur_has_body,
                    &heading_stack,
                    cur_page,
                    cur_start,
                    char_cursor,
                );
                cur_page = Some(p);
                cur_start = char_cursor + line_chars;
                char_cursor += line_chars;
                continue;
            }
        }

        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_code_fence = !in_code_fence;
            if cur_buf.is_empty() {
                cur_start = char_cursor;
            }
            cur_buf.push_str(raw_line);
            cur_has_body = true;
            char_cursor += line_chars;
            continue;
        }

        if !in_code_fence {
            if let Some((lvl, title)) =
                parse_atx_heading(trimmed).or_else(|| parse_heuristic_heading(trimmed))
            {
                let prev_top = heading_stack.last().map(|(l, _)| *l).unwrap_or(0);
                let is_empty_parent_carry = !cur_has_body && !cur_buf.trim().is_empty() && lvl > prev_top;
                if !is_empty_parent_carry {
                    flush(
                        &mut sections,
                        &mut cur_buf,
                        &mut cur_has_body,
                        &heading_stack,
                        cur_page,
                        cur_start,
                        char_cursor,
                    );
                    cur_start = char_cursor;
                }
                while let Some((top_lvl, _)) = heading_stack.last() {
                    if *top_lvl >= lvl {
                        heading_stack.pop();
                    } else {
                        break;
                    }
                }
                heading_stack.push((lvl, title));
                cur_buf.push_str(raw_line);
                char_cursor += line_chars;
                continue;
            }
        }

        if cur_buf.is_empty() {
            cur_start = char_cursor;
        }
        cur_buf.push_str(raw_line);
        if !trimmed.is_empty() {
            cur_has_body = true;
        }
        char_cursor += line_chars;
    }

    flush(
        &mut sections,
        &mut cur_buf,
        &mut cur_has_body,
        &heading_stack,
        cur_page,
        cur_start,
        char_cursor,
    );
    sections
}

/// 策略 3：`legacy`（按长度切分：忽略标题结构，仅保留分页符边界后按长度和分隔符连续切分）。
fn split_legacy_pages(markdown: &str) -> Vec<SectionBlock> {
    let re_page = page_comment_re();
    let mut sections: Vec<SectionBlock> = Vec::new();
    let mut cur_buf = String::new();
    let mut cur_start: usize = 0;
    let mut cur_page: Option<i32> = None;
    let mut char_cursor: usize = 0;

    let flush = |sections: &mut Vec<SectionBlock>,
                 buf: &mut String,
                 page_no: Option<i32>,
                 start: usize,
                 end: usize| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            sections.push(SectionBlock {
                heading_path: String::new(),
                page_no,
                text: trimmed.to_string(),
                char_start: start,
                _char_end: end,
            });
        }
        buf.clear();
    };

    for raw_line in markdown.split_inclusive('\n') {
        let line_chars = raw_line.chars().count();
        let trimmed = raw_line.trim();
        if raw_line.contains('\x0C') {
            flush(&mut sections, &mut cur_buf, cur_page, cur_start, char_cursor);
            cur_page = Some(cur_page.unwrap_or(1) + 1);
            cur_start = char_cursor;
            let cleaned = raw_line.replace('\x0C', "");
            if !cleaned.trim().is_empty() {
                cur_buf.push_str(&cleaned);
            }
            char_cursor += line_chars;
            continue;
        }
        if let Some(caps) = re_page.captures(trimmed) {
            if let Ok(p) = caps[1].parse::<i32>() {
                flush(&mut sections, &mut cur_buf, cur_page, cur_start, char_cursor);
                cur_page = Some(p);
                cur_start = char_cursor + line_chars;
                char_cursor += line_chars;
                continue;
            }
        }
        if cur_buf.is_empty() {
            cur_start = char_cursor;
        }
        cur_buf.push_str(raw_line);
        char_cursor += line_chars;
    }

    flush(&mut sections, &mut cur_buf, cur_page, cur_start, char_cursor);
    sections
}

fn parse_atx_heading(trimmed: &str) -> Option<(usize, String)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        return None;
    }
    Some((hashes, title.to_string()))
}

fn parse_setext_heading(title_line: &str, underline: &str) -> Option<(usize, String)> {
    if title_line.is_empty()
        || title_line.len() > 160
        || title_line.starts_with('#')
        || title_line.starts_with('-')
        || title_line.starts_with('*')
        || title_line.starts_with('>')
        || title_line.starts_with('|')
    {
        return None;
    }
    if underline.len() >= 3 && underline.bytes().all(|b| b == b'=') {
        return Some((1, title_line.to_string()));
    }
    if underline.len() >= 3 && underline.bytes().all(|b| b == b'-') {
        return Some((2, title_line.to_string()));
    }
    None
}

/// 启发式章节标题识别（用于无 Markdown `#` 标记的 PDF/Word/技术规范）。
fn parse_heuristic_heading(trimmed: &str) -> Option<(usize, String)> {
    let char_len = trimmed.chars().count();
    if char_len < 2 || char_len > 80 {
        return None;
    }
    // 排除明显是普通句子（以句号/问号/逗号/分号结尾）或表格/列表
    if trimmed.ends_with(['。', '，', '；', ',', ';', '.', '?', '？'])
        || trimmed.starts_with(['|', '-', '*', '>'])
    {
        return None;
    }

    static RE_CN_CHAPTER: OnceLock<Regex> = OnceLock::new();
    let re_cn_chap = RE_CN_CHAPTER
        .get_or_init(|| Regex::new(r"^第[一二三四五六七八九十百千万0-9]+[篇部章]").unwrap());
    if re_cn_chap.is_match(trimmed) {
        return Some((1, trimmed.to_string()));
    }

    static RE_CN_SECTION: OnceLock<Regex> = OnceLock::new();
    let re_cn_sec = RE_CN_SECTION
        .get_or_init(|| Regex::new(r"^第[一二三四五六七八九十百千万0-9]+[节条]").unwrap());
    if re_cn_sec.is_match(trimmed) {
        return Some((2, trimmed.to_string()));
    }

    static RE_CN_ENUM: OnceLock<Regex> = OnceLock::new();
    let re_cn_enum = RE_CN_ENUM.get_or_init(|| Regex::new(r"^[一二三四五六七八九十]+、\S+").unwrap());
    if re_cn_enum.is_match(trimmed) {
        return Some((2, trimmed.to_string()));
    }

    // 数字多级大纲：`1. 概述` / `1.2 架构设计` / `1.2.3 接口规范`
    static RE_NUM_OUTLINE: OnceLock<Regex> = OnceLock::new();
    let re_num =
        RE_NUM_OUTLINE.get_or_init(|| Regex::new(r"^(\d+(?:\.\d+){0,3})[\.、\s]\s*\S+").unwrap());
    if let Some(caps) = re_num.captures(trimmed) {
        let num_part = &caps[1];
        let depth = num_part.split('.').count().clamp(1, 4);
        // 避免误判日期（如 2026.12.19）或纯数字金额
        if let Some(first) = num_part.split('.').next().and_then(|s| s.parse::<u32>().ok()) {
            if first <= 99 {
                return Some((depth, trimmed.to_string()));
            }
        }
    }

    // 全大写英文标题行（如 `SYSTEM ARCHITECTURE`）
    let ascii_letters: usize = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).count();
    let all_upper = ascii_letters >= 4
        && trimmed
            .chars()
            .all(|c| !c.is_ascii_lowercase() && (c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_' | '&' | '/')));
    if all_upper {
        return Some((2, trimmed.to_string()));
    }

    None
}

/// 在单节文本中按自定义分隔符优先级执行滑动窗口切分（按 Unicode 字符数计量，绝不切碎多字节中文）。
fn split_text_window(
    text: &str,
    base_char_offset: usize,
    max_chars: usize,
    overlap_chars: usize,
    separators: &[String],
) -> Vec<(String, usize, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    if total == 0 {
        return Vec::new();
    }
    if total <= max_chars {
        return vec![(
            text.trim().to_string(),
            base_char_offset,
            base_char_offset + total,
        )];
    }

    let sep_chars: Vec<Vec<char>> = separators
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().collect())
        .collect();

    let mut out = Vec::new();
    let mut start = 0usize;
    while start < total {
        let hard_end = (start + max_chars).min(total);
        let mut end = hard_end;
        if hard_end < total {
            let min_break = start + (max_chars / 2);
            end = find_separator_break(&chars, min_break, hard_end, &sep_chars).unwrap_or(hard_end);
        }
        let slice: String = chars[start..end].iter().collect();
        let trimmed = slice.trim();
        if !trimmed.is_empty() {
            out.push((
                trimmed.to_string(),
                base_char_offset + start,
                base_char_offset + end,
            ));
        }
        if end >= total {
            break;
        }
        let next_start = end.saturating_sub(overlap_chars);
        start = if next_start <= start { end } else { next_start };
    }
    out
}

fn find_separator_break(
    chars: &[char],
    min_idx: usize,
    max_idx: usize,
    separators: &[Vec<char>],
) -> Option<usize> {
    for sep in separators {
        let slen = sep.len();
        if slen == 0 || max_idx < min_idx + slen {
            continue;
        }
        for i in (min_idx..=(max_idx - slen)).rev() {
            if &chars[i..i + slen] == sep.as_slice() {
                return Some(i + slen);
            }
        }
    }
    // 兜底空白符
    for i in (min_idx..max_idx).rev() {
        if chars[i].is_whitespace() {
            return Some(i + 1);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_md() -> &'static str {
        "# 第一章 系统架构\n## 1.1 接入层\n接入层负责统一鉴权与反向代理。\n### 1.1.1 网关限流\n网关支持令牌桶限流。\n## 1.2 检索引擎\n检索引擎融合向量与 BM25。\n"
    }

    #[test]
    fn heading_strategy_splits_by_level_and_merges_empty_parent() {
        let cfg = KbBaseConfig {
            chunk_strategy: "heading".to_string(),
            heading_max_level: 2,
            parent_child_enabled: false,
            chunk_size: 800,
            chunk_overlap: 80,
            ..KbBaseConfig::default()
        };
        let chunks = chunk_markdown("d1", "k1", "s1", sample_md(), &cfg, &HashMap::new(), "admin");
        // `# 第一章` 无正文直接归并到 `## 1.1 接入层`，`### 1.1.1` > max_level=2 保留在 1.1 节内
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].heading_path, "第一章 系统架构 > 1.1 接入层");
        assert!(chunks[0].content.contains("1.1.1 网关限流"));
        assert_eq!(chunks[1].heading_path, "第一章 系统架构 > 1.2 检索引擎");
    }

    #[test]
    fn heading_strategy_full_depth_splits_all_headings() {
        let cfg = KbBaseConfig {
            chunk_strategy: "heading".to_string(),
            heading_max_level: 6,
            parent_child_enabled: false,
            chunk_size: 800,
            chunk_overlap: 80,
            ..KbBaseConfig::default()
        };
        let chunks = chunk_markdown("d1", "k1", "s1", sample_md(), &cfg, &HashMap::new(), "admin");
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].heading_path, "第一章 系统架构 > 1.1 接入层");
        assert_eq!(chunks[1].heading_path, "第一章 系统架构 > 1.1 接入层 > 1.1.1 网关限流");
        assert_eq!(chunks[2].heading_path, "第一章 系统架构 > 1.2 检索引擎");
    }

    #[test]
    fn legacy_strategy_ignores_headings_and_packs_by_size() {
        let cfg = KbBaseConfig {
            chunk_strategy: "legacy".to_string(),
            parent_child_enabled: false,
            chunk_size: 800,
            chunk_overlap: 0,
            ..KbBaseConfig::default()
        };
        let chunks = chunk_markdown("d1", "k1", "s1", sample_md(), &cfg, &HashMap::new(), "admin");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].heading_path, "");
    }

    #[test]
    fn auto_and_heuristic_detect_numbered_non_markdown_headings() {
        let plain = "第一章 总则\n本规范适用于全部测试环境。\n1.1 权限原则\n默认最小权限。\n1.2 审计原则\n全程留痕。\n";
        assert_eq!(resolve_effective_strategy(plain, "auto"), "heuristic");
        assert_eq!(resolve_effective_strategy(sample_md(), "auto"), "heading");
        assert_eq!(resolve_effective_strategy("纯普通段落，没有任何标题结构。", "auto"), "legacy");

        let cfg = KbBaseConfig {
            chunk_strategy: "auto".to_string(),
            parent_child_enabled: false,
            chunk_size: 800,
            chunk_overlap: 0,
            ..KbBaseConfig::default()
        };
        let chunks = chunk_markdown("d1", "k1", "s1", plain, &cfg, &HashMap::new(), "admin");
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].heading_path, "第一章 总则");
        assert_eq!(chunks[1].heading_path, "第一章 总则 > 1.1 权限原则");
        assert_eq!(chunks[2].heading_path, "第一章 总则 > 1.2 审计原则");
    }
}
