//! 进程内 Rust Tantivy + jieba-rs 中文 BM25 检索引擎（与 ParadeDB 同内核，零外部服务依赖）：
//! - 自定义 `JiebaTokenizer`：对中文采用 `jieba-rs` 搜索模式细粒度分词，同时完整保留英文标识符、错误码与下划线/连字符子词；
//! - 支持持久化目录 `/data/kb_tantivy` 与内存索引（单元测试）；
//! - 启动时若索引为空，自动从 PostgreSQL `ai.kb_chunks` 自愈全量重建。

use jieba_rs::{Jieba, TokenizeMode};
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions, Value as TantivyValue, STORED,
    STRING,
};
use tantivy::tokenizer::{Token, TokenStream, Tokenizer};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

use crate::knowledge::domain::KbChunkRecord;

const JIEBA_TOKENIZER_NAME: &str = "kb_jieba";

fn shared_jieba() -> &'static Jieba {
    static JIEBA: OnceLock<Jieba> = OnceLock::new();
    JIEBA.get_or_init(Jieba::new)
}

#[derive(Clone, Default)]
pub struct JiebaTokenizer;

pub struct JiebaTokenStream {
    tokens: Vec<Token>,
    index: usize,
}

impl TokenStream for JiebaTokenStream {
    fn advance(&mut self) -> bool {
        if self.index < self.tokens.len() {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn token(&self) -> &Token {
        &self.tokens[self.index - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.tokens[self.index - 1]
    }
}

impl Tokenizer for JiebaTokenizer {
    type TokenStream<'a> = JiebaTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let tokens = tokenize_for_bm25(text);
        JiebaTokenStream { tokens, index: 0 }
    }
}

/// 混合中英文分词：
/// - 中文走 `jieba-rs` `TokenizeMode::Search`；
/// - 英文/数字/下划线复合标识符（如 `ERR_TIMEOUT_504`、`TESTX_HEARTBEAT_TIMEOUT_SECS`）自动保留完整小写词条及子词条；
/// - 严格过滤纯符号/纯下划线噪声词条。
pub fn tokenize_for_bm25(text: &str) -> Vec<Token> {
    if text.is_empty() {
        return Vec::new();
    }
    let char_to_byte: Vec<usize> = text
        .char_indices()
        .map(|(b, _)| b)
        .chain(std::iter::once(text.len()))
        .collect();

    let raw = shared_jieba().tokenize(text, TokenizeMode::Search, true);
    let mut out: Vec<Token> = Vec::with_capacity(raw.len());
    let mut pos: usize = 0;

    for jt in raw {
        let word = jt.word.trim();
        if word.is_empty() || word.chars().all(|c| !c.is_alphanumeric()) {
            continue;
        }
        let lower = word.to_lowercase();
        let b_from = char_to_byte.get(jt.start).copied().unwrap_or(0);
        let b_to = char_to_byte.get(jt.end).copied().unwrap_or(text.len());

        out.push(Token {
            offset_from: b_from,
            offset_to: b_to,
            position: pos,
            text: lower.clone(),
            position_length: 1,
        });

        if lower.contains('_') || lower.contains('-') || lower.contains('.') {
            for sub in lower.split(['_', '-', '.']) {
                if sub.len() >= 2 && sub != lower && sub.chars().any(|c| c.is_alphanumeric()) {
                    out.push(Token {
                        offset_from: b_from,
                        offset_to: b_to,
                        position: pos,
                        text: sub.to_string(),
                        position_length: 1,
                    });
                }
            }
        }
        pos += 1;
    }

    // 补充提取完整复合 ASCII 标识符（例如 ERR_TIMEOUT_504 / v1.2.0），防 jieba 切开下划线后丢失精确错误码匹配
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() {
            let start = i;
            let mut has_sep = false;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-' | b'.'))
            {
                if matches!(bytes[i], b'_' | b'-' | b'.') {
                    has_sep = true;
                }
                i += 1;
            }
            let mut end = i;
            while end > start && !bytes[end - 1].is_ascii_alphanumeric() {
                end -= 1;
            }
            if has_sep && end > start + 2 {
                let ident = text[start..end].to_ascii_lowercase();
                if !out.iter().any(|t| t.text == ident) {
                    out.push(Token {
                        offset_from: start,
                        offset_to: end,
                        position: pos,
                        text: ident,
                        position_length: 1,
                    });
                    pos += 1;
                }
            }
        } else {
            i += 1;
        }
    }

    out
}

#[derive(Debug, Clone)]
pub struct Bm25Hit {
    pub chunk_id: String,
    pub doc_id: String,
    pub kb_id: String,
    pub score: f64,
}

pub struct TantivyBm25Index {
    index: Index,
    reader: IndexReader,
    writer: Mutex<IndexWriter>,
    f_chunk_id: Field,
    f_doc_id: Field,
    f_kb_id: Field,
    f_space_id: Field,
    f_heading: Field,
    f_content: Field,
}

impl TantivyBm25Index {
    fn build_schema() -> (Schema, Field, Field, Field, Field, Field, Field) {
        let mut sb = Schema::builder();
        let f_chunk_id = sb.add_text_field("chunk_id", STRING | STORED);
        let f_doc_id = sb.add_text_field("doc_id", STRING | STORED);
        let f_kb_id = sb.add_text_field("kb_id", STRING | STORED);
        let f_space_id = sb.add_text_field("space_id", STRING);

        let text_indexing = TextFieldIndexing::default()
            .set_tokenizer(JIEBA_TOKENIZER_NAME)
            .set_index_option(IndexRecordOption::WithFreqsAndPositions);
        let text_opts = TextOptions::default().set_indexing_options(text_indexing);

        let f_heading = sb.add_text_field("heading", text_opts.clone());
        let f_content = sb.add_text_field("content", text_opts);
        (
            sb.build(),
            f_chunk_id,
            f_doc_id,
            f_kb_id,
            f_space_id,
            f_heading,
            f_content,
        )
    }

    /// 打开或初始化持久化目录索引（若索引损坏或 Schema 变更自动清空重建）。
    pub fn open_or_create(dir: impl AsRef<Path>) -> Result<Self, String> {
        let path = dir.as_ref();
        std::fs::create_dir_all(path).map_err(|e| format!("创建 Tantivy 索引目录失败: {e}"))?;
        let (schema, f_chunk_id, f_doc_id, f_kb_id, f_space_id, f_heading, f_content) =
            Self::build_schema();

        let index = match Index::open_in_dir(path) {
            Ok(idx) if idx.schema() == schema => idx,
            Ok(_) => {
                // Schema 升级：安全重建目录
                let _ = std::fs::remove_dir_all(path);
                std::fs::create_dir_all(path)
                    .map_err(|e| format!("重建 Tantivy 索引目录失败: {e}"))?;
                Index::create_in_dir(path, schema)
                    .map_err(|e| format!("创建 Tantivy 索引失败: {e}"))?
            }
            Err(_) => Index::create_in_dir(path, schema)
                .map_err(|e| format!("初始化 Tantivy 索引失败: {e}"))?,
        };
        Self::finish_init(
            index, f_chunk_id, f_doc_id, f_kb_id, f_space_id, f_heading, f_content,
        )
    }

    /// 内存索引（用于单元测试或临时运行）。
    pub fn open_in_ram() -> Result<Self, String> {
        let (schema, f_chunk_id, f_doc_id, f_kb_id, f_space_id, f_heading, f_content) =
            Self::build_schema();
        let index = Index::create_in_ram(schema);
        Self::finish_init(
            index, f_chunk_id, f_doc_id, f_kb_id, f_space_id, f_heading, f_content,
        )
    }

    fn finish_init(
        index: Index,
        f_chunk_id: Field,
        f_doc_id: Field,
        f_kb_id: Field,
        f_space_id: Field,
        f_heading: Field,
        f_content: Field,
    ) -> Result<Self, String> {
        index
            .tokenizers()
            .register(JIEBA_TOKENIZER_NAME, JiebaTokenizer);
        let writer = index
            .writer(32 * 1024 * 1024)
            .map_err(|e| format!("打开 Tantivy IndexWriter 失败: {e}"))?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(|e| format!("打开 Tantivy IndexReader 失败: {e}"))?;
        Ok(Self {
            index,
            reader,
            writer: Mutex::new(writer),
            f_chunk_id,
            f_doc_id,
            f_kb_id,
            f_space_id,
            f_heading,
            f_content,
        })
    }

    pub fn num_docs(&self) -> u64 {
        let _ = self.reader.reload();
        self.reader.searcher().num_docs()
    }

    /// 全量重建 BM25 索引（启动自愈或管理触发）。
    pub fn rebuild_all(&self, chunks: &[KbChunkRecord]) -> Result<usize, String> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| "Tantivy writer lock poisoned".to_string())?;
        w.delete_all_documents()
            .map_err(|e| format!("清空 Tantivy 索引失败: {e}"))?;
        let mut count = 0usize;
        for c in chunks {
            if !c.is_enabled || c.chunk_kind == "parent" {
                continue;
            }
            let body = if c.search_text.is_empty() {
                c.content.as_str()
            } else {
                c.search_text.as_str()
            };
            w.add_document(doc!(
                self.f_chunk_id => c.id.as_str(),
                self.f_doc_id => c.doc_id.as_str(),
                self.f_kb_id => c.kb_id.as_str(),
                self.f_space_id => c.space_id.as_str(),
                self.f_heading => c.heading_path.as_str(),
                self.f_content => body,
            ))
            .map_err(|e| format!("写入 Tantivy 文档失败: {e}"))?;
            count += 1;
        }
        w.commit()
            .map_err(|e| format!("提交 Tantivy 索引失败: {e}"))?;
        drop(w);
        let _ = self.reader.reload();
        Ok(count)
    }

    /// 原子替换单个文档的所有可检索分块。
    pub fn replace_doc_chunks(
        &self,
        doc_id: &str,
        chunks: &[KbChunkRecord],
    ) -> Result<(), String> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| "Tantivy writer lock poisoned".to_string())?;
        w.delete_term(Term::from_field_text(self.f_doc_id, doc_id));
        for c in chunks {
            if !c.is_enabled || c.chunk_kind == "parent" {
                continue;
            }
            let body = if c.search_text.is_empty() {
                c.content.as_str()
            } else {
                c.search_text.as_str()
            };
            w.add_document(doc!(
                self.f_chunk_id => c.id.as_str(),
                self.f_doc_id => c.doc_id.as_str(),
                self.f_kb_id => c.kb_id.as_str(),
                self.f_space_id => c.space_id.as_str(),
                self.f_heading => c.heading_path.as_str(),
                self.f_content => body,
            ))
            .map_err(|e| format!("写入 Tantivy 文档失败: {e}"))?;
        }
        w.commit()
            .map_err(|e| format!("提交 Tantivy 索引失败: {e}"))?;
        drop(w);
        let _ = self.reader.reload();
        Ok(())
    }

    /// 更新单个分块（在线编辑/停用/启用后即时同步）。
    pub fn upsert_single_chunk(&self, c: &KbChunkRecord) -> Result<(), String> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| "Tantivy writer lock poisoned".to_string())?;
        w.delete_term(Term::from_field_text(self.f_chunk_id, &c.id));
        if c.is_enabled && c.chunk_kind != "parent" {
            let body = if c.search_text.is_empty() {
                c.content.as_str()
            } else {
                c.search_text.as_str()
            };
            w.add_document(doc!(
                self.f_chunk_id => c.id.as_str(),
                self.f_doc_id => c.doc_id.as_str(),
                self.f_kb_id => c.kb_id.as_str(),
                self.f_space_id => c.space_id.as_str(),
                self.f_heading => c.heading_path.as_str(),
                self.f_content => body,
            ))
            .map_err(|e| format!("更新 Tantivy 单分块失败: {e}"))?;
        }
        w.commit()
            .map_err(|e| format!("提交 Tantivy 索引失败: {e}"))?;
        drop(w);
        let _ = self.reader.reload();
        Ok(())
    }

    pub fn delete_doc(&self, doc_id: &str) -> Result<(), String> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| "Tantivy writer lock poisoned".to_string())?;
        w.delete_term(Term::from_field_text(self.f_doc_id, doc_id));
        w.commit()
            .map_err(|e| format!("提交 Tantivy 删除失败: {e}"))?;
        drop(w);
        let _ = self.reader.reload();
        Ok(())
    }

    pub fn delete_kb(&self, kb_id: &str) -> Result<(), String> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| "Tantivy writer lock poisoned".to_string())?;
        w.delete_term(Term::from_field_text(self.f_kb_id, kb_id));
        w.commit()
            .map_err(|e| format!("提交 Tantivy 删除知识库失败: {e}"))?;
        drop(w);
        let _ = self.reader.reload();
        Ok(())
    }

    pub fn delete_space(&self, space_id: &str) -> Result<(), String> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| "Tantivy writer lock poisoned".to_string())?;
        w.delete_term(Term::from_field_text(self.f_space_id, space_id));
        w.commit()
            .map_err(|e| format!("提交 Tantivy 删除空间失败: {e}"))?;
        drop(w);
        let _ = self.reader.reload();
        Ok(())
    }

    /// 执行受 `kb_ids`（及可选 `doc_ids`）严格隔离的 BM25 关键词检索。
    pub fn search(
        &self,
        query_text: &str,
        kb_ids: &[String],
        doc_ids: &[String],
        top_k: usize,
    ) -> Result<Vec<Bm25Hit>, String> {
        if kb_ids.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let tokens = tokenize_for_bm25(query_text);
        let unique_terms: Vec<String> = {
            let mut seen = HashSet::new();
            tokens
                .into_iter()
                .filter_map(|t| {
                    if seen.insert(t.text.clone()) {
                        Some(t.text)
                    } else {
                        None
                    }
                })
                .collect()
        };
        if unique_terms.is_empty() {
            return Ok(Vec::new());
        }

        // 1. 文本匹配子句（OR 连接 content 与 heading 词条）
        let mut text_clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        for term_str in &unique_terms {
            text_clauses.push((
                Occur::Should,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.f_content, term_str),
                    IndexRecordOption::WithFreqs,
                )),
            ));
            text_clauses.push((
                Occur::Should,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.f_heading, term_str),
                    IndexRecordOption::WithFreqs,
                )),
            ));
        }
        let text_query = BooleanQuery::new(text_clauses);

        // 2. 强制 KB 范围过滤
        let kb_clauses: Vec<(Occur, Box<dyn Query>)> = kb_ids
            .iter()
            .map(|kid| {
                (
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(self.f_kb_id, kid),
                        IndexRecordOption::Basic,
                    )) as Box<dyn Query>,
                )
            })
            .collect();
        let kb_filter = BooleanQuery::new(kb_clauses);

        let mut root_clauses: Vec<(Occur, Box<dyn Query>)> = vec![
            (Occur::Must, Box::new(text_query)),
            (Occur::Must, Box::new(kb_filter)),
        ];

        if !doc_ids.is_empty() {
            let doc_clauses: Vec<(Occur, Box<dyn Query>)> = doc_ids
                .iter()
                .map(|did| {
                    (
                        Occur::Should,
                        Box::new(TermQuery::new(
                            Term::from_field_text(self.f_doc_id, did),
                            IndexRecordOption::Basic,
                        )) as Box<dyn Query>,
                    )
                })
                .collect();
            root_clauses.push((Occur::Must, Box::new(BooleanQuery::new(doc_clauses))));
        }

        let final_query = BooleanQuery::new(root_clauses);
        let searcher = self.reader.searcher();
        let top_docs = searcher
            .search(&final_query, &TopDocs::with_limit(top_k))
            .map_err(|e| format!("执行 BM25 检索失败: {e}"))?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            let Ok(retrieved) = searcher.doc::<TantivyDocument>(addr) else {
                continue;
            };
            let chunk_id = retrieved
                .get_first(self.f_chunk_id)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let doc_id = retrieved
                .get_first(self.f_doc_id)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let kb_id = retrieved
                .get_first(self.f_kb_id)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if !chunk_id.is_empty() {
                hits.push(Bm25Hit {
                    chunk_id,
                    doc_id,
                    kb_id,
                    score: score as f64,
                });
            }
        }
        Ok(hits)
    }

    pub fn schema_field_count(&self) -> usize {
        self.index.schema().fields().count()
    }
}
