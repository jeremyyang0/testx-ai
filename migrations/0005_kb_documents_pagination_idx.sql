-- 知识库文档分页排序与状态统计索引
CREATE INDEX IF NOT EXISTS idx_ai_kb_documents_kb_path
    ON ai.kb_documents (kb_id, relative_path ASC, created_at DESC, id ASC);

CREATE INDEX IF NOT EXISTS idx_ai_kb_documents_kb_status
    ON ai.kb_documents (kb_id, parse_status);
