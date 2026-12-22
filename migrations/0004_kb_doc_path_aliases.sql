-- 为知识库文档增加路径别名列表，支持重复内容多路径上传时保留 Markdown 相对链接解析目标
ALTER TABLE ai.kb_documents
    ADD COLUMN IF NOT EXISTS path_aliases JSONB NOT NULL DEFAULT '[]'::jsonb;
