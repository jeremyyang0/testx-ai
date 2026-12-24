-- AI 对话公开免鉴权分享链接支持（按会话显式生成可撤销的随机 share_token）
ALTER TABLE ai.sessions
    ADD COLUMN IF NOT EXISTS share_token VARCHAR(64),
    ADD COLUMN IF NOT EXISTS shared_at TIMESTAMPTZ;

CREATE UNIQUE INDEX IF NOT EXISTS idx_ai_sessions_share_token
    ON ai.sessions (share_token)
    WHERE share_token IS NOT NULL AND share_token <> '';
