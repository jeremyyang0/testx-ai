-- 提高默认 Agent 单轮最大工具调用次数（500）与单次工具调用超时上限（3600s）

ALTER TABLE ai.workspace_agents
    ALTER COLUMN max_tool_turns SET DEFAULT 500,
    ALTER COLUMN tool_timeout_secs SET DEFAULT 3600;

CREATE TABLE IF NOT EXISTS ai.applied_migrations (
    name        VARCHAR(120) PRIMARY KEY,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM ai.applied_migrations WHERE name = '0006_raise_agent_tool_limits'
    ) THEN
        UPDATE ai.workspace_agents
        SET max_tool_turns = GREATEST(max_tool_turns, 500),
            tool_timeout_secs = GREATEST(tool_timeout_secs, 3600),
            updated_at = NOW()
        WHERE key = 'default';

        INSERT INTO ai.applied_migrations (name)
        VALUES ('0006_raise_agent_tool_limits')
        ON CONFLICT (name) DO NOTHING;
    END IF;
END
$$;
