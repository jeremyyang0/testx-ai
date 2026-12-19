-- Per-model configurable thinking levels + Agent permission mode (request_review / bypass)

ALTER TABLE ai.models
    ADD COLUMN IF NOT EXISTS thinking_levels JSONB NOT NULL DEFAULT '["off","low","medium","high"]'::jsonb;

ALTER TABLE ai.models
    ADD COLUMN IF NOT EXISTS default_thinking_level TEXT NOT NULL DEFAULT 'medium';

ALTER TABLE ai.workspace_agents
    ADD COLUMN IF NOT EXISTS default_permission_mode TEXT NOT NULL DEFAULT 'request_review';

ALTER TABLE ai.sessions
    ADD COLUMN IF NOT EXISTS permission_mode TEXT NOT NULL DEFAULT 'request_review';
