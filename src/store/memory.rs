use async_trait::async_trait;
use chrono::{DateTime, Duration, Utc};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::RwLock;
use uuid::Uuid;

use crate::domain::*;
use crate::store::{AiStore, StoreError, StoreResult};

#[derive(Default)]
struct Inner {
    models: HashMap<String, AiModelRecord>,
    agent_cfg: Option<WorkspaceAgentConfig>,
    projects: HashMap<String, WorkspaceProject>,
    sessions: HashMap<String, AiSessionRecord>,
    mutations: HashMap<String, Vec<(i64, Value)>>,
    global_skills: HashMap<String, SkillRecord>,
    user_skills: HashMap<String, SkillRecord>,
    global_mcp: HashMap<String, McpServerRecord>,
    user_mcp: HashMap<String, McpServerRecord>,
    user_prefs: HashMap<String, UserWorkspacePrefs>,
    attachments: HashMap<String, AttachmentRecord>,
    usage: Vec<UsageLedgerEntry>,
    next_usage_id: i64,
}

#[derive(Default)]
pub struct MemoryAiStore {
    inner: RwLock<Inner>,
}

impl MemoryAiStore {
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl AiStore for MemoryAiStore {
    async fn list_models(&self) -> StoreResult<Vec<AiModelRecord>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g.models.values().cloned().collect();
        out.sort_by(|a, b| b.is_default.cmp(&a.is_default).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
    }

    async fn get_model(&self, id: &str) -> StoreResult<AiModelRecord> {
        self.inner
            .read()
            .unwrap()
            .models
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn get_model_by_name(&self, name: &str) -> StoreResult<AiModelRecord> {
        let needle = name.trim();
        self.inner
            .read()
            .unwrap()
            .models
            .values()
            .find(|m| m.name.eq_ignore_ascii_case(needle) || m.id == needle)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn upsert_model(&self, mut model: AiModelRecord) -> StoreResult<AiModelRecord> {
        let mut g = self.inner.write().unwrap();
        if model.id.is_empty() {
            model.id = Uuid::new_v4().to_string();
        }
        if g.models
            .values()
            .any(|m| m.id != model.id && m.name.eq_ignore_ascii_case(&model.name))
        {
            return Err(StoreError::Conflict(format!("模型名称已存在: {}", model.name)));
        }
        if model.is_default {
            for existing in g.models.values_mut() {
                if existing.model_type == model.model_type && existing.id != model.id {
                    existing.is_default = false;
                }
            }
        }
        let now = Utc::now();
        if model.created_at.timestamp() == 0 {
            model.created_at = now;
        }
        model.updated_at = now;
        g.models.insert(model.id.clone(), model.clone());
        Ok(model)
    }

    async fn delete_model(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.models.remove(id).ok_or(StoreError::NotFound)?;
        Ok(())
    }

    async fn get_agent_config(&self) -> StoreResult<WorkspaceAgentConfig> {
        let g = self.inner.read().unwrap();
        Ok(g.agent_cfg.clone().unwrap_or_default())
    }

    async fn save_agent_config(
        &self,
        mut cfg: WorkspaceAgentConfig,
    ) -> StoreResult<WorkspaceAgentConfig> {
        cfg.key = "default".to_string();
        cfg.updated_at = Utc::now();
        self.inner.write().unwrap().agent_cfg = Some(cfg.clone());
        Ok(cfg)
    }

    async fn list_projects(&self, user_id: &str) -> StoreResult<Vec<WorkspaceProject>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g
            .projects
            .values()
            .filter(|p| p.user_id == user_id)
            .cloned()
            .collect();
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(out)
    }

    async fn get_project(&self, id: &str) -> StoreResult<WorkspaceProject> {
        self.inner
            .read()
            .unwrap()
            .projects
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn upsert_project(&self, mut project: WorkspaceProject) -> StoreResult<WorkspaceProject> {
        let mut g = self.inner.write().unwrap();
        if project.id.is_empty() {
            project.id = Uuid::new_v4().to_string();
        }
        let now = Utc::now();
        if project.created_at.timestamp() == 0 {
            project.created_at = now;
        }
        project.updated_at = now;
        g.projects.insert(project.id.clone(), project.clone());
        Ok(project)
    }

    async fn delete_project(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.projects.remove(id).ok_or(StoreError::NotFound)?;
        for s in g.sessions.values_mut() {
            if s.project_id.as_deref() == Some(id) {
                s.project_id = None;
            }
        }
        Ok(())
    }

    async fn list_sessions(
        &self,
        user_id: &str,
        include_archived: bool,
    ) -> StoreResult<Vec<AiSessionRecord>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g
            .sessions
            .values()
            .filter(|s| s.user_id == user_id && (include_archived || !s.is_archived))
            .cloned()
            .collect();
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(out)
    }

    async fn get_session(&self, id: &str) -> StoreResult<AiSessionRecord> {
        self.inner
            .read()
            .unwrap()
            .sessions
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn get_session_by_share_token(&self, token: &str) -> StoreResult<AiSessionRecord> {
        let tok = token.trim();
        if tok.is_empty() {
            return Err(StoreError::NotFound);
        }
        self.inner
            .read()
            .unwrap()
            .sessions
            .values()
            .find(|s| s.share_token.as_deref() == Some(tok))
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn upsert_session(&self, mut session: AiSessionRecord) -> StoreResult<AiSessionRecord> {
        let mut g = self.inner.write().unwrap();
        if session.id.is_empty() {
            session.id = Uuid::new_v4().to_string();
        }
        let now = Utc::now();
        if session.created_at.timestamp() == 0 {
            session.created_at = now;
        }
        session.updated_at = now;
        g.sessions.insert(session.id.clone(), session.clone());
        Ok(session)
    }

    async fn delete_session(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.sessions.remove(id).ok_or(StoreError::NotFound)?;
        g.mutations.remove(id);
        Ok(())
    }

    async fn append_session_mutations(
        &self,
        session_id: &str,
        mutations: &[Value],
    ) -> StoreResult<i64> {
        let mut g = self.inner.write().unwrap();
        let vec = g.mutations.entry(session_id.to_string()).or_default();
        let mut seq = vec.last().map(|(s, _)| *s).unwrap_or(0);
        for m in mutations {
            seq += 1;
            vec.push((seq, m.clone()));
        }
        if let Some(s) = g.sessions.get_mut(session_id) {
            s.last_seq = seq;
            s.updated_at = Utc::now();
        }
        Ok(seq)
    }

    async fn load_session_mutations(&self, session_id: &str) -> StoreResult<Vec<(i64, Value)>> {
        let g = self.inner.read().unwrap();
        Ok(g.mutations.get(session_id).cloned().unwrap_or_default())
    }

    async fn replace_session_mutations(
        &self,
        session_id: &str,
        mutations: &[Value],
    ) -> StoreResult<i64> {
        let mut g = self.inner.write().unwrap();
        let mut seq = 0i64;
        let mut list = Vec::with_capacity(mutations.len());
        for m in mutations {
            seq += 1;
            list.push((seq, m.clone()));
        }
        g.mutations.insert(session_id.to_string(), list);
        if let Some(s) = g.sessions.get_mut(session_id) {
            s.last_seq = seq;
            s.updated_at = Utc::now();
        }
        Ok(seq)
    }

    async fn list_global_skills(&self) -> StoreResult<Vec<SkillRecord>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g.global_skills.values().cloned().collect();
        out.sort_by(|a, b| b.is_builtin.cmp(&a.is_builtin).then_with(|| a.slug.cmp(&b.slug)));
        Ok(out)
    }

    async fn get_global_skill(&self, id: &str) -> StoreResult<SkillRecord> {
        self.inner
            .read()
            .unwrap()
            .global_skills
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn upsert_global_skill(&self, mut skill: SkillRecord) -> StoreResult<SkillRecord> {
        let mut g = self.inner.write().unwrap();
        if skill.id.is_empty() {
            skill.id = Uuid::new_v4().to_string();
        }
        skill.scope = "global".to_string();
        skill.user_id = None;
        let now = Utc::now();
        if skill.created_at.timestamp() == 0 {
            skill.created_at = now;
        }
        skill.updated_at = now;
        g.global_skills.insert(skill.id.clone(), skill.clone());
        Ok(skill)
    }

    async fn delete_global_skill(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.global_skills.remove(id).ok_or(StoreError::NotFound)?;
        Ok(())
    }

    async fn list_user_skills(&self, user_id: &str) -> StoreResult<Vec<SkillRecord>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g
            .user_skills
            .values()
            .filter(|s| s.user_id.as_deref() == Some(user_id))
            .cloned()
            .collect();
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        Ok(out)
    }

    async fn get_user_skill(&self, id: &str) -> StoreResult<SkillRecord> {
        self.inner
            .read()
            .unwrap()
            .user_skills
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn upsert_user_skill(&self, mut skill: SkillRecord) -> StoreResult<SkillRecord> {
        let mut g = self.inner.write().unwrap();
        if skill.id.is_empty() {
            skill.id = Uuid::new_v4().to_string();
        }
        skill.scope = "user".to_string();
        let now = Utc::now();
        if skill.created_at.timestamp() == 0 {
            skill.created_at = now;
        }
        skill.updated_at = now;
        g.user_skills.insert(skill.id.clone(), skill.clone());
        Ok(skill)
    }

    async fn delete_user_skill(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.user_skills.remove(id).ok_or(StoreError::NotFound)?;
        Ok(())
    }

    async fn list_global_mcp_servers(&self) -> StoreResult<Vec<McpServerRecord>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g.global_mcp.values().cloned().collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    async fn get_global_mcp_server(&self, id: &str) -> StoreResult<McpServerRecord> {
        self.inner
            .read()
            .unwrap()
            .global_mcp
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn upsert_global_mcp_server(
        &self,
        mut srv: McpServerRecord,
    ) -> StoreResult<McpServerRecord> {
        let mut g = self.inner.write().unwrap();
        if srv.id.is_empty() {
            srv.id = Uuid::new_v4().to_string();
        }
        srv.scope = "global".to_string();
        srv.user_id = None;
        let now = Utc::now();
        if srv.created_at.timestamp() == 0 {
            srv.created_at = now;
        }
        srv.updated_at = now;
        g.global_mcp.insert(srv.id.clone(), srv.clone());
        Ok(srv)
    }

    async fn delete_global_mcp_server(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.global_mcp.remove(id).ok_or(StoreError::NotFound)?;
        Ok(())
    }

    async fn list_user_mcp_servers(&self, user_id: &str) -> StoreResult<Vec<McpServerRecord>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g
            .user_mcp
            .values()
            .filter(|m| m.user_id.as_deref() == Some(user_id))
            .cloned()
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    async fn get_user_mcp_server(&self, id: &str) -> StoreResult<McpServerRecord> {
        self.inner
            .read()
            .unwrap()
            .user_mcp
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn upsert_user_mcp_server(
        &self,
        mut srv: McpServerRecord,
    ) -> StoreResult<McpServerRecord> {
        let mut g = self.inner.write().unwrap();
        if srv.id.is_empty() {
            srv.id = Uuid::new_v4().to_string();
        }
        srv.scope = "user".to_string();
        let now = Utc::now();
        if srv.created_at.timestamp() == 0 {
            srv.created_at = now;
        }
        srv.updated_at = now;
        g.user_mcp.insert(srv.id.clone(), srv.clone());
        Ok(srv)
    }

    async fn delete_user_mcp_server(&self, id: &str) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.user_mcp.remove(id).ok_or(StoreError::NotFound)?;
        Ok(())
    }

    async fn get_user_prefs(&self, user_id: &str) -> StoreResult<UserWorkspacePrefs> {
        let g = self.inner.read().unwrap();
        Ok(g.user_prefs.get(user_id).cloned().unwrap_or_else(|| {
            UserWorkspacePrefs {
                user_id: user_id.to_string(),
                updated_at: Utc::now(),
                ..Default::default()
            }
        }))
    }

    async fn save_user_prefs(
        &self,
        mut prefs: UserWorkspacePrefs,
    ) -> StoreResult<UserWorkspacePrefs> {
        prefs.updated_at = Utc::now();
        self.inner
            .write()
            .unwrap()
            .user_prefs
            .insert(prefs.user_id.clone(), prefs.clone());
        Ok(prefs)
    }

    async fn create_attachment(&self, mut rec: AttachmentRecord) -> StoreResult<AttachmentRecord> {
        if rec.id.is_empty() {
            rec.id = Uuid::new_v4().to_string();
        }
        if rec.created_at.timestamp() == 0 {
            rec.created_at = Utc::now();
        }
        self.inner
            .write()
            .unwrap()
            .attachments
            .insert(rec.id.clone(), rec.clone());
        Ok(rec)
    }

    async fn get_attachment(&self, id: &str) -> StoreResult<AttachmentRecord> {
        self.inner
            .read()
            .unwrap()
            .attachments
            .get(id)
            .cloned()
            .ok_or(StoreError::NotFound)
    }

    async fn list_attachments(
        &self,
        user_id: &str,
        session_id: &str,
    ) -> StoreResult<Vec<AttachmentRecord>> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<_> = g
            .attachments
            .values()
            .filter(|a| a.user_id == user_id && (session_id.is_empty() || a.session_id == session_id))
            .cloned()
            .collect();
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        Ok(out)
    }

    async fn delete_attachment(&self, id: &str) -> StoreResult<()> {
        self.inner
            .write()
            .unwrap()
            .attachments
            .remove(id)
            .ok_or(StoreError::NotFound)?;
        Ok(())
    }

    async fn delete_expired_attachments(
        &self,
        now: DateTime<Utc>,
    ) -> StoreResult<Vec<AttachmentRecord>> {
        let mut g = self.inner.write().unwrap();
        let expired: Vec<AttachmentRecord> = g
            .attachments
            .values()
            .filter(|a| a.expires_at < now)
            .cloned()
            .collect();
        for item in &expired {
            g.attachments.remove(&item.id);
        }
        Ok(expired)
    }

    async fn record_usage(&self, mut entry: UsageLedgerEntry) -> StoreResult<()> {
        let mut g = self.inner.write().unwrap();
        g.next_usage_id += 1;
        entry.id = g.next_usage_id;
        if entry.created_at.timestamp() == 0 {
            entry.created_at = Utc::now();
        }
        g.usage.push(entry);
        Ok(())
    }

    async fn query_usage_summary(
        &self,
        days: i64,
        user_id: Option<&str>,
        limit: usize,
    ) -> StoreResult<UsageSummaryResponse> {
        let cutoff = Utc::now() - Duration::days(days.clamp(1, 365));
        let g = self.inner.read().unwrap();
        let mut matched: Vec<UsageLedgerEntry> = g
            .usage
            .iter()
            .filter(|e| {
                e.created_at >= cutoff
                    && user_id.map(|u| e.user_id == u).unwrap_or(true)
            })
            .cloned()
            .collect();
        matched.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        let mut out = UsageSummaryResponse::default();
        for e in &matched {
            out.total_requests += 1;
            if e.status != "ok" {
                out.error_requests += 1;
            }
            out.total_input_tokens += e.input_tokens;
            out.total_output_tokens += e.output_tokens;
            out.total_cached_tokens += e.cached_tokens;
            out.total_cost_usd += e.estimated_cost_usd;
        }
        let effective_limit = limit.clamp(1, 100);
        matched.truncate(effective_limit);
        out.recent_limit = effective_limit;
        out.recent = matched;
        Ok(out)
    }
}
