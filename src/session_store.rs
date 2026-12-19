//! 基于 `AiStore`（PostgreSQL `ai.session_mutations` / 内存仓储）的 `rpi-harness::SessionStorage` 实现。
//!
//! 直接封装 `rpi-harness` 原生 `InMemorySessionStorage`（完整保留序列单调性、分支指针、乐观并发 CAS、
//! `fork_from` 与 `branch_queries`），并在持久化写入点通过 `SessionState` (`indexed-session-v1`) 快照落库：
//! - 零磁盘 JSONL 依赖，重启/多实例可完整恢复会话树；
//! - 零 `rpi-harness` 源码修改；
//! - 瞬时流式帧 (`append_progress`) 仅驻留内存，彻底避免 token 级写库放大。

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use rpi_harness::error::{SessionError, SessionResult};
use rpi_harness::session::memory::{InMemorySessionStorage, SystemClock};
use rpi_harness::session::session::DefaultIdGenerator;
use rpi_harness::session::state::SessionState;
use rpi_harness::session::types::{
    AssistantFrameRecord, BranchBounds, Entry, EntryQuery, ForkOptions, HistoryCheckpoint,
    HistoryIdentity, HistoryReplacement, LanePointer, LaneRecord, LogItem, LogOptions,
    MessageSummaryPage, MessageSummaryQuery, MessageWindowPage, MessageWindowQuery,
    OperationStartedRecord, ProvisionedEntry, RecordPage, RecordPageQuery, RecordQuery,
    SessionLaneBranch, SessionMetadata, SessionStats, SessionStorage,
};
use serde_json::Value;

use crate::store::AiStore;

#[derive(Clone)]
pub struct DbSessionStorage {
    session_id: String,
    store: Arc<dyn AiStore>,
    mem: InMemorySessionStorage,
    flush_lock: Arc<tokio::sync::Mutex<()>>,
}

impl DbSessionStorage {
    pub async fn load_or_new(
        store: Arc<dyn AiStore>,
        session_id: impl Into<String>,
        created_ms: i64,
    ) -> SessionResult<Self> {
        let sid = session_id.into();
        let rows = store
            .load_session_mutations(&sid)
            .await
            .map_err(|e| SessionError::storage(format!("加载会话状态失败: {e}")))?;

        let state = if let Some((_, last_val)) = rows.into_iter().last() {
            serde_json::from_value::<SessionState>(last_val)
                .map_err(|e| SessionError::storage(format!("反序列化会话快照失败: {e}")))?
        } else {
            SessionState::new()
        };

        let metadata = SessionMetadata {
            id: sid.clone(),
            created_at: created_ms.max(0),
            parent_session_id: None,
        };
        let mem = InMemorySessionStorage::from_state(
            metadata,
            state,
            Arc::new(SystemClock),
            Arc::new(DefaultIdGenerator::new()),
        );
        Ok(Self {
            session_id: sid,
            store,
            mem,
            flush_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    pub async fn fork_to_session(
        &self,
        new_session_id: impl Into<String>,
        options: &ForkOptions,
    ) -> SessionResult<Self> {
        let new_sid = new_session_id.into();
        let meta = SessionMetadata {
            id: new_sid.clone(),
            created_at: chrono::Utc::now().timestamp_millis(),
            parent_session_id: Some(self.session_id.clone()),
        };
        let forked_mem = self.mem.fork_from(
            meta,
            options,
            Arc::new(SystemClock),
            Arc::new(DefaultIdGenerator::new()),
        )?;
        let storage = Self {
            session_id: new_sid,
            store: Arc::clone(&self.store),
            mem: forked_mem,
            flush_lock: Arc::new(tokio::sync::Mutex::new(())),
        };
        storage.flush_snapshot().await?;
        Ok(storage)
    }

    pub fn snapshot_state(&self) -> SessionState {
        self.mem.snapshot_state()
    }

    async fn flush_snapshot(&self) -> SessionResult<()> {
        let _guard = self.flush_lock.lock().await;
        let snap = self.mem.snapshot_state();
        let val: Value = serde_json::to_value(&snap)
            .map_err(|e| SessionError::storage(format!("序列化会话快照失败: {e}")))?;
        self.store
            .replace_session_mutations(&self.session_id, &[val])
            .await
            .map_err(|e| SessionError::storage(format!("持久化会话快照失败: {e}")))?;
        Ok(())
    }
}

#[async_trait]
impl SessionStorage for DbSessionStorage {
    fn metadata(&self) -> SessionMetadata {
        self.mem.metadata()
    }

    fn is_ephemeral(&self) -> bool {
        false
    }

    async fn get_lanes(&self) -> SessionResult<Vec<LanePointer>> {
        self.mem.get_lanes().await
    }

    async fn lane_branch(&self, lane: &str) -> SessionResult<SessionLaneBranch> {
        self.mem.lane_branch(lane).await
    }

    async fn create_lane(&self, lane: &str, at: Option<&str>) -> SessionResult<()> {
        self.mem.create_lane(lane, at).await?;
        self.flush_snapshot().await
    }

    async fn move_lane(&self, lane: &str, to: Option<&str>) -> SessionResult<()> {
        self.mem.move_lane(lane, to).await?;
        self.flush_snapshot().await
    }

    async fn append_progress(
        &self,
        records: Vec<AssistantFrameRecord>,
    ) -> SessionResult<Vec<AssistantFrameRecord>> {
        // 瞬时流式帧仅驻留内存，绝不写库
        self.mem.append_progress(records).await
    }

    async fn read_progress(&self, run_id: &str) -> SessionResult<Vec<AssistantFrameRecord>> {
        self.mem.read_progress(run_id).await
    }

    async fn prune_completed_progress(&self) -> SessionResult<usize> {
        self.mem.prune_completed_progress().await
    }

    async fn history_revision(&self) -> SessionResult<u64> {
        self.mem.history_revision().await
    }

    async fn history_generation(&self) -> SessionResult<u64> {
        self.mem.history_generation().await
    }

    async fn history_identity(&self) -> SessionResult<HistoryIdentity> {
        self.mem.history_identity().await
    }

    async fn history_checkpoint(&self) -> SessionResult<Option<HistoryCheckpoint>> {
        self.mem.history_checkpoint().await
    }

    async fn replace_history_if_revision_and_generation(
        &self,
        expected_revision: u64,
        expected_generation: u64,
        replacement: HistoryReplacement,
    ) -> SessionResult<HistoryIdentity> {
        let id = self
            .mem
            .replace_history_if_revision_and_generation(
                expected_revision,
                expected_generation,
                replacement,
            )
            .await?;
        self.flush_snapshot().await?;
        Ok(id)
    }

    async fn replace_history_with_checkpoint_if_revision_and_generation(
        &self,
        expected_revision: u64,
        expected_generation: u64,
        checkpoint: HistoryCheckpoint,
    ) -> SessionResult<HistoryIdentity> {
        let id = self
            .mem
            .replace_history_with_checkpoint_if_revision_and_generation(
                expected_revision,
                expected_generation,
                checkpoint,
            )
            .await?;
        self.flush_snapshot().await?;
        Ok(id)
    }

    async fn append_entry_if_revision(
        &self,
        entry: ProvisionedEntry,
        lane: &str,
        expected: u64,
    ) -> SessionResult<Entry> {
        let e = self.mem.append_entry_if_revision(entry, lane, expected).await?;
        self.flush_snapshot().await?;
        Ok(e)
    }

    async fn append_record_if_revision(
        &self,
        record: LaneRecord,
        expected: u64,
    ) -> SessionResult<LaneRecord> {
        let r = self.mem.append_record_if_revision(record, expected).await?;
        self.flush_snapshot().await?;
        Ok(r)
    }

    async fn append_entry(&self, entry: ProvisionedEntry, lane: &str) -> SessionResult<Entry> {
        let e = self.mem.append_entry(entry, lane).await?;
        self.flush_snapshot().await?;
        Ok(e)
    }

    async fn append_record(&self, record: LaneRecord) -> SessionResult<LaneRecord> {
        let r = self.mem.append_record(record).await?;
        self.flush_snapshot().await?;
        Ok(r)
    }

    async fn append_queue_cancellations(
        &self,
        records: Vec<LaneRecord>,
    ) -> SessionResult<Vec<LaneRecord>> {
        let rs = self.mem.append_queue_cancellations(records).await?;
        self.flush_snapshot().await?;
        Ok(rs)
    }

    async fn message_summaries(
        &self,
        lane: &str,
        query: &MessageSummaryQuery,
    ) -> SessionResult<MessageSummaryPage> {
        self.mem.message_summaries(lane, query).await
    }

    async fn message_window(
        &self,
        lane: &str,
        query: &MessageWindowQuery,
    ) -> SessionResult<MessageWindowPage> {
        self.mem.message_window(lane, query).await
    }

    async fn get_entry(&self, id: &str) -> SessionResult<Option<Entry>> {
        self.mem.get_entry(id).await
    }

    async fn find_entries(&self, query: &EntryQuery) -> SessionResult<Vec<Entry>> {
        self.mem.find_entries(query).await
    }

    async fn find_entries_on_branch(
        &self,
        query: &EntryQuery,
        bounds: &BranchBounds,
        start: &str,
    ) -> SessionResult<Vec<Entry>> {
        self.mem.find_entries_on_branch(query, bounds, start).await
    }

    async fn context_on_branch(
        &self,
        bounds: &BranchBounds,
        start: &str,
    ) -> SessionResult<rpi_harness::session::context::SessionContext> {
        self.mem.context_on_branch(bounds, start).await
    }

    async fn find_records(&self, query: &RecordQuery) -> SessionResult<Vec<LaneRecord>> {
        self.mem.find_records(query).await
    }

    async fn operation_counts(&self, lane: &str) -> SessionResult<BTreeMap<&'static str, u64>> {
        self.mem.operation_counts(lane).await
    }

    async fn record_page(&self, query: &RecordPageQuery) -> SessionResult<RecordPage> {
        self.mem.record_page(query).await
    }

    async fn find_open_operations(
        &self,
        lane: &str,
        limit: Option<usize>,
    ) -> SessionResult<Vec<OperationStartedRecord>> {
        self.mem.find_open_operations(lane, limit).await
    }

    async fn get_log(&self, options: &LogOptions) -> SessionResult<Vec<LogItem>> {
        self.mem.get_log(options).await
    }

    async fn get_name(&self) -> SessionResult<Option<String>> {
        self.mem.get_name().await
    }

    async fn set_name(&self, name: Option<&str>) -> SessionResult<()> {
        self.mem.set_name(name).await?;
        self.flush_snapshot().await
    }

    async fn get_label(&self, id: &str) -> SessionResult<Option<String>> {
        self.mem.get_label(id).await
    }

    async fn set_label(&self, id: &str, label: Option<&str>) -> SessionResult<()> {
        self.mem.set_label(id, label).await?;
        self.flush_snapshot().await
    }

    async fn get_stats(&self) -> SessionResult<SessionStats> {
        self.mem.get_stats().await
    }
}
