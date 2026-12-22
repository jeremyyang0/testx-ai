use std::sync::Arc;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use testx_ai::attachments::AttachmentService;
use testx_ai::config::Config;
use testx_ai::gateway::ModelGateway;
use testx_ai::httpapi::{build_router, AppState};
use testx_ai::knowledge::bm25::TantivyBm25Index;
use testx_ai::knowledge::store::{KbStore, MemoryKbStore, PostgresKbStore};
use testx_ai::knowledge::KnowledgeService;
use testx_ai::mcp_client::RemoteMcpClient;
use testx_ai::skills::ensure_builtin_skills;
use testx_ai::store::memory::MemoryAiStore;
use testx_ai::store::postgres::PostgresAiStore;
use testx_ai::store::AiStore;
use testx_ai::testx_client::TestXCoreClient;
use testx_ai::workspace::WorkspaceOrchestrator;

#[tokio::main]
async fn main() {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let cfg = Config::load_from_env();
    let (store, kb_store): (Arc<dyn AiStore>, Arc<dyn KbStore>) = if !cfg.database_url.is_empty() {
        match PostgresAiStore::connect_with_pool_size(&cfg.database_url, cfg.db_max_connections)
            .await
        {
            Ok(pg) => {
                info!(
                    db_max_connections = cfg.db_max_connections,
                    "已连接 PostgreSQL 并完成 ai schema (含 pgvector 知识库表) 迁移"
                );
                let kb: Arc<dyn KbStore> = Arc::new(PostgresKbStore::new(pg.pool().clone()));
                (Arc::new(pg), kb)
            }
            Err(err) => {
                error!(error = %err, "初始化 PostgreSQL ai schema 失败");
                std::process::exit(1);
            }
        }
    } else {
        info!("未配置 TESTX_AI_DATABASE_URL / TESTX_DATABASE_URL，使用内存仓储启动");
        (Arc::new(MemoryAiStore::new()), Arc::new(MemoryKbStore::new()))
    };

    ensure_builtin_skills(&store).await;

    let gateway = Arc::new(ModelGateway::new(Arc::clone(&store), &cfg.secret_key));
    let bm25 = match TantivyBm25Index::open_or_create(&cfg.kb_index_dir) {
        Ok(idx) => Arc::new(idx),
        Err(err) => {
            error!(dir = %cfg.kb_index_dir, error = %err, "初始化 Tantivy BM25 索引失败，回退内存索引");
            Arc::new(TantivyBm25Index::open_in_ram().expect("open in-ram tantivy"))
        }
    };
    let knowledge = Arc::new(KnowledgeService::new(
        kb_store,
        Arc::clone(&gateway),
        bm25,
        &cfg.kb_dir,
        &cfg.secret_key,
    ));
    {
        let kb_bg = Arc::clone(&knowledge);
        tokio::spawn(async move {
            kb_bg.ensure_bm25_hydrated().await;
        });
    }

    let attachments = Arc::new(AttachmentService::new(
        Arc::clone(&store),
        &cfg.attachment_dir,
        cfg.attachment_ttl_hours,
        cfg.doc_parser_url.clone(),
        cfg.doc_parser_token.clone(),
    ));
    let core_client = TestXCoreClient::new(&cfg.testx_core_url);
    let orchestrator = Arc::new(WorkspaceOrchestrator::new(
        Arc::clone(&store),
        Arc::clone(&gateway),
        core_client.clone(),
        Arc::clone(&attachments),
        Arc::clone(&knowledge),
        cfg.gateway_base_url.clone(),
        cfg.internal_token.clone(),
    ));

    let cancel = CancellationToken::new();
    tokio::spawn(Arc::clone(&attachments).run_ttl_cleaner(cancel.clone()));

    let app = build_router(AppState {
        store,
        gateway,
        orchestrator,
        attachments,
        knowledge,
        core_client,
        mcp_client: RemoteMcpClient::new(),
        internal_token: cfg.internal_token.clone(),
        secret_key: cfg.secret_key.clone(),
    });

    let bind_addr = if cfg.server_addr.starts_with(':') {
        format!("0.0.0.0{}", cfg.server_addr)
    } else {
        cfg.server_addr.clone()
    };
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => l,
        Err(err) => {
            error!(addr = %bind_addr, error = %err, "绑定 testx-ai 端口失败");
            std::process::exit(1);
        }
    };

    info!(
        addr = %bind_addr,
        core_url = %cfg.testx_core_url,
        gateway_self_url = %cfg.gateway_base_url,
        "TestX AI Sidecar 已启动"
    );

    let shutdown_cancel = cancel.clone();
    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            shutdown_cancel.cancel();
        })
        .await
    {
        error!(error = %err, "testx-ai 服务异常退出");
        std::process::exit(1);
    }
}
