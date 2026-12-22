use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
pub struct Config {
    pub server_addr: String,
    pub database_url: String,
    pub db_max_connections: u32,
    pub testx_core_url: String,
    pub internal_token: String,
    pub secret_key: String,
    pub attachment_dir: String,
    pub attachment_ttl_hours: i64,
    pub kb_dir: String,
    pub kb_index_dir: String,
    pub doc_parser_url: String,
    pub doc_parser_token: String,
    pub gateway_base_url: String,
}

impl Config {
    pub fn load_from_env() -> Self {
        let server_addr = env_or("TESTX_AI_ADDR", ":18091");
        let database_url = env_or_alt("TESTX_AI_DATABASE_URL", "TESTX_DATABASE_URL", "");
        let db_max_connections = env_or("TESTX_AI_DB_MAX_CONNECTIONS", "24")
            .parse::<u32>()
            .unwrap_or(24)
            .clamp(4, 128);
        let testx_core_url = env_or("TESTX_CORE_URL", "http://127.0.0.1:18090")
            .trim_end_matches('/')
            .to_string();
        let secret_key = env_or_alt(
            "TESTX_AI_SECRET_KEY",
            "TESTX_SECRET_KEY",
            "testx-ng-default-aes-key-change-me-in-production",
        );
        let internal_token = {
            let explicit = std::env::var("TESTX_AI_INTERNAL_TOKEN")
                .unwrap_or_default()
                .trim()
                .to_string();
            if !explicit.is_empty() {
                explicit
            } else {
                let mut h = Sha256::new();
                h.update(b"testx-ai-internal-token:");
                h.update(secret_key.as_bytes());
                hex::encode(h.finalize())
            }
        };
        let attachment_dir = env_or("TESTX_AI_ATTACHMENT_DIR", "./data/ai_attachments");
        let attachment_ttl_hours = env_or("TESTX_AI_ATTACHMENT_TTL_HOURS", "72")
            .parse::<i64>()
            .unwrap_or(72)
            .clamp(1, 24 * 30);
        let kb_dir = env_or("TESTX_AI_KB_DIR", "./data/kb_files");
        let kb_index_dir = env_or("TESTX_AI_KB_INDEX_DIR", "./data/kb_tantivy");
        let doc_parser_url = env_or("TESTX_AI_DOC_PARSER_URL", "")
            .trim_end_matches('/')
            .to_string();
        let doc_parser_token = env_or("TESTX_AI_DOC_PARSER_TOKEN", "");
        let gateway_base_url = env_or("TESTX_AI_SELF_GATEWAY_URL", &default_self_url(&server_addr))
            .trim_end_matches('/')
            .to_string();

        Self {
            server_addr,
            database_url,
            db_max_connections,
            testx_core_url,
            internal_token,
            secret_key,
            attachment_dir,
            attachment_ttl_hours,
            kb_dir,
            kb_index_dir,
            doc_parser_url,
            doc_parser_token,
            gateway_base_url,
        }
    }
}

fn default_self_url(addr: &str) -> String {
    let trimmed = addr.trim();
    if let Some(port) = trimmed.strip_prefix(':') {
        format!("http://127.0.0.1:{port}/v1")
    } else if trimmed.starts_with("0.0.0.0:") {
        format!("http://127.0.0.1:{}/v1", &trimmed["0.0.0.0:".len()..])
    } else {
        format!("http://{trimmed}/v1")
    }
}

fn env_or(key: &str, fallback: &str) -> String {
    match std::env::var(key) {
        Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
        _ => fallback.to_string(),
    }
}

fn env_or_alt(key: &str, alt: &str, fallback: &str) -> String {
    if let Ok(v) = std::env::var(key) {
        if !v.trim().is_empty() {
            return v.trim().to_string();
        }
    }
    env_or(alt, fallback)
}
