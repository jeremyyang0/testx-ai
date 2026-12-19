//! AES-256-GCM 凭据加密原语（与 `testx-ng` 保持完全兼容的密钥派生与 Base64 密文格式）。

use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use rand::RngCore;
use sha2::{Digest, Sha256};

#[derive(Debug, thiserror::Error)]
pub enum CryptoError {
    #[error("加密失败")]
    EncryptFailed,
    #[error("解密失败（密钥不匹配或密文损坏）")]
    DecryptFailed,
}

fn derive_key(secret: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(secret.as_bytes());
    let digest = hasher.finalize();
    let mut key = [0u8; 32];
    key.copy_from_slice(&digest[..32]);
    key
}

pub fn encrypt_secret(secret_key: &str, plaintext: &str) -> Result<(String, String), CryptoError> {
    if plaintext.is_empty() {
        return Ok((String::new(), String::new()));
    }
    let key = derive_key(secret_key);
    let cipher = Aes256Gcm::new_from_slice(&key).map_err(|_| CryptoError::EncryptFailed)?;
    let mut nonce_bytes = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ct = cipher
        .encrypt(nonce, plaintext.as_bytes())
        .map_err(|_| CryptoError::EncryptFailed)?;
    Ok((STANDARD.encode(ct), STANDARD.encode(nonce_bytes)))
}

pub fn decrypt_secret(
    secret_key: &str,
    ciphertext_b64: &str,
    nonce_b64: &str,
) -> Result<String, CryptoError> {
    if ciphertext_b64.trim().is_empty() || nonce_b64.trim().is_empty() {
        return Ok(String::new());
    }
    let key = derive_key(secret_key);
    let cipher = Aes256Gcm::new_from_slice(&key).map_err(|_| CryptoError::DecryptFailed)?;
    let ct = STANDARD
        .decode(ciphertext_b64.trim())
        .map_err(|_| CryptoError::DecryptFailed)?;
    let nonce_bytes = STANDARD
        .decode(nonce_b64.trim())
        .map_err(|_| CryptoError::DecryptFailed)?;
    if nonce_bytes.len() != 12 {
        return Err(CryptoError::DecryptFailed);
    }
    let pt = cipher
        .decrypt(Nonce::from_slice(&nonce_bytes), ct.as_ref())
        .map_err(|_| CryptoError::DecryptFailed)?;
    String::from_utf8(pt).map_err(|_| CryptoError::DecryptFailed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypt_decrypt_roundtrip_and_wrong_key() {
        let (ct, nonce) = encrypt_secret("my-secret", "sk-live-12345").unwrap();
        assert_ne!(ct, "sk-live-12345");
        let plain = decrypt_secret("my-secret", &ct, &nonce).unwrap();
        assert_eq!(plain, "sk-live-12345");
        assert!(decrypt_secret("wrong-secret", &ct, &nonce).is_err());
    }
}
