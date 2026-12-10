// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
use std::time::{SystemTime, UNIX_EPOCH};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use openssl::{hash::MessageDigest, memcmp, pkey::PKey, sign::Signer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{ApiError, invalid_request, server_error};

pub(crate) const HANDOFF: &str = "cache_receipt_v1";
pub(crate) const SIGNING_DOMAIN: &str = "cache-receipt-v1";

#[derive(Serialize, Deserialize)]
pub(crate) struct Handoff<R> {
    receipt: R,
    issued: u64,
    mac: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct WireReceipt {
    pub(crate) read: usize,
    pub(crate) write: usize,
    pub(crate) ttl_ms: u64,
}

pub(crate) fn now() -> Result<u64, ApiError> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| server_error!("Invalid clock"))?
        .as_secs())
}

pub(crate) fn receipt_key() -> Result<String, ApiError> {
    let key = std::env::var("VLLM_CACHE_RECEIPT_KEY")
        .or_else(|e| match e {
            std::env::VarError::NotPresent => std::env::var("KIMI_CACHE_RECEIPT_KEY"),
            other => Err(other),
        })
        .map_err(|_| ApiError::service_unavailable("Cache receipt key is unavailable"))?;
    if key.len() < 32 {
        return Err(server_error!("Invalid cache receipt key"));
    }
    Ok(key)
}

fn sign<R: Serialize>(
    key: &str,
    domain: &str,
    binding: &str,
    receipt: &R,
    issued: u64,
) -> Result<Vec<u8>, ApiError> {
    let message = serde_json::to_vec(&(domain, binding, receipt, issued))
        .map_err(|_| server_error!("Cannot serialize cache receipt"))?;
    let signed = || -> Result<Vec<u8>, openssl::error::ErrorStack> {
        let pkey = PKey::hmac(key.as_bytes())?;
        Signer::new(MessageDigest::sha256(), &pkey)?.sign_oneshot_to_vec(&message)
    };
    signed().map_err(|_| server_error!("Cannot authenticate cache receipt"))
}

pub(crate) fn verify<R: Serialize>(
    h: Handoff<R>,
    key: &str,
    domain: &str,
    binding: &str,
    at: u64,
) -> Result<R, ApiError> {
    let invalid = || invalid_request!("Invalid prefill cache receipt");
    let expected = sign(key, domain, binding, &h.receipt, h.issued)?;
    let mac = URL_SAFE_NO_PAD.decode(h.mac).map_err(|_| invalid())?;
    if at.abs_diff(h.issued) > 120 || mac.len() != expected.len() || !memcmp::eq(&expected, &mac) {
        return Err(invalid());
    }
    Ok(h.receipt)
}

pub(crate) fn encode<R: Serialize>(
    key: &str,
    domain: &str,
    binding: &str,
    receipt: R,
    issued: u64,
) -> Result<Value, ApiError> {
    let mac = URL_SAFE_NO_PAD.encode(sign(key, domain, binding, &receipt, issued)?);
    Ok(json!(Handoff {
        receipt,
        issued,
        mac
    }))
}
