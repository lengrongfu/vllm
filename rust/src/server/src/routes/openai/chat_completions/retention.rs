// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use axum::response::Response;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use openssl::{hash::MessageDigest, memcmp, pkey::PKey, sign::Signer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::time::{sleep, timeout};
use uuid::Uuid;
use vllm_engine_core_client::protocol::sampling::KimiRetention;

use super::types::ChatCompletionRequest;
use crate::error::{ApiError, invalid_request, server_error};
use crate::routes::openai::utils::types::{PromptTokenUsageInfo, Usage};
use crate::state::AppState;

const HANDOFF: &str = "kimi_cache_receipt_v1";

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
pub enum Tier {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

impl Tier {
    fn millis(self) -> u64 {
        match self {
            Self::FiveMinutes => 300_000,
            Self::OneHour => 3_600_000,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub enum CacheMode {
    #[serde(rename = "implicit")]
    Implicit,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CacheOptions {
    pub mode: Option<CacheMode>,
    #[serde(default, deserialize_with = "present_tier")]
    pub ttl: Option<Tier>,
}

fn present_tier<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Tier>, D::Error> {
    Tier::deserialize(d).map(Some)
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Receipt {
    read: usize,
    write: usize,
    tier: Tier,
}

impl Receipt {
    pub fn apply(self, usage: &mut Usage) {
        usage.prompt_tokens_details = Some(PromptTokenUsageInfo {
            cached_tokens: self.read,
            created_cache_tokens: self.write,
            cache_write_tokens: Some(self.write),
        });
    }

    pub fn headers(self, response: &mut Response) {
        let (five, hour) = match self.tier {
            Tier::FiveMinutes => (self.write, 0),
            Tier::OneHour => (0, self.write),
        };
        response.headers_mut().insert("msh-usage-cache-write-tokens-5m", five.into());
        response.headers_mut().insert("msh-usage-cache-write-tokens-1h", hour.into());
    }
}

#[derive(Serialize, Deserialize)]
struct Handoff {
    receipt: Receipt,
    issued: u64,
    mac: String,
}

fn now() -> Result<u64, ApiError> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| server_error!("Invalid clock"))?
        .as_secs())
}

fn sign(binding: &str, receipt: Receipt, issued: u64) -> Result<Vec<u8>, ApiError> {
    let key = std::env::var("KIMI_CACHE_RECEIPT_KEY")
        .map_err(|_| ApiError::service_unavailable("Cache receipt key is unavailable"))?;
    if key.len() < 32 {
        return Err(server_error!("Invalid cache receipt key"));
    }
    let message = serde_json::to_vec(&("kimi-pd-receipt-v1", binding, receipt, issued))
        .map_err(|_| server_error!("Cannot serialize cache receipt"))?;
    let signed = || -> Result<Vec<u8>, openssl::error::ErrorStack> {
        let pkey = PKey::hmac(key.as_bytes())?;
        Signer::new(MessageDigest::sha256(), &pkey)?.sign_oneshot_to_vec(&message)
    };
    signed().map_err(|_| server_error!("Cannot authenticate cache receipt"))
}

pub struct Retention {
    tier: Tier,
    scope: String,
    binding: String,
    writer: String,
    incoming: Option<Receipt>,
    producer: bool,
}

impl Retention {
    pub fn parse(
        body: &mut ChatCompletionRequest,
        headers: &HeaderMap,
        request_id: &str,
    ) -> Result<Option<Self>, ApiError> {
        let Some(tier) = body.prompt_cache_options.as_ref().and_then(|o| o.ttl) else {
            return Ok(None);
        };
        if body.n.unwrap_or(1) != 1 || body.use_beam_search {
            return Err(invalid_request!(
                "Explicit cache TTL requires one completion and sampling"
            ));
        }
        let credential = headers.get("authorization").or_else(|| headers.get("x-api-key"));
        let scope = format!(
            "{:x}",
            Sha256::digest(credential.map(|v| v.as_bytes()).unwrap_or_default())
        );
        let mut context = json!([
            request_id,
            &scope,
            &body.model,
            &body.messages,
            &body.tools,
            &body.cache_salt
        ]);
        context.sort_all_objects();
        let binding = format!("{:x}", Sha256::digest(context.to_string().as_bytes()));
        let kv = body.kv_transfer_params.as_mut();
        let producer = kv.as_ref().and_then(|k| k.get("do_remote_decode")).and_then(Value::as_bool)
            == Some(true);
        let consumer =
            kv.as_ref().and_then(|k| k.get("do_remote_prefill")).and_then(Value::as_bool)
                == Some(true);
        let handoff = kv.and_then(|k| k.remove(HANDOFF));
        let incoming = match (consumer, handoff) {
            (true, Some(v)) => {
                let invalid = || invalid_request!("Invalid prefill cache receipt");
                let h: Handoff = serde_json::from_value(v).map_err(|_| invalid())?;
                let valid = sign(&binding, h.receipt, h.issued)?;
                let mac = URL_SAFE_NO_PAD.decode(h.mac).map_err(|_| invalid())?;
                if h.receipt.tier != tier
                    || now()?.abs_diff(h.issued) > 120
                    || mac.len() != valid.len()
                    || !memcmp::eq(&valid, &mac)
                {
                    return Err(invalid());
                }
                Some(h.receipt)
            }
            (false, None) => None,
            _ => {
                return Err(invalid_request!(
                    "Missing or unexpected prefill cache receipt"
                ));
            }
        };
        Ok(Some(Self {
            tier,
            scope,
            binding,
            writer: Uuid::new_v4().simple().to_string(),
            incoming,
            producer,
        }))
    }

    pub fn decode_cache_salt(&self) -> Option<String> {
        self.incoming.map(|_| format!("kimi-pd-decode-v1:{}", self.writer))
    }

    pub async fn sampling(&self, state: &AppState) -> Result<Option<KimiRetention>, ApiError> {
        if self.incoming.is_some() {
            return Ok(None);
        }
        if !state.has_engine_core_client() {
            return Err(invalid_request!(
                "Cache TTL requires an engine retention provider"
            ));
        }
        let supported = state
            .engine_core_client()
            .call_utility_consensus::<bool, _>("supports_kimi_cache_ttl", ())
            .await
            .map_err(|_| ApiError::service_unavailable("Cannot query cache retention provider"))?;
        if !supported {
            return Err(invalid_request!(
                "Explicit cache TTL requires exactly one prefill retention provider"
            ));
        }
        Ok(Some(KimiRetention {
            ttl_ms: self.tier.millis(),
            writer: self.writer.clone(),
            scope: self.scope.clone(),
        }))
    }

    pub async fn receipt(&self, state: &AppState) -> Result<Receipt, ApiError> {
        if let Some(receipt) = self.incoming {
            return Ok(receipt);
        }
        let client = state.engine_core_client();
        let poll = async {
            let mut delay = Duration::from_millis(25);
            loop {
                let rows: Vec<Option<Value>> = client
                    .call_utility("kimi_cache_receipt", (&self.writer,))
                    .await
                    .map_err(|_| ApiError::service_unavailable("Cache receipt lookup failed"))?;
                let mut reported = rows.into_iter().flatten();
                if let Some(row) = reported.next() {
                    if reported.next().is_some() || row.get("error").is_some() {
                        return Err(ApiError::service_unavailable(
                            "Cache publication or renewal failed",
                        ));
                    }
                    if row["complete"] == true {
                        let count = |field: &str| {
                            row[field]
                                .as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                                .ok_or_else(|| server_error!("Invalid cache token count"))
                        };
                        return Ok(Receipt {
                            read: count("read")?,
                            write: count("write")?,
                            tier: self.tier,
                        });
                    }
                }
                sleep(delay).await;
                delay = (delay * 2).min(Duration::from_millis(400));
            }
        };
        let result = timeout(Duration::from_secs(10), poll).await;
        let _ = client
            .call_utility::<Option<Value>, _>("kimi_cache_receipt", (&self.writer, true))
            .await;
        result.map_err(|_| {
            ApiError::service_unavailable("Timed out confirming retained cache tokens")
        })?
    }

    pub fn attach(&self, kv: &mut Option<Value>, receipt: Receipt) -> Result<(), ApiError> {
        if self.producer {
            let transfer = kv
                .as_mut()
                .and_then(Value::as_object_mut)
                .ok_or_else(|| server_error!("Missing NIXL handoff"))?;
            let issued = now()?;
            let mac = URL_SAFE_NO_PAD.encode(sign(&self.binding, receipt, issued)?);
            transfer.insert(
                HANDOFF.into(),
                json!(Handoff {
                    receipt,
                    issued,
                    mac
                }),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse as _;

    fn chat(extra: Value) -> ChatCompletionRequest {
        let mut body = json!({"model":"kimi","messages":[{"role":"user","content":"hello"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn omitted_ttl_needs_no_provider() {
        for extra in [
            json!({}),
            json!({"prompt_cache_options":{"mode":"implicit"}}),
        ] {
            assert!(Retention::parse(&mut chat(extra), &HeaderMap::new(), "a").unwrap().is_none());
        }
    }

    #[test]
    fn reject_ttl_outside_supported_tiers() {
        for bad in [json!("1y"), json!(300), Value::Null] {
            assert!(serde_json::from_value::<CacheOptions>(json!({"ttl":bad})).is_err());
        }
    }

    #[test]
    fn decode_requires_a_prefill_receipt() {
        let mut body = chat(json!({"prompt_cache_options":{"ttl":"5m"},
            "kv_transfer_params":{"do_remote_prefill":true}}));
        assert!(Retention::parse(&mut body, &HeaderMap::new(), "a").is_err());
    }

    #[test]
    fn cache_receipt_headers_separate_both_tiers() {
        for (tier, five, hour) in [
            (Tier::FiveMinutes, "2560", "0"),
            (Tier::OneHour, "0", "2560"),
        ] {
            let mut response = ().into_response();
            Receipt {
                read: 0,
                write: 2560,
                tier,
            }
            .headers(&mut response);
            assert_eq!(response.headers()["msh-usage-cache-write-tokens-5m"], five);
            assert_eq!(response.headers()["msh-usage-cache-write-tokens-1h"], hour);
        }
    }
}
