// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
use std::time::Duration;

use axum::http::HeaderMap;
use axum::response::Response;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::time::{sleep, timeout};
use uuid::Uuid;
use vllm_engine_core_client::protocol::sampling::CacheRetention;

use super::types::ChatCompletionRequest;
use crate::cache_receipt::{
    HANDOFF, Handoff, SIGNING_DOMAIN, WireReceipt, encode, now, receipt_key, verify,
};
use crate::error::{ApiError, invalid_request, server_error};
use crate::routes::openai::utils::types::{PromptTokenUsageInfo, Usage};
use crate::state::AppState;

const LEGACY_HANDOFF: &str = "kimi_cache_receipt_v1";
const LEGACY_SIGNING_DOMAIN: &str = "kimi-pd-receipt-v1";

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

impl From<Receipt> for WireReceipt {
    fn from(receipt: Receipt) -> Self {
        Self {
            read: receipt.read,
            write: receipt.write,
            ttl_ms: receipt.tier.millis(),
        }
    }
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
        Self::parse_with_key(body, headers, request_id, receipt_key)
    }

    fn parse_with_key(
        body: &mut ChatCompletionRequest,
        headers: &HeaderMap,
        request_id: &str,
        key: impl FnOnce() -> Result<String, ApiError>,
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
        let (handoff, legacy) =
            kv.map(|k| (k.remove(HANDOFF), k.remove(LEGACY_HANDOFF))).unwrap_or_default();
        let legacy_format = legacy.is_some();
        let incoming = match (consumer, handoff, legacy) {
            (true, Some(v), None) | (true, None, Some(v)) => {
                let invalid = || invalid_request!("Invalid prefill cache receipt");
                let key = key()?;
                let receipt: WireReceipt = if legacy_format {
                    let old: Handoff<Receipt> = serde_json::from_value(v).map_err(|_| invalid())?;
                    verify(old, &key, LEGACY_SIGNING_DOMAIN, &binding, now()?)?.into()
                } else {
                    let new = serde_json::from_value(v).map_err(|_| invalid())?;
                    verify(new, &key, SIGNING_DOMAIN, &binding, now()?)?
                };
                if receipt.ttl_ms != tier.millis() {
                    return Err(invalid());
                }
                Some(Receipt {
                    read: receipt.read,
                    write: receipt.write,
                    tier,
                })
            }
            (false, None, None) => None,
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
        self.incoming.map(|_| format!("pd-decode-v1:{}", self.writer))
    }

    pub async fn sampling(&self, state: &AppState) -> Result<Option<CacheRetention>, ApiError> {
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
            .call_utility_consensus::<bool, _>("supports_cache_ttl", ())
            .await
            .map_err(|_| ApiError::service_unavailable("Cannot query cache retention provider"))?;
        if !supported {
            return Err(invalid_request!(
                "Explicit cache TTL requires exactly one prefill retention provider"
            ));
        }
        Ok(Some(CacheRetention {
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
                    .call_utility("cache_receipt", (&self.writer,))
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
            .call_utility::<Option<Value>, _>("cache_receipt", (&self.writer, true))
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
            transfer.insert(
                HANDOFF.into(),
                encode(
                    &receipt_key()?,
                    SIGNING_DOMAIN,
                    &self.binding,
                    WireReceipt::from(receipt),
                    now()?,
                )?,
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
    fn decode_accepts_generic_and_legacy_signed_receipts() {
        let key = "test-secret-for-prefill-and-decode-only";
        let options = json!({"prompt_cache_options":{"ttl":"5m"}});
        let producer = Retention::parse(&mut chat(options.clone()), &HeaderMap::new(), "id")
            .unwrap()
            .unwrap();
        let receipt = Receipt {
            read: 13,
            write: 21,
            tier: Tier::FiveMinutes,
        };
        let issued = now().unwrap();
        let new_value = encode(
            key,
            SIGNING_DOMAIN,
            &producer.binding,
            WireReceipt::from(receipt),
            issued,
        )
        .unwrap();
        let old_value = encode(
            key,
            LEGACY_SIGNING_DOMAIN,
            &producer.binding,
            receipt,
            issued,
        )
        .unwrap();
        let check = |fields: Value| {
            let mut body = chat(options.clone());
            let mut kv = json!({"do_remote_prefill":true});
            kv.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
            body.kv_transfer_params = serde_json::from_value(kv).unwrap();
            Retention::parse_with_key(&mut body, &HeaderMap::new(), "id", || Ok(key.into()))
                .map(|plan| plan.unwrap().incoming.unwrap())
        };
        for (name, value) in [(HANDOFF, &new_value), (LEGACY_HANDOFF, &old_value)] {
            let decoded = check(json!({(name):value})).unwrap();
            assert_eq!((decoded.read, decoded.write), (13, 21));
        }
        assert!(check(json!({(HANDOFF):new_value,(LEGACY_HANDOFF):old_value})).is_err());
        let mut altered = new_value;
        altered["receipt"]["write"] = json!(22);
        assert!(check(json!({(HANDOFF):altered})).is_err());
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
