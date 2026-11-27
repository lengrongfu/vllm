// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Release-local Kimi-K3 video adapter for the chunk-level engine contract
//! introduced by DaoCloud #76. The pinned llm-multimodal K3 spec is image-only.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use llm_multimodal::{
    EncoderFieldLayouts, FieldLayout, FrameSampling, MediaContentPart, Modality,
    ModelProcessorSpec, ModelSpecificValue, MultiModalError, PreProcessorConfig, PromptReplacement,
    TokenId, VideoClip, VideoFetchConfig, VisionPreProcessor, types::PlaceholderRange,
    vision::processors::KimiK3Processor,
};
use serde_json::{Value, json};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

use super::{
    KIMI_K3_VIDEO_MARKER, MultimodalModelContext, MultimodalModelInfo, PreparedMedia,
    ResolvedMultimodalSpec, ResolvedPlaceholder, VisionModalitySupport, video::build_video_item,
};
use crate::error::{Result, bail_multimodal, multimodal};

pub(super) fn resolve_lane(
    context: &MultimodalModelContext,
    raw: &'static dyn ModelProcessorSpec,
    config: PreProcessorConfig,
) -> Result<VisionModalitySupport> {
    let metadata = context.metadata();
    let begin = metadata.token_id("<|media_begin|>")? as u32;
    let pad = metadata.config_token_id("media_placeholder_token_id")? as u32;
    if metadata.token_id("<|media_pad|>")? as u32 != pad {
        bail_multimodal!("Kimi-K3 media pad token does not match model config");
    }
    // Resolve the same trusted marker the native renderer emits. A distinct
    // marker is necessary because both image and video embed with media_pad.
    let marker_token_ids = context.tokenizer().encode(KIMI_K3_VIDEO_MARKER, false)?;
    if marker_token_ids != vec![begin, pad] {
        bail_multimodal!("Kimi-K3 video marker does not resolve to structural tokens");
    }
    let spec = ResolvedMultimodalSpec {
        raw,
        modality: Modality::Video,
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("video_grid_thws"),
            HashMap::from([("video_grid_thws".to_owned(), FieldLayout::Batched)]),
        ),
        keep_on_cpu_keys: HashSet::from(["video_grid_thws".to_owned()]),
        encoder_input_key: Some("video_pixel_values".to_owned()),
    };
    let processor = Arc::new(KimiK3Processor::from_preprocessor_config(&config));
    Ok(VisionModalitySupport {
        spec,
        placeholder: ResolvedPlaceholder {
            token: KIMI_K3_VIDEO_MARKER.to_owned(),
            marker_token_ids,
            embed_token_id: pad,
        },
        processor,
        config,
    })
}

fn media_value<'a>(config: &'a PreProcessorConfig, key: &str) -> Option<&'a Value> {
    config
        .extra
        .get(key)
        .or_else(|| config.extra.get("media_proc_cfg").and_then(|cfg| cfg.get(key)))
}

fn media_usize(config: &PreProcessorConfig, key: &str) -> Option<usize> {
    media_value(config, key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn video_fetch_config(config: &PreProcessorConfig, fps: Option<f64>) -> Result<VideoFetchConfig> {
    let sample_fps = fps
        .or_else(|| media_value(config, "sample_fps").and_then(Value::as_f64))
        .unwrap_or(8.0);
    if !sample_fps.is_finite() || sample_fps <= 0.0 {
        return Err(crate::error::Error::UnsupportedMultimodalContent(
            "invalid Kimi-K3 video FPS",
        ));
    }
    let mut fetch = VideoFetchConfig {
        sample_fps,
        min_frames: 1,
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    if let Some(cap) = media_usize(config, "max_num_frames_each_video") {
        if cap == 0 {
            bail_multimodal!("Kimi-K3 video frame cap must be positive");
        }
        fetch.max_frames = fetch.max_frames.min(cap);
    }
    Ok(fetch)
}

const DECODE_BUDGET: &str = "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES";
const PREPROCESS_BUDGET: &str = "VLLM_MAX_MEDIA_PREPROCESSING_BYTES";
const DEFAULT_BUDGET: usize = 715_827_880;

#[derive(Clone, Copy)]
struct ByteBudget {
    used: usize,
    limit: usize,
    knob: &'static str,
}

impl ByteBudget {
    fn from_env(knob: &'static str) -> Result<Self> {
        let limit = std::env::var(knob)
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()
            .map_err(|e| multimodal!("invalid {knob}: {e}"))?
            .unwrap_or(DEFAULT_BUDGET);
        Ok(Self {
            used: 0,
            limit,
            knob,
        })
    }

    fn charge(&mut self, bytes: usize) -> Result<()> {
        let used = self
            .used
            .checked_add(bytes)
            .ok_or_else(|| multimodal!("{} byte count overflow", self.knob))?;
        if self.limit != 0 && used > self.limit {
            return Err(llm_multimodal::TransformError::DecodedTooLarge {
                bytes: used,
                limit: self.limit,
                knob: self.knob,
            }
            .into());
        }
        self.used = used;
        Ok(())
    }

    // The image patchifier emits f32 patches even when the wire dtype is
    // narrower. Count the full FP32 payload for every chunk, across clips.
    fn charge_patches(
        &mut self,
        frames: usize,
        tokens: usize,
        merge: usize,
        patch: usize,
    ) -> Result<()> {
        let bytes = [
            frames,
            tokens,
            merge,
            merge,
            patch,
            patch,
            3,
            size_of::<f32>(),
        ]
        .into_iter()
        .try_fold(1usize, |a, b| a.checked_mul(b))
        .ok_or_else(|| multimodal!("Kimi-K3 video patch byte count overflow"))?;
        self.charge(bytes)
    }
}

/// Keep the generic connector's per-clip decode bounds and network policy,
/// but avoid its tracker adapter's MiniMax-only FPS interval. Process source
/// clips sequentially: only one decoded clip and one chunk's f32 tensor are
/// retained at a time. The cumulative decoded-byte check below is after
/// each decode; the connector still bounds each individual allocation.
pub(super) async fn fetch_and_prepare(
    info: &MultimodalModelInfo,
    parts: Vec<MediaContentPart>,
    model_dtype: ModelDtype,
) -> Result<PreparedMedia> {
    use llm_multimodal::MediaSource;

    let support = info
        .video
        .as_ref()
        .ok_or_else(|| multimodal!("Kimi-K3 video lane is not resolved"))?;
    let mut result = PreparedMedia {
        modality: Modality::Video,
        placeholder: support.placeholder.clone(),
        replacements: Vec::with_capacity(parts.len()),
        items: Vec::new(),
    };
    let mut decoded_budget = ByteBudget::from_env(DECODE_BUDGET)?;
    let mut preprocess_budget = ByteBudget::from_env(PREPROCESS_BUDGET)?;
    for part in parts {
        let (source, uuid, fps) = match part {
            MediaContentPart::VideoUrl {
                url,
                uuid,
                fps,
                max_long_side_pixel: None,
            } => {
                let source = if url.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("data:")) {
                    MediaSource::DataUrl(url)
                } else {
                    MediaSource::Url(url)
                };
                (source, uuid, fps)
            }
            MediaContentPart::VideoData { data, uuid, .. } => {
                (MediaSource::InlineBytes(data), uuid, None)
            }
            _ => {
                return Err(crate::error::Error::UnsupportedMultimodalContent(
                    "Kimi-K3 video options",
                ));
            }
        };
        let cfg = video_fetch_config(&support.config, fps)?;
        let clip = info
            .media_connector
            .fetch_video(source, cfg)
            .await
            .map_err(MultiModalError::from)?;
        let bytes = if let Some(rgb) = clip.rgb_video() {
            rgb.data.len()
        } else {
            clip.frames.iter().try_fold(0usize, |total, frame| {
                total
                    .checked_add(frame.as_bytes().len())
                    .ok_or_else(|| multimodal!("Kimi-K3 decoded video byte count overflow"))
            })?
        };
        decoded_budget.charge(bytes)?;
        let mut prepared = prepare_with_budget(
            &info.context,
            support,
            vec![clip],
            vec![uuid],
            model_dtype,
            &mut preprocess_budget,
        )
        .await?;
        result.replacements.append(&mut prepared.replacements);
        result.items.append(&mut prepared.items);
    }
    Ok(result)
}

fn timestamp(seconds: f64, mode: &str) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round_ties_even() as u64;
    let hours = ms / 3_600_000;
    let minutes = ms / 60_000 % 60;
    let secs = ms / 1000 % 60;
    let millis = ms % 1000;
    match mode {
        "hh:mm:ss" => format!("{hours:02}:{minutes:02}:{secs:02}"),
        "mm:ss.fff" => format!("{:02}:{secs:02}.{millis:03}", ms / 60_000),
        _ => format!("{hours:02}:{minutes:02}:{secs:02}.{millis:03}"),
    }
}

fn frame_seconds(clip: &VideoClip, index: usize) -> f64 {
    if let Some(sampling) = &clip.sampling {
        if sampling.source_fps.is_finite() && sampling.source_fps > 0.0 {
            if let Some(&frame_index) = sampling.frame_indices.get(index) {
                return frame_index as f64 / sampling.source_fps;
            }
        }
    }
    if clip.sample_fps.is_finite() && clip.sample_fps > 0.0 {
        index as f64 / clip.sample_fps
    } else {
        index as f64
    }
}

fn chunk_config(config: &PreProcessorConfig, count: usize) -> Result<PreProcessorConfig> {
    // Reuse the exact MoonViT per-frame resize, pad, normalize, patchify
    // pipeline; K3's video budget is divided over the entire sampled clip.
    if count == 0 {
        bail_multimodal!("Kimi-K3 video has no sampled frames");
    }
    let image_limit = media_usize(config, "in_patch_limit").unwrap_or(65536);
    let mut limit = media_usize(config, "in_patch_limit_each_frame")
        .filter(|&v| v > 0)
        .unwrap_or(image_limit);
    if let Some(total) = media_usize(config, "in_patch_limit_video") {
        limit = limit.min(((total as f64 / count as f64).round_ties_even() as usize).max(1));
    }
    if limit == 0 {
        bail_multimodal!("Kimi-K3 video patch budget must be positive");
    }
    let mut config = config.clone();
    // PreProcessorConfig::from_value already lifts Kimi's shared image
    // settings. Do not serialize/reparse the config or overwrite explicit
    // processor overrides with stale nested settings.
    if config.merge_size.is_none() {
        if let Some(value) = media_value(&config, "merge_kernel_size") {
            let merge = value
                .as_u64()
                .or_else(|| {
                    value.as_array().and_then(|dims| {
                        let first = dims.first()?.as_u64()?;
                        (dims.len() == 2 && dims[1].as_u64() == Some(first)).then_some(first)
                    })
                })
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| multimodal!("invalid Kimi-K3 spatial merge kernel"))?;
            config.merge_size = Some(merge);
        }
    }
    config.extra.insert("in_patch_limit".to_owned(), json!(limit));
    Ok(config)
}

pub(super) async fn prepare(
    context: &MultimodalModelContext,
    support: &VisionModalitySupport,
    clips: Vec<Arc<VideoClip>>,
    uuids: Vec<Option<String>>,
    model_dtype: ModelDtype,
) -> Result<PreparedMedia> {
    let mut budget = ByteBudget::from_env(PREPROCESS_BUDGET)?;
    prepare_with_budget(context, support, clips, uuids, model_dtype, &mut budget).await
}

async fn prepare_with_budget(
    context: &MultimodalModelContext,
    support: &VisionModalitySupport,
    clips: Vec<Arc<VideoClip>>,
    uuids: Vec<Option<String>>,
    model_dtype: ModelDtype,
    budget: &mut ByteBudget,
) -> Result<PreparedMedia> {
    if clips.len() != uuids.len() {
        bail_multimodal!("Kimi-K3 video UUID count mismatch");
    }
    let metadata = context.metadata();
    let begin = metadata.token_id("<|media_begin|>")?;
    let content = metadata.token_id("<|media_content|>")?;
    let end = metadata.token_id("<|media_end|>")?;
    let pad = support.placeholder.embed_token_id as TokenId;
    let chunk_size = media_usize(&support.config, "temporal_merge_kernel_size").unwrap_or(4);
    if chunk_size == 0 {
        bail_multimodal!("Kimi-K3 temporal merge size must be positive");
    }
    let mode = media_value(&support.config, "timestamp_mode")
        .and_then(Value::as_str)
        .unwrap_or("hh:mm:ss.fff")
        .to_owned();
    let fixed_tokens = media_usize(&support.config, "fixed_output_tokens");
    let max_frames = media_usize(&support.config, "max_num_frames_each_video");
    let mut replacements = Vec::with_capacity(clips.len());
    let mut items = Vec::new();

    for (clip, uuid) in clips.into_iter().zip(uuids) {
        let config = support.config.clone();
        let support = support.clone();
        let mut clip_budget = *budget;
        // All frame conversion and MoonViT preprocessing stays off async workers.
        let (chunks, charged) = tokio::task::spawn_blocking(move || -> Result<_> {
            let rgb_refs = clip.rgb_video().map(|rgb| rgb.frame_refs()).transpose()
                .map_err(|e| multimodal!("{e}"))?;
            let frame_count = rgb_refs.as_ref().map_or(clip.frames.len(), Vec::len);
            if frame_count == 0 {
                bail_multimodal!("Kimi-K3 video sampling returned no frames");
            }
            // The decoder applies the cap before allocation. Never sample a
            // second time: prompt stamps and cache identity must refer to
            // exactly the decoded frame indices.
            if max_frames.is_some_and(|cap| frame_count > cap) {
                bail_multimodal!("Kimi-K3 decoded frame count exceeds configured cap");
            }
            let count = frame_count;
            let indices: Vec<usize> = (0..count).collect();
            let config = chunk_config(&config, count)?;
            let processor = KimiK3Processor::from_preprocessor_config(&config);
            let mut chunks = Vec::new();
            for (chunk_index, indices) in indices.chunks(chunk_size).enumerate() {
                // Materialize only this chunk's RGB frames, not the full clip.
                let owned_frames = if let Some(refs) = &rgb_refs {
                    indices.iter().map(|&i| {
                        let frame = &refs[i];
                        ::image::RgbImage::from_raw(frame.width, frame.height, frame.data.to_vec())
                            .map(::image::DynamicImage::ImageRgb8)
                            .ok_or_else(|| multimodal!("invalid Kimi-K3 RGB frame"))
                    }).collect::<Result<Vec<_>>>()?
                } else {
                    Vec::new()
                };
                let frame_refs = if rgb_refs.is_some() {
                    owned_frames.iter().collect::<Vec<_>>()
                } else {
                    indices.iter().map(|&i| &clip.frames[i]).collect::<Vec<_>>()
                };
                if frame_refs.iter().any(|frame| frame.width() != frame_refs[0].width() || frame.height() != frame_refs[0].height()) {
                    bail_multimodal!("Kimi-K3 video chunk contains inconsistent frame dimensions");
                }
                let spatial_tokens = processor.calculate_num_tokens(frame_refs[0].width(), frame_refs[0].height())?;
                if spatial_tokens == 0 || fixed_tokens.is_some_and(|n| n != spatial_tokens) {
                    bail_multimodal!("Kimi-K3 video fixed output tokens disagree with spatial grid");
                }
                clip_budget.charge_patches(indices.len(), spatial_tokens, processor.merge_size(), processor.patch_size())?;
                let mut output = processor.preprocess(&frame_refs)?;
                let grid = match output.model_specific.remove("grid_thws") {
                    Some(ModelSpecificValue::IntTensor { data, shape })
                        if shape == [indices.len(), 3] && data.len() == 3 * indices.len() => data,
                    _ => bail_multimodal!("Kimi-K3 video preprocessing returned an invalid grid"),
                };
                let (height, width) = (grid[1], grid[2]);
                if grid.chunks_exact(3).any(|row| row != [1, height, width]) {
                    bail_multimodal!("Kimi-K3 video frame grids disagree");
                }
                let tokens = spatial_tokens;
                if output.feature_token_counts.len() != indices.len()
                    || output.feature_token_counts.iter().any(|&n| n != tokens)
                    || height <= 0 || width <= 0
                {
                    bail_multimodal!("Kimi-K3 video encoder token geometry disagrees");
                }
                output.model_specific.clear();
                output.model_specific.insert("video_grid_thws".to_owned(),
                    ModelSpecificValue::int_2d(vec![indices.len() as i64, height, width], 1, 3));
                output.feature_token_counts = vec![tokens];
                output.item_sizes.truncate(1);
                let seconds = frame_seconds(&clip, indices[0]);
                // Include the actual sampling and global resize budget in the
                // content identity, as the same URL can yield different grids.
                let source_indices: Vec<_> = indices.iter().map(|&i| {
                    clip.sampling.as_ref().and_then(|s| s.frame_indices.get(i).copied()).unwrap_or(i)
                }).collect();
                let source_fps = clip.sampling.as_ref().map(|s| s.source_fps).unwrap_or(clip.sample_fps);
                let patch_budget = config.get_extra::<usize>("in_patch_limit").unwrap_or_default();
                let plan = format!("{count}:{chunk_index}:{source_indices:?}:{height}:{width}:{source_fps}:{patch_budget}");
                let identity = format!("kimi-k3-video:{}:{plan}", clip.hash);
                let chunk_uuid = uuid.as_ref().map(|id| format!("{id}-k3-{plan}"));
                let item = build_video_item(&support, output, identity, chunk_uuid, model_dtype)?;
                chunks.push((item, tokens, seconds));
            }
            Ok((chunks, clip_budget))
        }).await.map_err(|e| multimodal!("Kimi-K3 video preprocessing task failed: {e}"))??;
        *budget = charged;

        let mut sequence = Vec::new();
        let mut spans = Vec::new();
        for (item, tokens, seconds) in chunks {
            sequence.extend(metadata.encode_plain("kimi_k3", &timestamp(seconds, &mode))?);
            sequence.push(begin);
            sequence.extend(metadata.encode_plain("kimi_k3", "video")?);
            sequence.push(content);
            spans.push(PlaceholderRange {
                offset: sequence.len(),
                length: tokens,
            });
            sequence.extend(std::iter::repeat_n(pad, tokens));
            sequence.push(end);
            items.push(item);
        }
        replacements.push(
            PromptReplacement::sequence(Modality::Video, KIMI_K3_VIDEO_MARKER, sequence)
                .with_feature_ranges(spans),
        );
    }
    Ok(PreparedMedia {
        modality: Modality::Video,
        placeholder: support.placeholder.clone(),
        replacements,
        items,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_formats_match_python() {
        assert_eq!(timestamp(3661.125, "hh:mm:ss.fff"), "01:01:01.125");
        assert_eq!(timestamp(3661.125, "hh:mm:ss"), "01:01:01");
        assert_eq!(timestamp(3661.125, "mm:ss.fff"), "61:01.125");
    }

    #[test]
    fn native_kimi_video_fetch_config_accepts_eight_fps_and_caps_before_decode() {
        let config = PreProcessorConfig::from_value(json!({
            "media_proc_cfg": {"sample_fps": 8.0, "max_num_frames_each_video": 16}
        }))
        .unwrap();
        let fetch = video_fetch_config(&config, None).unwrap();
        assert_eq!(fetch.sample_fps, 8.0);
        assert_eq!(fetch.max_frames, 16);
        assert_eq!(fetch.min_frames, 1);
        assert!(video_fetch_config(&config, Some(f64::NAN)).is_err());
    }

    #[test]
    fn cumulative_patch_budget_rejects_before_next_chunk() {
        let mut budget = ByteBudget {
            used: 0,
            limit: 200_000,
            knob: PREPROCESS_BUDGET,
        };
        // 4 frames, 4 spatial tokens, 2x2 merge, 14x14 patches, RGB f32.
        budget.charge_patches(4, 4, 2, 14).unwrap();
        assert_eq!(budget.used, 150_528);
        assert!(budget.charge_patches(4, 4, 2, 14).is_err());
        assert_eq!(budget.used, 150_528);
        assert!(budget.charge_patches(usize::MAX, 4, 2, 14).is_err());
    }

    #[test]
    fn budget_is_per_source_video_not_per_chunk() {
        let cfg = PreProcessorConfig::from_value(json!({
            "media_proc_cfg": {
                "in_patch_limit": 65536,
                "in_patch_limit_each_frame": 4096,
                "in_patch_limit_video": 16384
            }
        }))
        .unwrap();
        assert_eq!(
            chunk_config(&cfg, 16).unwrap().get_extra::<usize>("in_patch_limit"),
            Some(1024)
        );
        assert_eq!(
            chunk_config(&cfg, 2).unwrap().get_extra::<usize>("in_patch_limit"),
            Some(4096)
        );
        let mut override_cfg = cfg.clone();
        override_cfg.extra.insert("in_patch_limit_each_frame".to_owned(), json!(512));
        assert_eq!(
            chunk_config(&override_cfg, 16).unwrap().get_extra::<usize>("in_patch_limit"),
            Some(512)
        );
        assert!(chunk_config(&cfg, 0).is_err());
    }
}
