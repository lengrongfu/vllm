// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Token-identity channel boundaries without parsing tool arguments again.

use std::ops::Range;

use vllm_tokenizer::DecodedTextScope;

use super::{CLOSE, KimiK3Mode, OPEN, SEP, SpecialTokens};

#[derive(Clone, Copy)]
enum Channel {
    Idle,
    PrefilledReasoning,
    Reasoning,
    Response,
    // Neither tools nor the epilogue can return to a visible response.
    Hidden,
}

pub(super) struct ContentScope {
    channel: Channel,
    open: u32,
    close: u32,
    sep: u32,
    end_of_msg: u32,
    body_start: usize,
    tag: Option<Tag>,
}

struct Tag {
    opening: bool,
    start: usize,
    name_start: usize,
}

impl ContentScope {
    pub(super) fn new(mode: &KimiK3Mode, tokens: &SpecialTokens) -> Self {
        Self {
            channel: match mode {
                KimiK3Mode::Idle => Channel::Idle,
                KimiK3Mode::PrefilledReasoning => Channel::PrefilledReasoning,
                KimiK3Mode::Reasoning => Channel::Reasoning,
                KimiK3Mode::Response => Channel::Response,
                _ => Channel::Hidden,
            },
            open: tokens.open.id,
            close: tokens.close.id,
            sep: tokens.sep.id,
            end_of_msg: tokens.end_of_msg.id,
            body_start: 0,
            tag: None,
        }
    }

    fn visible(&self) -> bool {
        matches!(self.channel, Channel::Idle | Channel::Response)
    }

    /// Recognize only transitions the full parser accepts in this channel.
    fn transition(&self, opening: bool, name: &str) -> Option<Channel> {
        use Channel::*;
        match (self.channel, opening, name) {
            (Idle | PrefilledReasoning, true, "think") => Some(Reasoning),
            (Idle | PrefilledReasoning, true, "response") => Some(Response),
            (Idle | Response, true, "tools") => Some(Hidden),
            (Reasoning | PrefilledReasoning, false, "think") => Some(Idle),
            (Response, false, "response") | (Idle | Response, false, "message") => Some(Hidden),
            _ => None,
        }
    }
}

impl DecodedTextScope for ContentScope {
    fn advance(&mut self, token_id: u32, output: &str, new_bytes: usize) -> Option<Range<usize>> {
        if matches!(self.channel, Channel::Hidden) {
            return None;
        }
        if token_id == self.end_of_msg {
            self.channel = Channel::Hidden;
            return None;
        }
        if token_id == self.sep {
            if let Some(tag) = self.tag.take() {
                let name_end = output.len().saturating_sub(SEP.len());
                if let Some(name) = output.get(tag.name_start..name_end)
                    && let Some(channel) = self.transition(tag.opening, name)
                {
                    self.channel = channel;
                }
                // Actual control-token headers are never a stop region, even
                // when a malformed header falls through the output parser.
                self.body_start = output.len();
            }
        } else if token_id == self.open || token_id == self.close {
            // Dedicated marker tokens decode atomically; an ordinary spelling
            // of the same marker never enters this branch.
            let marker = if token_id == self.open { OPEN } else { CLOSE };
            if new_bytes >= marker.len() && output.ends_with(marker) {
                self.tag = Some(Tag {
                    opening: token_id == self.open,
                    start: output.len() - marker.len(),
                    name_start: output.len(),
                });
            }
        }
        self.visible()
            .then(|| self.body_start..self.tag.as_ref().map_or(output.len(), |tag| tag.start))
    }
}
