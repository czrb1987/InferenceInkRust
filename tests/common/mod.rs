//! A scripted engine and a byte-level codec: no GPU, no checkpoint.
#![allow(dead_code)]

use anyhow::Result;
use inkling::chat::Message;
use inkling::generate::{Markers, Step, TokenEngine, Vocab};
use inkling::server::TextCodec;

pub const MESSAGE_MODEL: u32 = 256;
pub const THINKING: u32 = 257;
pub const TEXT: u32 = 258;
pub const END_MESSAGE: u32 = 259;
pub const EOS: u32 = 260;
pub const OTHER_SPECIAL: u32 = 261;
pub const INVOKE: u32 = 262;

pub const MARKERS: Markers = Markers {
    message_model: MESSAGE_MODEL,
    content_thinking: THINKING,
    content_text: TEXT,
    content_invoke: INVOKE,
    end_message: END_MESSAGE,
};

/// Token ids below 256 are bytes, the rest are special.
pub struct ByteCodec;

impl Vocab for ByteCodec {
    fn decode(&self, ids: &[u32]) -> Result<String> {
        let bytes: Vec<u8> = ids.iter().filter(|&&i| i < 256).map(|&i| i as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn is_special(&self, id: u32) -> bool {
        id >= 256
    }
}

impl TextCodec for ByteCodec {
    fn prompt(&self, messages: &[Message]) -> Result<Vec<u32>> {
        let mut text = String::new();
        for m in messages {
            text.push_str(&format!("{}:{}\n", m.role, m.content));
        }
        Ok(text.bytes().map(u32::from).collect())
    }
}

pub fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

/// The model's usual shape: a thinking message, then a text message.
pub fn reply(reasoning: &str, answer: &str) -> Vec<u32> {
    let mut ids = vec![MESSAGE_MODEL, THINKING];
    ids.extend(bytes(reasoning));
    ids.extend([END_MESSAGE, MESSAGE_MODEL, TEXT]);
    ids.extend(bytes(answer));
    ids.extend([END_MESSAGE, EOS]);
    ids
}

/// Replays `script` one token per step; sampling sees a one-hot logit row.
pub struct ScriptedEngine {
    pub script: Vec<u32>,
    pub context: usize,
    pub fed: Vec<u32>,
    pub steps: usize,
    pub resets: usize,
    pub vocab: usize,
    /// The restore point: what `fed` held and the position in the script (a reset starts the
    /// script over, so a rewind returns to where it was).
    pub mark: Option<(Vec<u32>, usize)>,
    pub marks: usize,
    pub rewinds: usize,
}

impl ScriptedEngine {
    pub fn new(script: Vec<u32>) -> Self {
        Self {
            script,
            context: 4096,
            fed: Vec::new(),
            steps: 0,
            resets: 0,
            vocab: 512,
            mark: None,
            marks: 0,
            rewinds: 0,
        }
    }
}

impl TokenEngine for ScriptedEngine {
    fn reset(&mut self) -> Result<()> {
        self.fed.clear();
        self.steps = 0;
        self.resets += 1;
        self.mark = None;
        Ok(())
    }

    fn mark(&mut self) -> Result<()> {
        self.mark = Some((self.fed.clone(), self.steps));
        self.marks += 1;
        Ok(())
    }

    fn rewind_to_mark(&mut self) -> Result<()> {
        let Some(mark) = &self.mark else {
            anyhow::bail!("no restore point");
        };
        self.fed = mark.0.clone();
        self.steps = mark.1;
        self.rewinds += 1;
        Ok(())
    }

    fn feed(&mut self, token: u32) -> Result<()> {
        self.fed.push(token);
        Ok(())
    }

    fn step(&mut self, token: u32, logits: bool) -> Result<Step> {
        self.fed.push(token);
        let next = self.script.get(self.steps).copied().unwrap_or(EOS);
        self.steps += 1;
        let logits = logits.then(|| {
            let mut row = vec![0.0; self.vocab];
            row[next as usize] = 50.0;
            row
        });
        Ok(Step {
            token: next,
            logits,
        })
    }

    fn context(&self) -> usize {
        self.context
    }

    fn position(&self) -> Option<usize> {
        Some(self.fed.len())
    }

    fn marked_position(&self) -> Option<usize> {
        self.mark.as_ref().map(|m| m.0.len())
    }
}
