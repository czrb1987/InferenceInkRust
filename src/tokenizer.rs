//! Byte-level BPE tokenizer backed by the checkpoint's `tokenizer.json`.

use anyhow::{anyhow, Context, Result};
use std::collections::HashSet;
use std::path::Path;
use tokenizers::Tokenizer as Inner;

pub struct Tokenizer {
    inner: Inner,
    special: HashSet<u32>,
}

impl Tokenizer {
    /// Loads `tokenizer.json` from the checkpoint directory `dir`.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let inner = Inner::from_file(&path)
            .map_err(|e| anyhow!("{e}"))
            .with_context(|| format!("loading {}", path.display()))?;
        let special = inner
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, token)| token.special)
            .map(|(id, _)| id)
            .collect();
        Ok(Self { inner, special })
    }

    /// Token ids for `text`. Special tokens written in the text are recognised;
    /// no BOS/EOS is added (the chat template supplies all framing).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))
            .context("encoding text")?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Text for `ids`, with special tokens kept verbatim.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| anyhow!("{e}"))
            .context("decoding ids")
    }
}

impl Tokenizer {
    /// Id of the (special or ordinary) token whose text is exactly `token`.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Whether `id` is a special token (framing, never part of the text).
    pub fn is_special(&self, id: u32) -> bool {
        self.special.contains(&id)
    }
}
