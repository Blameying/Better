use better_protocol::MeterSnapshot;
use better_providers::Usage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::TokenPrice;

/// Strip trailing dated snapshot suffixes (`-YYYYMMDD` or `-YYYY-MM-DD`) from provider model IDs
/// such as `claude-sonnet-4-5-20250929` or `gpt-4o-2024-11-20`.
fn strip_date_suffix(s: &str) -> &str {
    let bytes = s.as_bytes();
    // `-YYYY-MM-DD` (11 bytes)
    if bytes.len() > 11
        && bytes[bytes.len() - 11] == b'-'
        && bytes[bytes.len() - 6] == b'-'
        && bytes[bytes.len() - 3] == b'-'
        && bytes[bytes.len() - 10..bytes.len() - 6]
            .iter()
            .all(|b| b.is_ascii_digit())
        && bytes[bytes.len() - 5..bytes.len() - 3]
            .iter()
            .all(|b| b.is_ascii_digit())
        && bytes[bytes.len() - 2..]
            .iter()
            .all(|b| b.is_ascii_digit())
    {
        return &s[..bytes.len() - 11];
    }
    // `-YYYYMMDD` (9 bytes)
    if bytes.len() > 9
        && bytes[bytes.len() - 9] == b'-'
        && bytes[bytes.len() - 8..].iter().all(|b| b.is_ascii_digit())
    {
        return &s[..bytes.len() - 9];
    }
    s
}

/// Built-in pricing & context-window table (USD per token).
pub struct PricingTable;

impl PricingTable {
    pub fn per_million(inp: f64, cached: f64, write: f64, out: f64) -> TokenPrice {
        TokenPrice {
            input: inp / 1e6,
            cached_input: cached / 1e6,
            cache_write: Some(write / 1e6),
            output: out / 1e6,
            long_above: None,
            long_input: None,
            long_cached_input: None,
            long_output: None,
        }
    }

    pub fn base_model(model: &str) -> String {
        let stripped = model
            .split('@')
            .next()
            .unwrap_or(model)
            .rsplit('/')
            .next()
            .unwrap_or(model)
            .split(':')
            .next()
            .unwrap_or(model)
            .to_ascii_lowercase();
        let trimmed = strip_date_suffix(&stripped);
        for family in [
            "deepseek-",
            "claude-",
            "gemini-",
            "gpt-",
            "kimi-",
            "qwen",
            "glm-",
            "minimax-",
            "grok-",
        ] {
            if let Some(idx) = trimmed.find(family) {
                return trimmed[idx..].to_string();
            }
        }
        trimmed.to_string()
    }

    pub fn lookup(model: &str) -> Option<TokenPrice> {
        let base = Self::base_model(model);
        let p = match base.as_str() {
            // DeepSeek
            "deepseek-chat" | "deepseek-reasoner" => Self::per_million(0.15, 0.003, 0.15, 0.60),
            "deepseek-v4-pro" => Self::per_million(0.66, 0.022, 0.66, 1.98),
            "deepseek-flash" | "deepseek-v4-flash" | "deepseek-v4.1-flash" => {
                Self::per_million(0.15, 0.003, 0.15, 0.60)
            }
            // OpenAI
            "gpt-4o" => Self::per_million(2.50, 1.25, 2.50, 10.0),
            "gpt-4o-mini" => Self::per_million(0.15, 0.075, 0.15, 0.60),
            "gpt-4.1" => Self::per_million(2.00, 0.50, 2.00, 8.0),
            "gpt-4.1-mini" => Self::per_million(0.40, 0.10, 0.40, 1.60),
            "gpt-5" | "gpt-5.4" => Self::per_million(2.50, 0.25, 2.50, 15.0),
            "gpt-6-astra" => TokenPrice {
                long_above: Some(272_000),
                long_input: Some(20.0 / 1e6),
                long_cached_input: Some(2.0 / 1e6),
                long_output: Some(75.0 / 1e6),
                ..Self::per_million(10.0, 1.0, 12.5, 50.0)
            },
            "gpt-6-sol" | "gpt-6.1-sol" | "gpt-6.2-sol" => {
                Self::per_million(2.0, 0.20, 2.5, 10.0)
            }
            // Anthropic
            "claude-opus-4" => Self::per_million(15.0, 1.50, 18.75, 75.0),
            "claude-opus-5-5" => Self::per_million(4.0, 0.20, 5.0, 20.0),
            "claude-opus-4-6" | "claude-opus-4-5" | "claude-opus-5" => {
                Self::per_million(5.0, 0.50, 6.25, 25.0)
            }
            "claude-sonnet-4" | "claude-sonnet-4-6" | "claude-sonnet-4-5" => {
                Self::per_million(3.0, 0.30, 3.75, 15.0)
            }
            "claude-sonnet-5" | "claude-sonnet-5-5" => Self::per_million(2.0, 0.20, 2.5, 10.0),
            "claude-haiku-4-5" => Self::per_million(1.0, 0.10, 1.25, 5.0),
            // Gemini
            "gemini-2.5-pro" => Self::per_million(1.25, 0.125, 1.25, 10.0),
            "gemini-2.5-flash" => Self::per_million(0.30, 0.03, 0.30, 2.50),
            "gemini-4-neon" => Self::per_million(3.0, 0.15, 3.0, 15.0),
            "gemini-4-carbon" => Self::per_million(2.0, 0.10, 2.0, 10.0),
            _ => return None,
        };
        Some(p)
    }

    pub fn context_window(model: &str) -> Option<u64> {
        let base = Self::base_model(model);
        match base.as_str() {
            "deepseek-chat"
            | "deepseek-reasoner"
            | "deepseek-flash"
            | "deepseek-v4-pro"
            | "deepseek-v4-flash"
            | "deepseek-v4.1-flash" => Some(1_048_576),
            "gpt-4o" | "gpt-4o-mini" => Some(128_000),
            "gpt-4.1" | "gpt-4.1-mini" => Some(1_047_576),
            "gpt-5" | "gpt-5.4" => Some(400_000),
            "gpt-6-astra" | "gpt-6-sol" => Some(272_000),
            "gpt-6.1-sol" | "gpt-6.2-sol" => Some(500_000),
            "claude-haiku-4-5"
            | "claude-sonnet-4"
            | "claude-opus-4"
            | "claude-sonnet-4-5"
            | "claude-opus-4-5" => Some(200_000),
            "claude-sonnet-4-6"
            | "claude-opus-4-6"
            | "claude-opus-5"
            | "claude-sonnet-5"
            | "claude-opus-5-5"
            | "claude-sonnet-5-5" => Some(1_000_000),
            "gemini-2.5-pro" | "gemini-2.5-flash" | "gemini-4-neon" | "gemini-4-carbon" => {
                Some(1_048_576)
            }
            _ => None,
        }
    }
}

/// Persistent session counters stored in `.state/meta.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMeta {
    pub session_id: String,
    pub version: String,
    pub turn: u64,
    pub t0_s: f64,
    pub elapsed_s: f64,
    pub status: String,
    pub finish_summary: Option<String>,
    pub model_calls: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub last_context_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    pub tool_calls: u64,
    pub bash_calls: u64,
    pub transcript_edits: u64,
    pub transcript_sha: String,
    pub transcript_edit_pending: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_source: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub component_hits: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hook_hits: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default)]
    pub display_name_explicit: bool,
    #[serde(default)]
    pub user_message_count: u64,
    /// Up to 3 sanitized human prompt snippets persisted for clean turn-3 title refinement
    /// (avoiding scraping `[harness]` notes or system prompts from `transcript.items`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub title_seed_prompts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_from: Option<better_protocol::ForkOrigin>,
}

impl SessionMeta {
    pub fn new(session_id: String) -> Self {
        let now_s = now_secs();
        Self {
            session_id,
            version: env!("CARGO_PKG_VERSION").to_string(),
            turn: 0,
            t0_s: now_s,
            elapsed_s: 0.0,
            status: "running".to_string(),
            finish_summary: None,
            model_calls: 0,
            input_tokens: 0,
            cached_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            last_context_tokens: 0,
            cost_usd: 0.0,
            cost_known: true,
            tool_calls: 0,
            bash_calls: 0,
            transcript_edits: 0,
            transcript_sha: String::new(),
            transcript_edit_pending: false,
            harness_digest: None,
            harness_source: None,
            component_hits: BTreeMap::new(),
            hook_hits: BTreeMap::new(),
            display_name: None,
            display_name_explicit: false,
            user_message_count: 0,
            title_seed_prompts: Vec::new(),
            forked_from: None,
        }
    }

    pub fn record_usage_opts(
        &mut self,
        model: &str,
        fallback_model: Option<&str>,
        usage: &Usage,
        override_price: Option<&TokenPrice>,
        update_context_tokens: bool,
    ) -> Option<f64> {
        self.model_calls += 1;
        self.input_tokens += usage.input_tokens;
        self.cached_tokens += usage.cached_tokens;
        self.cache_write_tokens += usage.cache_write_tokens;
        self.output_tokens += usage.output_tokens;
        self.reasoning_tokens += usage.reasoning_tokens;
        if update_context_tokens {
            self.last_context_tokens = usage.input_tokens;
        }
        self.elapsed_s = (now_secs() - self.t0_s).max(0.0);

        let price = override_price
            .cloned()
            .or_else(|| PricingTable::lookup(model))
            .or_else(|| fallback_model.and_then(PricingTable::lookup));
        if let Some(pr) = price {
            let is_long = pr
                .long_above
                .is_some_and(|lim| usage.input_tokens > lim);
            let inp_rate = if is_long {
                pr.long_input.unwrap_or(pr.input)
            } else {
                pr.input
            };
            let cached_rate = if is_long {
                pr.long_cached_input.unwrap_or(pr.cached_input)
            } else {
                pr.cached_input
            };
            let write_rate = pr.cache_write.unwrap_or(inp_rate);
            let out_rate = if is_long {
                pr.long_output.unwrap_or(pr.output)
            } else {
                pr.output
            };

            let plain = usage
                .input_tokens
                .saturating_sub(usage.cached_tokens + usage.cache_write_tokens);
            let call_cost = plain as f64 * inp_rate
                + usage.cached_tokens as f64 * cached_rate
                + usage.cache_write_tokens as f64 * write_rate
                + usage.output_tokens as f64 * out_rate;
            self.cost_usd = ((self.cost_usd + call_cost) * 1e6).round() / 1e6;
            Some(call_cost)
        } else {
            self.cost_known = false;
            None
        }
    }

    /// Format the append-only status line exposed to the model after every turn.
    pub fn format_status_line(&self, context_window: Option<u64>) -> String {
        let elapsed_min = (now_secs() - self.t0_s).max(0.0) / 60.0;
        let window = context_window
            .map(|w| format!(" / {}", fmt_commas(w)))
            .unwrap_or_default();
        let cost = if self.cost_known {
            format!(" | ${:.4}", self.cost_usd)
        } else {
            String::new()
        };
        format!(
            "[harness] turn {} | context {}{} tokens | total in {} (cached {}) out {}{} | {:.1} min elapsed",
            self.turn,
            fmt_commas(self.last_context_tokens),
            window,
            fmt_commas(self.input_tokens),
            fmt_commas(self.cached_tokens),
            fmt_commas(self.output_tokens),
            cost,
            elapsed_min
        )
    }

    pub fn snapshot(
        &self,
        model: &str,
        provider: &str,
        context_window: Option<u64>,
        transcript_items: usize,
    ) -> MeterSnapshot {
        MeterSnapshot {
            turn: self.turn,
            model: model.to_string(),
            provider: provider.to_string(),
            last_context_tokens: self.last_context_tokens,
            context_window,
            total_input_tokens: self.input_tokens,
            total_cached_tokens: self.cached_tokens,
            total_cache_write_tokens: self.cache_write_tokens,
            total_output_tokens: self.output_tokens,
            total_reasoning_tokens: self.reasoning_tokens,
            cost_usd: self.cost_known.then_some(self.cost_usd),
            elapsed_s: (now_secs() - self.t0_s).max(0.0),
            transcript_items,
            transcript_edits: self.transcript_edits,
        }
    }
}

pub fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pricing_and_context_window_strip_dated_model_snapshots() {
        assert_eq!(
            PricingTable::base_model("claude-sonnet-4-20250514"),
            "claude-sonnet-4"
        );
        assert_eq!(PricingTable::base_model("gpt-5.4-2026-03-01"), "gpt-5.4");
        assert!(PricingTable::lookup("claude-sonnet-4-20250514").is_some());
        assert_eq!(
            PricingTable::context_window("claude-sonnet-4-20250514"),
            Some(200_000)
        );
        assert_eq!(
            PricingTable::context_window("gpt-5.4-2026-03-01"),
            Some(400_000)
        );
    }
}
