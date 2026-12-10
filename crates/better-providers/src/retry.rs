use std::future::Future;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

use crate::ProviderError;

#[derive(Debug, Clone)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub base_delay_s: f64,
    pub max_delay_s: f64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 4,
            base_delay_s: 0.5,
            max_delay_s: 30.0,
        }
    }
}

/// Execute an async provider call with exponential backoff, honoring `Retry-After` and cancellation.
pub async fn execute_with_retry<T, F, Fut, Notify>(
    policy: &RetryPolicy,
    cancel: &CancellationToken,
    mut on_retry: Notify,
    mut operation: F,
) -> Result<T, ProviderError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, ProviderError>>,
    Notify: FnMut(u32, u32, f64, &ProviderError),
{
    let mut attempt: u32 = 0;
    loop {
        if cancel.is_cancelled() {
            return Err(ProviderError::Cancelled);
        }
        match operation().await {
            Ok(val) => return Ok(val),
            Err(err) => {
                if !err.is_retryable() || attempt >= policy.max_retries {
                    return Err(err);
                }
                let backoff = (policy.base_delay_s * 2_f64.powi(attempt.min(10) as i32))
                    .min(policy.max_delay_s);
                let wait_s = err.retry_after_s().unwrap_or(backoff).min(policy.max_delay_s);
                attempt += 1;
                on_retry(attempt, policy.max_retries, wait_s, &err);
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
                    _ = tokio::time::sleep(Duration::from_secs_f64(wait_s)) => {}
                }
            }
        }
    }
}
