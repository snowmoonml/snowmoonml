-- Generated from measured 3-run noise samples: allowance = max(0.05, 2 * max observed deviation from accepted baseline)
-- to compare candidate against the separate accepted baseline; never auto-updates accepted baseline.
return {
    cpu = {
        ["micro_result.add_ms"] = 1.239437,
        ["micro_result.matmul_ms"] = 0.081720,
        ["micro_result.sum_axis2_ms"] = 0.222222,
        ["train_timing_median_ms.forward"] = 0.301217,
        ["train_timing_median_ms.backward"] = 0.251110,
        ["train_timing_median_ms.optimizer"] = 0.242910,
        ["train_timing_median_ms.total_step"] = 0.255989,
        ["inference_timing_median_ms.prefill"] = 0.494150,
        ["inference_timing_median_ms.decode_per_token"] = 0.318256,
        ["train_timing_median_ms.tokens_per_sec"] = 0.268275,
        ["inference_timing_median_ms.prefill_tokens_per_sec"] = 0.396241,
        ["inference_timing_median_ms.decode_tokens_per_sec"] = 0.274448,
    },
    cuda = {
        ["micro_result.add_ms"] = 2.836449,
        ["micro_result.matmul_ms"] = 0.674374,
        ["micro_result.sum_axis2_ms"] = 0.303406,
        ["train_timing_median_ms.forward"] = 0.090311,
        ["train_timing_median_ms.backward"] = 0.880518,
        ["train_timing_median_ms.optimizer"] = 0.687831,
        ["train_timing_median_ms.total_step"] = 0.572574,
        ["inference_timing_median_ms.prefill"] = 0.775744,
        ["inference_timing_median_ms.decode_per_token"] = 0.284037,
        ["train_timing_median_ms.tokens_per_sec"] = 0.395888,
        ["inference_timing_median_ms.prefill_tokens_per_sec"] = 0.558915,
        ["inference_timing_median_ms.decode_tokens_per_sec"] = 0.248736,
    },
}
