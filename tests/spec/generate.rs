use serde_json::json;
use smg::protocols::generate::GenerateRequest;

#[test]
fn test_generate_extension_fields_roundtrip() {
    let json_with_extensions = json!({
        "text": "Hello world",
        "lora_backfill_paths": {"adapter@1": "/shared/adapter"},
        "input_logprob_temperature": 0.7,
        "return_hidden_states": true,
        "return_routed_experts": true,
        "sampling_logprobs_mode": "support",
        "return_flat_raw_output_top_logprobs": true,
        "return_flat_raw_top_logprobs_b64": true,
        "return_flat_raw_sampling_mask": true,
        "return_flat_raw_sampling_mask_b64": true,
        "return_outputs_via_store": true,
        "replay_layer_splits": [12, 24],
        "routed_experts_start_len": 10,
        "routed_experts_session_key": "session-abc",
        "return_prompt_token_ids": true,
        "mm_token_expansion_start_len": 122,
        "require_reasoning": true,
        "routed_dp_rank": 2,
        "disagg_prefill_dp_rank": 1,
        "data_parallel_rank": 3,
        "routing_key": "key-abc",
        "max_dynamic_patch": 12,
        "min_dynamic_patch": 1,
        "stream": false
    });

    let req: GenerateRequest =
        serde_json::from_value(json_with_extensions).expect("should deserialize");
    assert_eq!(req.input_logprob_temperature, Some(0.7));
    assert!(req.return_hidden_states);
    assert!(req.return_routed_experts);
    assert_eq!(req.sampling_logprobs_mode.as_deref(), Some("support"));
    assert_eq!(req.return_flat_raw_output_top_logprobs, Some(true));
    assert_eq!(req.return_flat_raw_top_logprobs_b64, Some(true));
    assert_eq!(req.return_flat_raw_sampling_mask, Some(true));
    assert_eq!(req.return_flat_raw_sampling_mask_b64, Some(true));
    assert_eq!(req.return_outputs_via_store, Some(true));
    assert_eq!(req.replay_layer_splits, Some(vec![12, 24]));
    assert_eq!(req.routed_experts_start_len, 10);
    assert_eq!(
        req.routed_experts_session_key.as_deref(),
        Some("session-abc")
    );
    assert!(req.return_prompt_token_ids);
    assert_eq!(req.mm_token_expansion_start_len, Some(json!(122)));
    assert!(req.require_reasoning);
    assert_eq!(req.routed_dp_rank, Some(2));
    assert_eq!(req.disagg_prefill_dp_rank, Some(1));
    assert_eq!(req.data_parallel_rank, Some(3));
    assert_eq!(req.routing_key.as_deref(), Some("key-abc"));
    assert_eq!(req.max_dynamic_patch, Some(12));
    assert_eq!(req.min_dynamic_patch, Some(1));

    let serialized = serde_json::to_value(&req).expect("should serialize");
    assert_eq!(
        serialized["lora_backfill_paths"],
        json!({"adapter@1": "/shared/adapter"})
    );
    assert_eq!(serialized["input_logprob_temperature"], 0.7);
    assert_eq!(serialized["return_hidden_states"], true);
    assert_eq!(serialized["return_routed_experts"], true);
    assert_eq!(serialized["sampling_logprobs_mode"], "support");
    assert_eq!(serialized["return_flat_raw_output_top_logprobs"], true);
    assert_eq!(serialized["return_flat_raw_top_logprobs_b64"], true);
    assert_eq!(serialized["return_flat_raw_sampling_mask"], true);
    assert_eq!(serialized["return_flat_raw_sampling_mask_b64"], true);
    assert_eq!(serialized["return_outputs_via_store"], true);
    assert_eq!(serialized["replay_layer_splits"], json!([12, 24]));
    assert_eq!(serialized["routed_experts_start_len"], 10);
    assert_eq!(serialized["routed_experts_session_key"], "session-abc");
    assert_eq!(serialized["return_prompt_token_ids"], true);
    assert_eq!(serialized["mm_token_expansion_start_len"], 122);
    assert_eq!(serialized["require_reasoning"], true);
    assert_eq!(serialized["routed_dp_rank"], 2);
    assert_eq!(serialized["disagg_prefill_dp_rank"], 1);
    assert_eq!(serialized["data_parallel_rank"], 3);
    assert_eq!(serialized["routing_key"], "key-abc");
    assert_eq!(serialized["max_dynamic_patch"], 12);
    assert_eq!(serialized["min_dynamic_patch"], 1);
}

#[test]
fn test_generate_extension_fields_defaults() {
    let json_minimal = json!({
        "text": "Hello world",
        "stream": false
    });

    let req: GenerateRequest = serde_json::from_value(json_minimal).expect("should deserialize");
    assert!(req.input_logprob_temperature.is_none());
    assert!(!req.return_hidden_states);
    assert!(!req.return_routed_experts);
    assert!(req.sampling_logprobs_mode.is_none());
    assert!(req.return_flat_raw_output_top_logprobs.is_none());
    assert!(req.return_flat_raw_top_logprobs_b64.is_none());
    assert!(req.return_flat_raw_sampling_mask.is_none());
    assert!(req.return_flat_raw_sampling_mask_b64.is_none());
    assert!(req.return_outputs_via_store.is_none());
    assert!(req.replay_layer_splits.is_none());
    assert_eq!(req.routed_experts_start_len, 0);
    assert!(req.routed_experts_session_key.is_none());
    assert!(!req.return_prompt_token_ids);
    assert!(req.mm_token_expansion_start_len.is_none());
    assert!(!req.require_reasoning);
    assert!(req.routed_dp_rank.is_none());
    assert!(req.disagg_prefill_dp_rank.is_none());
    assert!(req.data_parallel_rank.is_none());
    assert!(req.routing_key.is_none());
    assert!(req.max_dynamic_patch.is_none());
    assert!(req.min_dynamic_patch.is_none());
}

#[test]
fn test_generate_optional_fields_omitted_when_none() {
    let json_minimal = json!({
        "text": "Hello world",
        "stream": false
    });

    let req: GenerateRequest = serde_json::from_value(json_minimal).expect("should deserialize");
    let serialized = serde_json::to_value(&req).expect("should serialize");

    let omitted = [
        "routed_dp_rank",
        "disagg_prefill_dp_rank",
        "data_parallel_rank",
        "routing_key",
        "max_dynamic_patch",
        "min_dynamic_patch",
        "lora_backfill_paths",
        "input_logprob_temperature",
        "sampling_logprobs_mode",
        "return_flat_raw_output_top_logprobs",
        "return_flat_raw_top_logprobs_b64",
        "return_flat_raw_sampling_mask",
        "return_flat_raw_sampling_mask_b64",
        "return_outputs_via_store",
        "replay_layer_splits",
        "mm_token_expansion_start_len",
        "routed_experts_session_key",
    ];
    for field in omitted {
        assert!(
            serialized.get(field).is_none(),
            "{} should be omitted when None",
            field
        );
    }
}
