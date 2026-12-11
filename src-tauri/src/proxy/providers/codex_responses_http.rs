//! Native HTTP Responses compatibility, backported from upstream #9328.

use crate::provider::Provider;
use serde_json::{json, Value};

const ORPHAN_TOOL_OUTPUT_MARKER: &str = "[tool_result without a matching tool_call]";

/// Preserve standalone desktop receipts without inventing a tool-call identity.
pub(crate) fn normalize_call_id_less_tool_outputs(provider: &Provider, body: &mut Value) -> bool {
    if super::is_codex_official_provider(provider) || provider.is_codex_oauth() {
        return false;
    }
    let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for item in input {
        if item.get("type").and_then(Value::as_str) != Some("function_call_output") {
            continue;
        }
        if item
            .get("call_id")
            .and_then(Value::as_str)
            .is_some_and(|id| !id.trim().is_empty())
        {
            continue;
        }
        *item = json!({
            "type": "message",
            "role": "user",
            "content": orphan_tool_output_content(item.get("output")),
        });
        changed = true;
    }
    changed
}

fn orphan_tool_output_content(output: Option<&Value>) -> Vec<Value> {
    match output {
        Some(Value::String(text)) if !text.is_empty() => vec![json!({
            "type": "input_text",
            "text": format!("{ORPHAN_TOOL_OUTPUT_MARKER}\n{text}"),
        })],
        Some(Value::Array(parts)) => {
            let mut content = vec![json!({
                "type": "input_text",
                "text": ORPHAN_TOOL_OUTPUT_MARKER,
            })];
            content.extend(parts.iter().map(
                |part| match part.get("type").and_then(Value::as_str) {
                    Some("input_text" | "input_image" | "input_file") => part.clone(),
                    _ => json!({"type": "input_text", "text": part.to_string()}),
                },
            ));
            content
        }
        None | Some(Value::Null) | Some(Value::String(_)) => vec![json!({
            "type": "input_text",
            "text": ORPHAN_TOOL_OUTPUT_MARKER,
        })],
        Some(value) => vec![json!({
            "type": "input_text",
            "text": format!("{ORPHAN_TOOL_OUTPUT_MARKER}\n{value}"),
        })],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::ProviderMeta;

    fn provider() -> Provider {
        Provider::with_id(
            "http-test".to_string(),
            "HTTP test".to_string(),
            json!({}),
            None,
        )
    }

    #[test]
    fn native_http_call_id_handles_all_missing_id_shapes_idempotently() {
        let mut body = json!({
            "model": "gpt-6.2-astra",
            "previous_response_id": "resp_previous",
            "input": [
                {"type": "function_call_output", "output": "no field"},
                {"type": "function_call_output", "call_id": null, "output": "null"},
                {"type": "function_call_output", "call_id": "", "output": "empty"},
                {"type": "function_call_output", "call_id": " \t\n", "output": "blank"},
                {"type": "function_call_output", "call_id": 7, "output": "not a string"}
            ]
        });
        assert!(normalize_call_id_less_tool_outputs(&provider(), &mut body));
        for (item, text) in body["input"].as_array().unwrap().iter().zip([
            "no field",
            "null",
            "empty",
            "blank",
            "not a string",
        ]) {
            assert_eq!(
                item,
                &json!({
                    "type": "message",
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": format!("{ORPHAN_TOOL_OUTPUT_MARKER}\n{text}"),
                    }]
                })
            );
        }
        assert_eq!(body["previous_response_id"], "resp_previous");
        assert_eq!(body["model"], "gpt-6.2-astra");
        let normalized = body.clone();
        assert!(!normalize_call_id_less_tool_outputs(&provider(), &mut body));
        assert_eq!(body, normalized);
    }

    #[test]
    fn native_http_call_id_preserves_valid_parallel_and_hosted_tool_history() {
        let mut body = json!({
            "previous_response_id": "resp_previous",
            "input": [
                {"type": "function_call", "call_id": "call_a", "name": "run", "arguments": "{}"},
                {"type": "function_call", "call_id": "call_b", "name": "run", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_b", "output": "second first"},
                {"type": "tool_search_output", "tools": []},
                {"type": "function_call_output", "call_id": "call_a", "output": "first later"},
                {"type": "function_call_output", "call_id": "from_previous_response", "output": "continued"},
                {"type": "message", "role": "user", "content": [
                    {"type": "function_call_output", "output": "nested payload is not history"}
                ]}
            ]
        });
        let original = body.clone();
        assert!(!normalize_call_id_less_tool_outputs(&provider(), &mut body));
        assert_eq!(body, original);
    }

    #[test]
    fn native_http_call_id_preserves_text_media_files_and_unknown_parts() {
        let parts = json!([
            {"type": "input_text", "text": "page context"},
            {"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "high"},
            {"type": "input_file", "file_id": "file_context"},
            {"type": "custom_context", "data": {"key": "value"}},
            "plain part"
        ]);
        let mut body = json!({"input": [{"type": "function_call_output", "output": parts}]});
        assert!(normalize_call_id_less_tool_outputs(&provider(), &mut body));
        let content = body["input"][0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 6);
        assert_eq!(content[0]["text"], ORPHAN_TOOL_OUTPUT_MARKER);
        assert_eq!(&content[1..4], &parts.as_array().unwrap()[..3]);
        for index in [3, 4] {
            let serialized = content[index + 1]["text"].as_str().unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(serialized).unwrap(),
                parts[index]
            );
        }
    }

    #[test]
    fn native_http_call_id_preserves_empty_and_structured_outputs() {
        for output in [
            Value::Null,
            json!(""),
            json!([]),
            json!({"a": 1}),
            json!(42),
            json!(true),
        ] {
            let mut body = json!({"input": [{"type": "function_call_output", "output": output}]});
            assert!(normalize_call_id_less_tool_outputs(&provider(), &mut body));
            let text = body["input"][0]["content"][0]["text"].as_str().unwrap();
            let expected = if output.is_null() || output == json!("") || output == json!([]) {
                ORPHAN_TOOL_OUTPUT_MARKER.to_string()
            } else {
                format!("{ORPHAN_TOOL_OUTPUT_MARKER}\n{output}")
            };
            assert_eq!(text, expected);
        }
        let mut body = json!({"input": [{"type": "function_call_output"}]});
        assert!(normalize_call_id_less_tool_outputs(&provider(), &mut body));
        assert_eq!(
            body["input"][0]["content"][0]["text"],
            ORPHAN_TOOL_OUTPUT_MARKER
        );
    }

    #[test]
    fn native_http_call_id_excludes_official_and_managed_oauth_providers() {
        let mut official = provider();
        official.id = crate::database::CODEX_OFFICIAL_PROVIDER_ID.to_string();
        official.category = Some("official".to_string());
        let mut pool = provider();
        pool.settings_config[super::super::CODEX_ACCOUNT_POOL_ENABLED] = json!(true);
        let mut oauth = provider();
        oauth.meta = Some(ProviderMeta {
            provider_type: Some("codex_oauth".to_string()),
            ..Default::default()
        });
        for provider in [official, pool, oauth] {
            let mut body = json!({"input": [{"type": "function_call_output", "output": "native"}]});
            let original = body.clone();
            assert!(!normalize_call_id_less_tool_outputs(&provider, &mut body));
            assert_eq!(body, original);
        }
    }

    #[test]
    fn native_http_call_id_leaves_non_array_input_unchanged() {
        for mut body in [json!({}), json!({"input": "text"}), json!({"input": null})] {
            let original = body.clone();
            assert!(!normalize_call_id_less_tool_outputs(&provider(), &mut body));
            assert_eq!(body, original);
        }
    }
}
