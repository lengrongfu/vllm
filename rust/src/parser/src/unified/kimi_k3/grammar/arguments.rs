// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Kimi K3 XTML tool-call grammar: call tags and their typed arguments.

use std::cell::{Cell, RefCell};

use serde_json::Value;

use super::string::bounded_string;
use crate::output_grammar::{OutputGrammarError, Result};
use xgrammar_structural_tag::format::{Format, JsonSchemaFormat, TagFormat};
use xgrammar_structural_tag::tool::{FunctionToolParam, function_parameters};

use super::super::{ARG_CLOSE, ARG_OPEN, CALL_CLOSE, JSON_CLOSE, JSON_OPEN, OPEN, SEP};
use crate::output_grammar::arguments::{
    self, ArgumentOptions, ArgumentSyntax, JsonType, ParameterKey, ValueOption, group_by, one_of,
};

/// XTML arguments:
/// `<|open|>argument key="KEY" type="TYPE"<|sep|>VALUE<|close|>argument<|sep|>`,
/// adjacent to each other.
///
/// The parser decodes each value by its `type` attribute, so every value option
/// sits under the attribute of its own JSON type. String values are raw text
/// and every other value is JSON.
#[derive(Default)]
struct XtmlArguments {
    kvv_compat: bool,
    error: RefCell<Option<OutputGrammarError>>,
    bounded_pattern: Cell<bool>,
}

impl XtmlArguments {
    fn string(&self, option: &ValueOption<'_>) -> Option<Format> {
        if self.kvv_compat
            && let Some(schema) = option.string_schema()
        {
            let (min, max) = match (
                length_bound(schema.get("minLength")),
                length_bound(schema.get("maxLength")),
            ) {
                (Ok(min), Ok(max)) => (min.unwrap_or(0), max),
                (Err(error), _) | (_, Err(error)) => {
                    *self.error.borrow_mut() = Some(error);
                    return None;
                }
            };
            if min > 0 || max.is_some() {
                let pattern = schema.get("pattern").and_then(Value::as_str);
                self.bounded_pattern.set(self.bounded_pattern.get() || pattern.is_some());
                return match bounded_string(min, max, pattern, &[ARG_CLOSE, CALL_CLOSE]) {
                    Ok(format) => Some(format),
                    Err(error) => {
                        *self.error.borrow_mut() = Some(error);
                        None
                    }
                };
            }
        }
        option.raw_string(&[ARG_CLOSE, CALL_CLOSE])
    }
}

fn length_bound(value: Option<&Value>) -> Result<Option<u64>> {
    let Some(value) = value else {
        return Ok(None);
    };
    value
        .as_u64()
        .or_else(|| {
            value
                .as_f64()
                .filter(|n| n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= i32::MAX as f64)
                .map(|n| n as u64)
        })
        .map(Some)
        .ok_or(OutputGrammarError::UnsupportedRequest(
            "Kimi string length bounds must be non-negative integers",
        ))
}

impl ArgumentSyntax for XtmlArguments {
    fn separator(&self) -> Option<Format> {
        None
    }

    fn parameter(&self, key: ParameterKey<'_>, options: &[ValueOption<'_>]) -> Option<Format> {
        let escaped;
        let key = match key {
            ParameterKey::Declared(key) => {
                escaped = escape_attr_value(key);
                ParameterKey::Declared(&escaped)
            }
            ParameterKey::Free => ParameterKey::Free,
        };
        let arguments = group_by(options, |option| xtml_type(option.ty))
            .into_iter()
            .filter_map(|(type_name, options)| {
                let values = options
                    .into_iter()
                    .filter_map(|option| match option.ty {
                        // The parser ends the call at its close marker, so a
                        // string value may contain neither close marker.
                        JsonType::String => self.string(option),
                        _ => Some(option.json()),
                    })
                    .collect::<Vec<_>>();
                (!values.is_empty()).then(|| {
                    let suffix = format!("\" type=\"{type_name}\"{SEP}");
                    key.tag(
                        &format!("{ARG_OPEN} key=\""),
                        &suffix,
                        one_of(values),
                        ARG_CLOSE,
                    )
                })
            })
            .collect::<Vec<_>>();
        (!arguments.is_empty()).then(|| one_of(arguments))
    }
}

/// The `type` attribute K3 renders for a value of type `ty`, as
/// `_xtml_type` in the checkpoint's `encoding_k3.py`: integers and floats are
/// both `number`.
fn xtml_type(ty: JsonType) -> &'static str {
    match ty {
        JsonType::String => "string",
        JsonType::Integer | JsonType::Number => "number",
        JsonType::Boolean => "boolean",
        JsonType::Null => "null",
        JsonType::Object => "object",
        JsonType::Array => "array",
    }
}

/// Build the tag for one call to `tool`.
pub(super) fn call_tag(tool: &FunctionToolParam, kvv_compat: bool) -> Result<TagFormat> {
    let parameters = function_parameters(&tool.function);
    let syntax = XtmlArguments {
        kvv_compat,
        ..Default::default()
    };
    let typed_arguments = arguments::arguments(&parameters, &syntax, &ArgumentOptions::default());
    if let Some(error) = syntax.error.into_inner() {
        return Err(error);
    }
    // XGrammar 0.2.9 ignores length when a JSON string has a pattern. Use the
    // typed branch in that case; the parser still accepts raw JSON histories.
    let call_body = if syntax.bounded_pattern.get() {
        typed_arguments
    } else {
        Format::or(vec![typed_arguments, raw_json_arguments(&parameters)])
    };

    Ok(TagFormat::new(
        format!(
            "{OPEN}call tool=\"{}\" index=\"",
            escape_attr_value(&tool.function.name)
        ),
        Format::sequence(vec![
            Format::regex("[1-9][0-9]*"),
            Format::const_string(format!("\"{SEP}")),
            call_body,
        ]),
        CALL_CLOSE,
    ))
}

fn raw_json_arguments(parameters: &Value) -> Format {
    Format::tag(
        format!("{JSON_OPEN} type=\"object\"{SEP}"),
        Format::JsonSchema(JsonSchemaFormat::new(parameters.clone())),
        JSON_CLOSE,
    )
}

fn escape_attr_value(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use expect_test::{Expect, expect};
    use serde_json::json;
    use xgrammar_structural_tag::FunctionDefinition;
    use xgrammar_structural_tag::format::Format;
    use xgrammar_structural_tag::tool::FunctionToolParam;

    use crate::output_grammar::test_utils::outline;

    fn check(parameters: serde_json::Value, expected: Expect) {
        let tool = FunctionToolParam::new(
            FunctionDefinition::new("get_weather").with_parameters(parameters),
        );
        expected.assert_eq(&outline(&Format::Tag(
            super::call_tag(&tool, true).unwrap(),
        )));
    }

    #[test]
    fn call_tag_matches_xtml_arguments() {
        check(
            json!({
                "$defs": {
                    "place": { "type": "object", "properties": { "city": { "type": "string" } } }
                },
                "type": "object",
                "properties": {
                    "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] },
                    "place": { "$ref": "#/$defs/place", "type": "object" }
                },
                "required": ["place"]
            }),
            expect![[r#"
                tag `<|open|>call tool="get_weather" index="` .. `<|close|>call<|sep|>`
                  sequence
                    /[1-9][0-9]*/
                    `"<|sep|>`
                    or
                      sequence
                        optional
                          tag `<|open|>argument key="unit" type="string"<|sep|>` .. `<|close|>argument<|sep|>`
                            or
                              `celsius`
                              `fahrenheit`
                        tag `<|open|>argument key="place" type="object"<|sep|>` json({ city?: string } where place = { city?: string }) `<|close|>argument<|sep|>`
                      tag `<|open|>json type="object"<|sep|>` json({ unit?: "celsius" | "fahrenheit", place: place & object } where place = { city?: string }) `<|close|>json<|sep|>`
            "#]],
        );
    }

    #[test]
    fn bounded_strings_and_json_alternative_follow_compat_mode() {
        let tool =
            FunctionToolParam::new(FunctionDefinition::new("lookup").with_parameters(json!({
                "type": "object", "properties": {
                    "value": {"type": "string", "minLength": 5000}
                }
            })));
        assert!(super::call_tag(&tool, false).is_ok());
        assert!(super::call_tag(&tool, true).is_err());

        let tool =
            FunctionToolParam::new(FunctionDefinition::new("lookup").with_parameters(json!({
                "type": "object", "properties": {
                    "value": {"type": "string", "minLength": 1,
                              "maxLength": 4, "pattern": "^[a-z]+$"}
                }
            })));
        let legacy = outline(&Format::Tag(super::call_tag(&tool, false).unwrap()));
        let compat = outline(&Format::Tag(super::call_tag(&tool, true).unwrap()));
        assert!(legacy.contains("<|open|>json"));
        assert!(!compat.contains("<|open|>json"));
    }

    #[test]
    fn union_argument_content_matches_its_xtml_type() {
        check(
            json!({
                "type": "object",
                "properties": {
                    "count": { "type": ["integer", "null"] }
                }
            }),
            expect![[r#"
                tag `<|open|>call tool="get_weather" index="` .. `<|close|>call<|sep|>`
                  sequence
                    /[1-9][0-9]*/
                    `"<|sep|>`
                    or
                      optional
                        or
                          tag `<|open|>argument key="count" type="number"<|sep|>` json(integer) `<|close|>argument<|sep|>`
                          tag `<|open|>argument key="count" type="null"<|sep|>` json(null) `<|close|>argument<|sep|>`
                      tag `<|open|>json type="object"<|sep|>` json({ count?: integer | null }) `<|close|>json<|sep|>`
            "#]],
        );
    }
}

#[cfg(test)]
mod xgrammar_tests {
    use super::*;
    use serde_json::json;
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    use xgrammar_structural_tag::FunctionDefinition;

    #[test]
    #[ignore = "requires VLLM_XGRAMMAR_PYTHON with xgrammar==0.2.9"]
    fn bounded_strings_match_xgrammar() {
        let values = [
            "", "5", "abcde", "abcdef", "a", "ab", "abcd", "é🙂", "日本", "a\nb", "a < b", "<<<<a",
            "abc", "abcabc", " ",
        ];
        let mut cases = Vec::new();
        for (name, min, max, pattern) in [
            ("empty", 0, Some(0), None),
            ("five", 5, Some(5), None),
            ("unicode", 2, Some(4), None),
            ("lower", 3, None, None),
            ("pattern", 1, Some(4), Some("^[a-z]+$")),
            ("non_prefix_pattern", 1, Some(5), Some("^(abc)+$")),
        ] {
            let mut schema = json!({"type":"string", "minLength":min});
            if let Some(max) = max {
                schema["maxLength"] = json!(max);
            }
            if let Some(pattern) = pattern {
                schema["pattern"] = json!(pattern);
            }
            for union in [false, true] {
                let property = if union {
                    json!({"anyOf":[schema,{"type":"null"}]})
                } else {
                    schema.clone()
                };
                let tool = FunctionToolParam::new(FunctionDefinition::new("get_weather").with_parameters(json!({
                    "type":"object", "properties":{"value":property}, "required":["value"], "additionalProperties":false
                })));
                let checks = values
                    .iter()
                    .map(|value| {
                        let len = value.chars().count();
                        let pattern_ok = match pattern {
                            Some("^[a-z]+$") => {
                                !value.is_empty() && value.bytes().all(|b| b.is_ascii_lowercase())
                            }
                            Some("^(abc)+$") => {
                                !value.is_empty() && value.replace("abc", "").is_empty()
                            }
                            _ => true,
                        };
                        json!([
                            value,
                            len >= min && max.is_none_or(|max| len <= max) && pattern_ok
                        ])
                    })
                    .collect::<Vec<_>>();
                cases.push(json!({"name":name, "format":Format::plus(Format::Tag(call_tag(&tool, true).unwrap())), "values":checks}));
            }
        }
        let python = std::env::var_os("VLLM_XGRAMMAR_PYTHON").expect("set VLLM_XGRAMMAR_PYTHON");
        let script =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kimi_bounded_strings.py");
        let mut child = Command::new(python)
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(&cases).unwrap())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        println!("{}", String::from_utf8_lossy(&output.stdout));
    }
}
