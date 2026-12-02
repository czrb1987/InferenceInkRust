//! Chat template rendering with the checkpoint's `chat_template.jinja`.

use anyhow::{bail, Context, Result};
use minijinja::value::{Kwargs, Value as TemplateValue};
use minijinja::{context, Environment, Error, ErrorKind};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::path::Path;

const TEMPLATE_NAME: &str = "chat";

pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    /// Loads `chat_template.jinja` from the checkpoint directory `dir`.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("chat_template.jinja");
        let source = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut env = Environment::new();
        env.add_function("raise_exception", |message: String| -> Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        env.add_filter("tojson", tojson);
        env.add_template_owned(TEMPLATE_NAME, strip_generation_tags(&source)?)
            .with_context(|| format!("compiling {}", path.display()))?;
        Ok(Self { env })
    }

    /// Prompt for a single user message, rendered with the template defaults
    /// (no tools, default thinking effort, no generation prompt).
    pub fn render_user(&self, message: &str) -> Result<String> {
        let template = self.env.get_template(TEMPLATE_NAME)?;
        template
            .render(context! { messages => [context! { role => "user", content => message }] })
            .context("rendering chat template")
    }

    /// Prompt for a whole conversation (system, user and assistant turns). Like `render_user`
    /// it ends with the last message: the model opens its own turn.
    pub fn render_messages(&self, messages: &[Message]) -> Result<String> {
        let template = self.env.get_template(TEMPLATE_NAME)?;
        template
            .render(context! { messages => messages })
            .context("rendering chat template")
    }

    /// Like [`ChatTemplate::render_messages`] with the template's `tools` (OpenAI function
    /// format; the template declares them in a `tool_declare` message) and `reasoning_effort`
    /// (see [`reasoning_effort`]; `None` leaves the template's default).
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
        reasoning_effort: Option<&Value>,
    ) -> Result<String> {
        let template = self.env.get_template(TEMPLATE_NAME)?;
        template
            .render(context! { messages => messages, tools => tools, reasoning_effort => reasoning_effort })
            .context("rendering chat template")
    }
}

/// The template's `reasoning_effort` for a thinking switch: 0.9 ("high") when on, "none" when off.
pub fn reasoning_effort(thinking: bool) -> Value {
    if thinking {
        json!(0.9)
    } else {
        json!("none")
    }
}

/// Jinja's `tojson` as Hugging Face's environment has it (`ensure_ascii=False`, the template
/// asks for `sort_keys` and compact separators): minijinja's own escapes `< > & '` for HTML,
/// which would change the text of tool descriptions, and rejects the keyword arguments. Object
/// keys come out sorted because minijinja keeps maps sorted.
fn tojson(value: TemplateValue, _options: Kwargs) -> std::result::Result<TemplateValue, Error> {
    serde_json::to_string(&value)
        .map(TemplateValue::from_safe_string)
        .map_err(|e| Error::new(ErrorKind::BadSerialization, e.to_string()))
}

/// One chat message. `role` is `system`, `user`, `assistant` or `tool`; an assistant message may
/// carry the reasoning it produced before its answer and the tool calls it made, a tool message
/// the name of the call it answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            role: role.to_owned(),
            content: content.to_owned(),
            reasoning_content: None,
            name: None,
            tool_calls: Vec::new(),
        }
    }
}

/// A tool call of an assistant message, in OpenAI's shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolCall {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolFunction,
}

/// `arguments` is a parsed object: the template refuses a JSON string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolFunction {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// The template wraps assistant turns in `{% generation %}`, a Hugging Face
/// extension tag that only marks token ranges for training masks and renders its
/// body unchanged. minijinja has no such tag, so the markers are dropped.
fn strip_generation_tags(source: &str) -> Result<String> {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start..].find("%}") else {
            bail!("unterminated `{{%` tag in chat template");
        };
        let end = start + len + 2;
        let tag = rest[start..end].trim_matches(|c| c == '{' || c == '}' || c == '%' || c == '-');
        out.push_str(&rest[..start]);
        if !matches!(tag.trim(), "generation" | "endgeneration") {
            out.push_str(&rest[start..end]);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template(source: &str) -> ChatTemplate {
        let mut env = Environment::new();
        env.add_template_owned(TEMPLATE_NAME, strip_generation_tags(source).unwrap())
            .unwrap();
        ChatTemplate { env }
    }

    #[test]
    fn messages_reach_the_template_with_their_fields() {
        let t = template(
            "{% for m in messages %}[{{ m.role }}:{{ m.content }}{% if m.reasoning_content is defined %}|{{ m.reasoning_content }}{% endif %}]{% endfor %}",
        );
        let mut answer = Message::new("assistant", "4");
        answer.reasoning_content = Some("2+2".into());
        let out = t
            .render_messages(&[
                Message::new("system", "be brief"),
                Message::new("user", "2+2?"),
                answer,
            ])
            .unwrap();
        assert_eq!(out, "[system:be brief][user:2+2?][assistant:4|2+2]");
    }

    #[test]
    fn render_user_is_a_one_message_conversation() {
        let t = template("{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}");
        assert_eq!(
            t.render_user("hi").unwrap(),
            t.render_messages(&[Message::new("user", "hi")]).unwrap()
        );
    }
}
