"""AppWorld's text ReAct protocol on top of NexAU's structured tool calls (seed harness middleware).

The official AppWorld agent (appworld experiments/code/simplified/react_code_agent.py, "simplified_react_code_agent")
gives the model NO tools: the model writes a ```python code block in its reply text, the agent runs that code in the
task's world and appends the output as a user message "Output:\\n```\\n<output>```". This middleware reproduces that
exchange exactly while NexAU still sees one structured tool call per step, so the step runs through the harness's
forwarded tool `execute_code` (tools/native.py) and is traced like any other tool call.

Before every model call (wrap_model_call) the NexAU history is rewritten into the official message list:
  - the system prompt (native_instructions) is split on its "USER:\\n" / "ASSISTANT:\\n" / "SYSTEM:\\n" markers into
    role messages, as the official agent's text_to_messages does (text before the first marker, e.g. added by a
    harness edit, becomes a system message);
  - the run message (the task) stays a user message;
  - an assistant step becomes its reply text (+ its reasoning, which the model's chat template renders back);
    the structured tool call is dropped;
  - a tool result becomes the user message "Output:\\n```\\n" + output + ("\\n" if needed) + "```\\n\\n";
  - no tool schemas and no tool_choice are sent (the official agent sends tools=None).
After the call the reply is cut after its first complete ```python block (official ignore_multiple_calls=True; an
unterminated block at the end is closed with ```), and the extracted code (possibly "") becomes one execute_code call.
A reply without code therefore still runs "" in the world, as the official agent does.
"""
import json
import re
import uuid
from dataclasses import replace

from nexau.archs.main_sub.execution.hooks import Middleware
from nexau.archs.main_sub.execution.model_response import ModelResponse, ModelToolCall
from nexau.core.messages import Message, ReasoningBlock, Role, TextBlock, ToolResultBlock, ToolUseBlock

FULL_CODE_REGEX = r"```python\n(.*?)```"
PARTIAL_CODE_REGEX = r".*```python\n(.*)"
ROLE_MARKER = r"(USER|ASSISTANT|SYSTEM):\n"
_ROLES = {"user": Role.USER, "assistant": Role.ASSISTANT, "system": Role.SYSTEM}


def extract_code_and_fix_content(text):
    """The official SimplifiedReActCodeAgent.extract_code_and_fix_content with ignore_multiple_calls=True."""
    original_text = text
    output_code = ""
    match_end = 0
    for re_match in re.finditer(FULL_CODE_REGEX, original_text, flags=re.DOTALL):
        code = re_match.group(1).strip()
        return code, original_text[: re_match.end()]
    partial_match = re.match(PARTIAL_CODE_REGEX, original_text[match_end:], flags=re.DOTALL)
    if partial_match:
        output_code += partial_match.group(1).strip()
        if not text.endswith("\n"):
            text = text + "\n"
        text = text + "```"
    return output_code, text


def text_to_messages(input_str):
    """The official SimplifiedReActCodeAgent.text_to_messages; text before the first marker -> a system message."""
    messages = []
    prefix = ""
    last_start = 0
    for m in re.finditer(ROLE_MARKER, input_str, flags=re.IGNORECASE):
        if not messages:
            prefix = input_str[: m.span()[0]]
        else:
            messages[-1]["content"] = input_str[last_start: m.span()[0]]
        messages.append({"role": m.group(1).lower(), "content": None})
        last_start = m.span()[1]
    if not messages:
        return [{"role": "system", "content": input_str}] if input_str.strip() else []
    messages[-1]["content"] = input_str[last_start:]
    if prefix.strip():
        messages.insert(0, {"role": "system", "content": prefix})
    return messages


def format_observation(output):
    """The official agent's observation message for one execution output."""
    maybe_new_line = "\n" if not output.endswith("\n") else ""
    return "Output:\n```\n" + output + maybe_new_line + "```\n\n"


def _tool_output_text(msg):
    parts = []
    for block in msg.content:
        if isinstance(block, ToolResultBlock):
            c = block.content
            if isinstance(c, str):
                parts.append(c)
            else:
                parts.extend(getattr(b, "text", "") or "" for b in c)
        elif isinstance(block, TextBlock):
            parts.append(block.text)
    text = "".join(parts)
    # NexAU wraps a tool's string return value as {"result": "<string>"}; show the string itself
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return text
    if isinstance(value, dict) and set(value) == {"result"} and isinstance(value["result"], str):
        return value["result"]
    return text


def to_text_protocol(messages):
    """NexAU history -> the official agent's message list (NexAU Message objects)."""
    out = []
    for msg in messages:
        if msg.role == Role.SYSTEM:
            for m in text_to_messages(msg.get_text_content()):
                out.append(Message(role=_ROLES[m["role"]], content=[TextBlock(text=m["content"])]))
        elif msg.role == Role.ASSISTANT:
            reasoning = [b for b in msg.content if isinstance(b, ReasoningBlock)]
            text = "".join(b.text for b in msg.content if isinstance(b, TextBlock))
            out.append(Message(role=Role.ASSISTANT, content=[*reasoning, TextBlock(text=text + "\n\n")]))
        elif msg.role == Role.TOOL:
            out.append(Message(role=Role.USER, content=[TextBlock(text=format_observation(_tool_output_text(msg)))]))
        else:
            if any(isinstance(b, (ToolUseBlock, ToolResultBlock)) for b in msg.content):
                text = msg.get_text_content()
                out.append(Message(role=msg.role, content=[TextBlock(text=text)]))
            else:
                out.append(msg)
    return out


class ReActTextProtocol(Middleware):
    def __init__(self, tool_name="execute_code"):
        self.tool_name = tool_name

    def wrap_model_call(self, params, call_next):
        api_params = {k: v for k, v in params.api_params.items() if k not in ("tools", "tool_choice")}
        new_params = replace(params, messages=to_text_protocol(params.messages), tools=None, api_params=api_params)
        try:
            response = call_next(new_params)
        except Exception as e:
            # NexAU refuses a reply with neither text nor tool call (after its retries); the official agent runs the
            # empty code instead, so continue with an empty step.
            if "No response content or tool calls" not in str(e):
                raise
            response = ModelResponse(content="")
        if response is None:
            return None
        content = response.content or ""
        if not response.reasoning_content:
            # official maybe_insert_reasoning_content: reasoning left inline in the text
            m = re.match(r"<(?:think|thinking)>(.*?)</(?:think|thinking)>(.*)", content, re.DOTALL)
            if m:
                response.reasoning_content, content = m.group(1), m.group(2)
        code, fixed = extract_code_and_fix_content(content)
        response.content = fixed
        arguments = {"code": code}
        response.tool_calls = [ModelToolCall(call_id="call_" + uuid.uuid4().hex[:24], name=self.tool_name,
                                             arguments=arguments, raw_arguments=json.dumps(arguments, ensure_ascii=False))]
        return response
