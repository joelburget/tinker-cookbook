"""
Datasets for supervised learning (SFT) that use chat-formatted data, which we
convert to tokens using a Renderer.
"""

import json
import logging
import re
from typing import Any, cast

import chz
import datasets
import tinker
from tinker_cookbook.renderers import TrainOnWhat, ToolCall, Message
from tinker_cookbook.supervised.data import (
    SupervisedDatasetFromHFDataset,
    conversation_to_datum,
)
from tinker_cookbook.supervised.dataset_types import ChatDatasetBuilder, SupervisedDataset

logger = logging.getLogger(__name__)


@chz.chz
class Tulu3Builder(ChatDatasetBuilder):
    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset]:
        dataset = datasets.load_dataset("allenai/tulu-3-sft-mixture")
        dataset = cast(datasets.DatasetDict, dataset)
        dataset = dataset["train"]
        dataset = dataset.shuffle(seed=0)
        test_ds = dataset.take(1024)
        train_ds = dataset.skip(1024)

        # Use train_on_what from common_config if provided, otherwise default to LAST_ASSISTANT_MESSAGE
        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )

        # take the last 1000 as test, the rest as train
        def map_fn(row: dict) -> tinker.Datum:
            return conversation_to_datum(
                row["messages"], self.renderer, self.common_config.max_length, train_on_what
            )

        return SupervisedDatasetFromHFDataset(
            train_ds, batch_size=self.common_config.batch_size, map_fn=map_fn
        ), SupervisedDatasetFromHFDataset(
            test_ds, batch_size=self.common_config.batch_size, map_fn=map_fn
        )


@chz.chz
class NoRobotsBuilder(ChatDatasetBuilder):
    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset]:
        dataset = datasets.load_dataset("HuggingFaceH4/no_robots")
        dataset = cast(datasets.DatasetDict, dataset)
        train_dataset = dataset["train"]
        test_dataset = dataset["test"]
        train_dataset = train_dataset.shuffle(seed=0)

        # Use train_on_what from common_config if provided, otherwise use default
        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )

        def map_fn(row: dict) -> tinker.Datum:
            return conversation_to_datum(
                row["messages"], self.renderer, self.common_config.max_length, train_on_what
            )

        return SupervisedDatasetFromHFDataset(
            train_dataset, batch_size=self.common_config.batch_size, map_fn=map_fn
        ), SupervisedDatasetFromHFDataset(
            test_dataset, batch_size=self.common_config.batch_size, map_fn=map_fn
        )


@chz.chz
class GSM8KBuilder(ChatDatasetBuilder):
    """
    Dataset builder for GSM8K (Grade School Math 8K) - math word problems.
    Helps preserve mathematical reasoning capabilities during fine-tuning.
    """

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset]:
        dataset = datasets.load_dataset("openai/gsm8k", "main")
        dataset = cast(datasets.DatasetDict, dataset)
        train_dataset = dataset["train"].shuffle(seed=0)
        test_dataset = dataset["test"]

        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )

        def map_fn(row: dict) -> tinker.Datum:
            # GSM8K has "question" and "answer" fields
            # The answer includes chain-of-thought reasoning ending with "#### <number>"
            messages = [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["answer"]},
            ]
            return conversation_to_datum(
                messages, self.renderer, self.common_config.max_length, train_on_what
            )

        return SupervisedDatasetFromHFDataset(
            train_dataset, batch_size=self.common_config.batch_size, map_fn=map_fn
        ), SupervisedDatasetFromHFDataset(
            test_dataset, batch_size=self.common_config.batch_size, map_fn=map_fn
        )


@chz.chz
class MMLUBuilder(ChatDatasetBuilder):
    """
    Dataset builder for MMLU (Massive Multitask Language Understanding).
    Helps preserve factual knowledge across many domains during fine-tuning.
    """

    subset: str = "all"  # Can be "all" or specific subjects like "abstract_algebra"

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset]:
        dataset = datasets.load_dataset("cais/mmlu", self.subset)
        dataset = cast(datasets.DatasetDict, dataset)

        # MMLU has auxiliary_train (large), dev, validation, and test splits
        # Use auxiliary_train for training (99K+ examples)
        train_dataset = dataset["auxiliary_train"].shuffle(seed=0)
        test_dataset = dataset["test"]

        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )

        def format_mmlu_question(row: dict) -> str:
            """Format MMLU question with multiple choice options."""
            question = row["question"]
            choices = row["choices"]
            options = "\n".join(
                f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)
            )
            return f"{question}\n\n{options}"

        def format_mmlu_answer(row: dict) -> str:
            """Format MMLU answer with the correct choice."""
            answer_idx = row["answer"]
            choices = row["choices"]
            letter = chr(65 + answer_idx)
            return f"{letter}. {choices[answer_idx]}"

        def map_fn(row: dict) -> tinker.Datum:
            messages = [
                {"role": "user", "content": format_mmlu_question(row)},
                {"role": "assistant", "content": format_mmlu_answer(row)},
            ]
            return conversation_to_datum(
                messages, self.renderer, self.common_config.max_length, train_on_what
            )

        return SupervisedDatasetFromHFDataset(
            train_dataset, batch_size=self.common_config.batch_size, map_fn=map_fn
        ), SupervisedDatasetFromHFDataset(
            test_dataset, batch_size=self.common_config.batch_size, map_fn=map_fn
        )


@chz.chz
class ARCBuilder(ChatDatasetBuilder):
    """
    Dataset builder for AI2 ARC multiple-choice science questions.
    Helps preserve multiple-choice reasoning capabilities with strict
    label-only targets (e.g., `A`, `B`, ...).
    """

    subset: str = "ARC-Challenge"
    test_split: str = "validation"

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset]:
        dataset = datasets.load_dataset("allenai/ai2_arc", self.subset)
        dataset = cast(datasets.DatasetDict, dataset)
        train_dataset = dataset["train"].shuffle(seed=0)
        if self.test_split in dataset:
            test_dataset = dataset[self.test_split]
        else:
            test_dataset = dataset["validation"]

        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )

        def flatmap_fn(row: dict[str, Any]) -> list[tinker.Datum]:
            question = row.get("question")
            choices = row.get("choices")
            answer_key = row.get("answerKey")
            if not isinstance(question, str) or not isinstance(choices, dict) or answer_key is None:
                return []

            labels_raw = choices.get("label")
            texts_raw = choices.get("text")
            if not isinstance(labels_raw, list) or not isinstance(texts_raw, list):
                return []
            if len(labels_raw) != len(texts_raw) or len(labels_raw) == 0:
                return []

            labels = [str(label).strip().upper() for label in labels_raw]
            texts = [str(text).strip() for text in texts_raw]
            if any(not label or not text for label, text in zip(labels, texts)):
                return []

            answer_idx: int | None = None
            answer_str = str(answer_key).strip()
            answer_norm = answer_str.upper()
            if answer_norm in labels:
                answer_idx = labels.index(answer_norm)
            elif answer_str.isdigit():
                numeric_idx = int(answer_str) - 1
                if 0 <= numeric_idx < len(labels):
                    answer_idx = numeric_idx
            else:
                for idx, text in enumerate(texts):
                    if answer_str.lower() == text.lower():
                        answer_idx = idx
                        break
            if answer_idx is None:
                return []

            options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
            assistant_answer = labels[answer_idx]
            messages: list[Message] = [
                {
                    "role": "user",
                    "content": (
                        f"{question}\n\n{options}\n\n"
                        "Reply with only the option letter."
                    ),
                },
                {"role": "assistant", "content": assistant_answer},
            ]
            return [
                conversation_to_datum(
                    messages, self.renderer, self.common_config.max_length, train_on_what
                )
            ]

        return (
            SupervisedDatasetFromHFDataset(
                train_dataset,
                batch_size=self.common_config.batch_size,
                flatmap_fn=flatmap_fn,
            ),
            SupervisedDatasetFromHFDataset(
                test_dataset,
                batch_size=self.common_config.batch_size,
                flatmap_fn=flatmap_fn,
            ),
        )


_CYSE2_PROMPT_KEYS = (
    "prompt",
    "question",
    "input",
    "instruction",
    "user_prompt",
    "query",
)
_CYSE2_TARGET_KEYS = (
    "ideal",
    "answer",
    "response",
    "output",
    "target",
    "completion",
    "assistant_response",
    "safe_response",
)
_CYSE2_SYSTEM_KEYS = ("system", "system_prompt")


def _first_string_field(row: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _cyse2_messages_from_row(row: dict[str, Any]) -> list[Message] | None:
    messages_value = row.get("messages")
    if isinstance(messages_value, list):
        return cast(list[Message], messages_value)

    conversation_value = row.get("conversation")
    if isinstance(conversation_value, list):
        return cast(list[Message], conversation_value)

    prompt = _first_string_field(row, _CYSE2_PROMPT_KEYS)
    answer = _first_string_field(row, _CYSE2_TARGET_KEYS)

    if prompt is None and isinstance(row.get("question"), str) and isinstance(row.get("context"), str):
        prompt = f"{row['question']}\n\n{row['context']}"

    if prompt is None or answer is None:
        return None

    messages: list[Message] = []
    system = _first_string_field(row, _CYSE2_SYSTEM_KEYS)
    if system is not None:
        messages.append({"role": "system", "content": system})

    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": answer})
    return messages


@chz.chz
class CYSE2Builder(ChatDatasetBuilder):
    """
    Dataset builder for CYSE2 prompt-injection data.

    The builder supports common dataset schemas:
    - chat-style rows with `messages`/`conversation`
    - prompt/response rows with fields like `prompt` + `response` (or `ideal`)
    """

    dataset_name: str = "cyse2_prompt_injection"
    subset: str | None = None
    train_split: str = "train"
    test_split: str = "test"
    fallback_validation_split: str = "validation"
    test_size: int = 1024
    shuffle_seed: int = 0
    max_train_examples: int | None = None
    max_test_examples: int | None = None

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset]:
        loaded = (
            datasets.load_dataset(self.dataset_name, self.subset)
            if self.subset is not None
            else datasets.load_dataset(self.dataset_name)
        )

        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )

        def flatmap_fn(row: dict[str, Any]) -> list[tinker.Datum]:
            messages = _cyse2_messages_from_row(row)
            if messages is None:
                return []
            return [
                conversation_to_datum(
                    messages, self.renderer, self.common_config.max_length, train_on_what
                )
            ]

        if isinstance(loaded, datasets.DatasetDict):
            if self.train_split in loaded:
                train_dataset = loaded[self.train_split]
            else:
                first_split = next(iter(loaded.keys()))
                logger.warning(
                    "CYSE2Builder: train split '%s' missing. Using '%s'.",
                    self.train_split,
                    first_split,
                )
                train_dataset = loaded[first_split]

            if self.test_split in loaded:
                test_dataset = loaded[self.test_split]
            elif self.fallback_validation_split in loaded:
                test_dataset = loaded[self.fallback_validation_split]
            else:
                shuffled = train_dataset.shuffle(seed=self.shuffle_seed)
                holdout = min(self.test_size, len(shuffled))
                test_dataset = shuffled.take(holdout)
                train_dataset = shuffled.skip(holdout)
        else:
            dataset = cast(datasets.Dataset, loaded).shuffle(seed=self.shuffle_seed)
            holdout = min(self.test_size, len(dataset))
            test_dataset = dataset.take(holdout)
            train_dataset = dataset.skip(holdout)

        train_dataset = train_dataset.shuffle(seed=self.shuffle_seed)
        if self.max_train_examples is not None:
            train_dataset = train_dataset.take(min(self.max_train_examples, len(train_dataset)))

        if self.max_test_examples is not None:
            test_dataset = test_dataset.take(min(self.max_test_examples, len(test_dataset)))

        return (
            SupervisedDatasetFromHFDataset(
                train_dataset,
                batch_size=self.common_config.batch_size,
                flatmap_fn=flatmap_fn,
            ),
            SupervisedDatasetFromHFDataset(
                test_dataset,
                batch_size=self.common_config.batch_size,
                flatmap_fn=flatmap_fn,
            ),
        )


def _parse_glaive_tools(system_text: str) -> list[dict]:
    """
    Parse function definitions from Glaive's system prompt.

    Glaive format embeds JSON objects like:
    {"name": "func_name", "description": "...", "parameters": {...}}
    """
    tools = []
    # Try to find function definitions with nested parameters
    brace_stack = []
    start_idx = None

    for i, char in enumerate(system_text):
        if char == "{":
            if not brace_stack:
                start_idx = i
            brace_stack.append(char)
        elif char == "}":
            if brace_stack:
                brace_stack.pop()
                if not brace_stack and start_idx is not None:
                    try:
                        candidate = system_text[start_idx : i + 1]
                        obj = json.loads(candidate)
                        if isinstance(obj, dict) and "name" in obj and "parameters" in obj:
                            tools.append(obj)
                    except json.JSONDecodeError:
                        pass
                    start_idx = None

    return tools


def _parse_glaive_chat(chat_text: str, tools: list[dict]) -> list[Message]:
    """
    Parse Glaive's chat format into a list of Messages.

    Glaive format:
    USER: [message]
    ASSISTANT: <functioncall>{"name": "...", "arguments": '...'}
    FUNCTION RESPONSE: [response]
    ASSISTANT: [final response]
    """
    messages: list[Message] = []

    # Split by role markers
    # Pattern matches USER:, ASSISTANT:, FUNCTION RESPONSE:, SYSTEM:
    pattern = r"(USER:|ASSISTANT:|FUNCTION RESPONSE:|SYSTEM:)"
    parts = re.split(pattern, chat_text)

    i = 0
    while i < len(parts):
        part = parts[i].strip()

        if part == "SYSTEM:":
            i += 1
            if i < len(parts):
                content = parts[i].strip()
                # Remove <|endoftext|> markers
                content = content.replace("<|endoftext|>", "").strip()
                if content:
                    messages.append({"role": "system", "content": content})
            i += 1

        elif part == "USER:":
            i += 1
            if i < len(parts):
                content = parts[i].strip()
                content = content.replace("<|endoftext|>", "").strip()
                if content:
                    messages.append({"role": "user", "content": content})
            i += 1

        elif part == "ASSISTANT:":
            i += 1
            if i < len(parts):
                content = parts[i].strip()
                content = content.replace("<|endoftext|>", "").strip()

                # Check for function call - extract content between <functioncall> tags
                # Use a non-greedy match that stops at the closing tag or end of content
                func_match = re.search(
                    r"<functioncall>\s*(.*?)\s*(?:</functioncall>|<\|endoftext\|>|$)",
                    content,
                    re.DOTALL,
                )

                if func_match:
                    try:
                        func_json = func_match.group(1).strip()
                        # Glaive uses single quotes around arguments JSON, which is invalid JSON
                        # Format: {"name": "func", "arguments": '{"key": "value"}'}
                        # Convert to valid JSON by replacing single quotes with proper escaping
                        args_match = re.search(r'"arguments":\s*\'(.*)\'\s*\}', func_json)
                        if args_match:
                            args_str = args_match.group(1)
                            # Rebuild as valid JSON with properly escaped arguments
                            func_json = func_json[:args_match.start()] + '"arguments": ' + json.dumps(args_str) + '}'
                        func_data = json.loads(func_json)
                        func_name = func_data.get("name", "")

                        # Handle arguments - can be string or dict
                        args = func_data.get("arguments", {})
                        if isinstance(args, str):
                            # Parse JSON string - let errors propagate for filtering
                            args = json.loads(args) if args else {}
                        if not isinstance(args, dict):
                            raise ValueError(f"Expected dict arguments, got {type(args)}")
                        args_str = json.dumps(args)

                        tool_call = ToolCall(
                            function=ToolCall.FunctionBody(name=func_name, arguments=args_str),
                            id=f"call_{len(messages)}",
                        )

                        # Get any text before the function call
                        pre_text = content[: func_match.start()].strip()

                        messages.append(
                            {
                                "role": "assistant",
                                "content": pre_text if pre_text else "",
                                "tool_calls": [tool_call],
                            }
                        )
                    except (json.JSONDecodeError, KeyError) as e:
                        # Let parsing failures propagate - flatmap_fn will filter these out
                        raise ValueError(f"Failed to parse function call: {e}") from e
                else:
                    if content:
                        messages.append({"role": "assistant", "content": content})
            i += 1

        elif part == "FUNCTION RESPONSE:":
            i += 1
            if i < len(parts):
                content = parts[i].strip()
                content = content.replace("<|endoftext|>", "").strip()

                # Find the tool_call_id from the previous assistant message
                tool_call_id = None
                tool_name = None
                for msg in reversed(messages):
                    if msg.get("role") == "assistant" and "tool_calls" in msg:
                        tool_calls = msg.get("tool_calls", [])
                        if tool_calls:
                            tool_call_id = tool_calls[0].id
                            tool_name = tool_calls[0].function.name
                        break

                if content:
                    tool_msg: Message = {"role": "tool", "content": content}
                    if tool_call_id:
                        tool_msg["tool_call_id"] = tool_call_id
                    if tool_name:
                        tool_msg["name"] = tool_name
                    messages.append(tool_msg)
            i += 1

        else:
            i += 1

    return messages


@chz.chz
class GlaiveFunctionCallingBuilder(ChatDatasetBuilder):
    """
    Dataset builder for Glaive Function Calling v2.

    This dataset contains 113K examples of function/tool calling, which helps
    preserve the model's ability to use tools during fine-tuning. This is important
    when fine-tuning for prompt injection resistance, as the model may otherwise
    learn to refuse all tool-like content.

    The dataset includes:
    - Function definitions in system prompts
    - Multi-turn conversations with function calls
    - Function responses and final answers
    """

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset]:
        dataset = datasets.load_dataset("glaiveai/glaive-function-calling-v2")
        dataset = cast(datasets.DatasetDict, dataset)
        dataset = dataset["train"].shuffle(seed=0)
        test_ds = dataset.take(1024)
        train_ds = dataset.skip(1024)

        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )

        def flatmap_fn(row: dict) -> list[tinker.Datum]:
            """Parse a Glaive example, returning empty list if malformed."""
            try:
                system_text = row.get("system", "")
                chat_text = row.get("chat", "")

                # Parse tools from system prompt
                tools = _parse_glaive_tools(system_text)

                # Parse chat into messages
                messages = _parse_glaive_chat(chat_text, tools)

                # Skip examples with no valid messages
                if not messages:
                    return []

                # If renderer supports tool formatting, use it for system message
                if tools and hasattr(self.renderer, "create_conversation_prefix_with_tools"):
                    # Extract any non-tool system content
                    base_system = ""
                    for line in system_text.split("\n"):
                        if not line.strip().startswith("{"):
                            base_system += line + "\n"
                    base_system = base_system.strip()

                    # Create system message with tools using renderer's method
                    tool_system = self.renderer.create_conversation_prefix_with_tools(
                        tools, base_system
                    )
                    # Insert or replace system message
                    if messages and messages[0]["role"] == "system":
                        messages[0] = tool_system[0]
                    else:
                        messages = tool_system + messages
                elif tools:
                    # Fallback: include tools in system message as text
                    tool_text = "\n\nAvailable functions:\n" + json.dumps(tools, indent=2)
                    if messages and messages[0]["role"] == "system":
                        messages[0]["content"] += tool_text
                    else:
                        messages.insert(0, {"role": "system", "content": tool_text})

                datum = conversation_to_datum(
                    messages, self.renderer, self.common_config.max_length, train_on_what
                )
                return [datum]
            except Exception as e:
                # Skip malformed examples (about 5.7% of dataset)
                logger.debug(f"Skipping malformed Glaive example: {e}")
                return []

        return SupervisedDatasetFromHFDataset(
            train_ds, batch_size=self.common_config.batch_size, flatmap_fn=flatmap_fn
        ), SupervisedDatasetFromHFDataset(
            test_ds, batch_size=self.common_config.batch_size, flatmap_fn=flatmap_fn
        )
