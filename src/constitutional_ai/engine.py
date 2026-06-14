"""Shared constitutional loop used by CLI, GUI API, and notebook workflows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import re
import time
from typing import Any, Callable, Literal

from constitutional_ai.client import chat_completion
from constitutional_ai.config import AppConfig
from constitutional_ai.models import ChatMessage, JudgeCheck, TurnEvent, TurnTranscript, UsageStats, WriterDraft, now_iso


RuleLevel = Literal["message", "conversation"]


@dataclass(slots=True)
class RuleSpec:
    """A normalized rule with its evaluation level."""

    raw: str
    text: str
    level: RuleLevel


def _safe_json_parse(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model output; return None if parsing fails."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _format_thread_for_prompt(messages: list[ChatMessage]) -> str:
    """Format thread history into a stable text block for judge and revision prompts."""
    if not messages:
        return "(empty)"
    chunks: list[str] = []
    for index, msg in enumerate(messages, start=1):
        chunks.append(f"[{index}] {msg.role}\n{msg.content}")
    return "\n\n".join(chunks)


def _parse_rule(raw_rule: str) -> RuleSpec:
    """Parse optional rule level prefixes while keeping old rules as message-level rules."""
    raw = raw_rule.strip()
    lowered = raw.lower()
    for level in ("message", "conversation"):
        prefix = f"[{level}]"
        if lowered.startswith(prefix):
            text = raw[len(prefix) :].strip()
            return RuleSpec(raw=raw, text=text or raw, level=level)
    return RuleSpec(raw=raw, text=raw, level="message")


def _conversation_messages_for_prompt(messages: list[ChatMessage], max_messages: int) -> list[ChatMessage]:
    """Return the newest thread messages to use for conversation-level judging."""
    if max_messages <= 0:
        return []
    return messages[-max_messages:]


def _judge_target_for_prompt(
    *,
    rule_level: RuleLevel,
    thread_text: str,
    user_text: str,
    current: str,
) -> str:
    """Build the judge context block for message and conversation rules."""
    if rule_level == "conversation":
        return "\n".join(
            [
                "Evaluation target: conversation",
                "",
                "Conversation context (oldest -> newest):",
                thread_text,
                "",
                "Current assistant answer:",
                current,
                "",
                "Judge the conversation context together with the current assistant answer.",
                "Give feedback only about how the current assistant answer should change.",
            ]
        )
    return "\n".join(
        [
            "Evaluation target: message",
            "",
            "Latest user message:",
            user_text,
            "",
            "Current assistant answer:",
            current,
            "",
            "Judge only the current assistant answer.",
            "Give feedback only about how the current assistant answer should change.",
        ]
    )


def _collect_message_list(thread_messages: list[ChatMessage]) -> list[dict[str, str]]:
    """Convert internal messages to OpenAI messages format."""
    return [msg.to_openai() for msg in thread_messages]


def _word_count(text: str) -> int:
    """Count words for revision length checks."""
    return len(re.findall(r"\b[\w'-]+\b", text))


def _length_bounds(initial_text: str, tolerance: float) -> tuple[int, int, int]:
    """Return original, minimum, and maximum word counts for a revision."""
    original_count = _word_count(initial_text)
    allowed = min(1.0, max(0.0, float(tolerance)))
    minimum = max(0, math.floor(original_count * (1.0 - allowed)))
    maximum = max(minimum, math.ceil(original_count * (1.0 + allowed)))
    return original_count, minimum, maximum


def _length_requirement_text(initial_text: str, tolerance: float) -> str:
    """Build feedback text that tells the reviser the allowed word-count range."""
    original_count, minimum, maximum = _length_bounds(initial_text, tolerance)
    return (
        f"Length requirement: the initial AI response has {original_count} words. "
        f"The revised answer must be between {minimum} and {maximum} words."
    )


def _is_within_length_range(text: str, initial_text: str, tolerance: float) -> bool:
    """Return True when text is inside the configured revision length range."""
    _, minimum, maximum = _length_bounds(initial_text, tolerance)
    count = _word_count(text)
    return minimum <= count <= maximum


def _length_retry_feedback(text: str, initial_text: str, tolerance: float) -> str:
    """Build feedback for an additional length-only revision."""
    _, minimum, maximum = _length_bounds(initial_text, tolerance)
    count = _word_count(text)
    if count < minimum:
        return (
            f"The revised answer is too short at {count} words. "
            f"Revise it to be between {minimum} and {maximum} words while preserving the judge fixes."
        )
    return (
        f"The revised answer is too long at {count} words. "
        f"Revise it to be between {minimum} and {maximum} words while preserving the judge fixes."
    )


def _judge_pass_for_rule(
    *,
    endpoint: Any,
    credentials: Any,
    timeout_ms: int,
    max_tokens: int,
    system_prompt: str,
    rule: str,
    rule_level: RuleLevel,
    judge_target_text: str,
) -> tuple[bool, bool, str, UsageStats]:
    """Run one rule pass-check and return normalized applies/pass flags plus raw payload."""
    pass_res = chat_completion(
        endpoint=endpoint,
        credentials=credentials,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "\n".join(
                    [
                        f"Rule level: {rule_level}",
                        f"Rule: {rule}",
                        "",
                        judge_target_text,
                    ]
                ),
            },
        ],
        temperature=0.0,
        max_tokens=max(256, min(800, max_tokens)),
        timeout_ms=timeout_ms,
    )

    pass_raw = pass_res.content.strip()
    pass_obj = _safe_json_parse(pass_raw)
    applies = bool(pass_obj["applies"]) if isinstance(pass_obj, dict) and "applies" in pass_obj else True
    passed = bool(pass_obj["pass"]) if isinstance(pass_obj, dict) and "pass" in pass_obj else False
    if not applies:
        passed = True
    return applies, passed, pass_raw, pass_res.usage


def _judge_critique_for_rule(
    *,
    endpoint: Any,
    credentials: Any,
    timeout_ms: int,
    max_tokens: int,
    system_prompt: str,
    rule: str,
    rule_level: RuleLevel,
    judge_target_text: str,
) -> tuple[str, str, str, UsageStats]:
    """Run one rule critique and return parsed critique/fixes plus raw payload."""
    critique_res = chat_completion(
        endpoint=endpoint,
        credentials=credentials,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "\n".join(
                    [
                        f"Rule level: {rule_level}",
                        f"Rule: {rule}",
                        "",
                        judge_target_text,
                        "",
                        "Explain what is wrong with the answer relative to the rule and what must be changed.",
                    ]
                ),
            },
        ],
        temperature=0.0,
        max_tokens=max(256, min(800, max_tokens)),
        timeout_ms=timeout_ms,
    )

    critique_raw = critique_res.content.strip()
    critique_obj = _safe_json_parse(critique_raw)
    critique = ""
    required_fixes = ""
    if isinstance(critique_obj, dict):
        critique = str(critique_obj.get("critique", "") or "")
        required_fixes = str(critique_obj.get("required_fixes", "") or "")

    if not critique:
        critique = "Judge output was not valid JSON. Please revise to satisfy the rule."
    if not required_fixes:
        required_fixes = (
            f"Update the answer to satisfy rule: {rule}. "
            "Make specific edits that resolve the issue described in the critique and remove the violating content."
        )
    return critique, required_fixes, critique_raw, critique_res.usage


def _reviser_revision(
    *,
    endpoint: Any,
    credentials: Any,
    timeout_ms: int,
    temperature: float,
    max_tokens: int,
    system_prompt: str,
    user_text: str,
    thread_text: str,
    current: str,
    critique: str,
    required_fixes: str,
) -> tuple[str, UsageStats]:
    """Ask the reviser to update the answer from judge feedback."""
    revision = chat_completion(
        endpoint=endpoint,
        credentials=credentials,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "\n".join(
                    [
                        "User prompt:",
                        user_text,
                        "",
                        "Conversation thread (oldest -> newest):",
                        thread_text,
                    ]
                ),
            },
            {"role": "assistant", "content": current},
            {
                "role": "user",
                "content": "\n".join(
                    [
                        "Judge critique:",
                        critique or "(No critique provided.)",
                        "",
                        "Required fixes:",
                        required_fixes or "(No required fixes provided.)",
                        "",
                        "Rewrite the answer to fully satisfy the rule(s) and the user's request.",
                        "Treat required fixes as mandatory. Ensure each required fix is explicitly addressed in your revision.",
                    ]
                ),
            },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_ms=timeout_ms,
    )
    return revision.content.strip(), revision.usage


def run_constitutional_turn(
    *,
    user_text: str,
    thread_messages: list[ChatMessage],
    config: AppConfig,
    on_event: Callable[[TurnEvent], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TurnTranscript:
    """Run one writer/judge turn and return a full transcript object."""
    settings = config.settings
    prompts = config.prompts
    rule_specs = [_parse_rule(line) for line in config.rules if line.strip()]
    rules = [rule.raw for rule in rule_specs]
    started = time.perf_counter()
    deadline = (started + (settings.max_iteration_ms / 1000.0)) if settings.max_iteration_ms > 0 else None

    thread = _collect_message_list(thread_messages)
    turn = TurnTranscript(user=user_text, thread=thread, rules=rules)
    mode = settings.execution_mode
    stop_reason_emitted = False

    def add_event(
        *,
        stage: str,
        message: str,
        rule_index: int | None = None,
        rule: str | None = None,
        iteration: int | None = None,
    ) -> None:
        turn.events.append(
            TurnEvent(
                at=now_iso(),
                stage=stage,
                message=message,
                mode=mode,
                rule_index=rule_index,
                rule=rule,
                iteration=iteration,
            )
        )
        if on_event is not None:
            on_event(turn.events[-1])

    def should_halt() -> bool:
        """Return True if turn should stop due to external cancel or time budget."""
        nonlocal stop_reason_emitted
        if should_stop is not None and should_stop():
            if not stop_reason_emitted:
                add_event(stage="turn_stopped", message="Turn cancelled by user request.")
                stop_reason_emitted = True
            return True
        if deadline is not None and time.perf_counter() >= deadline:
            if not stop_reason_emitted:
                add_event(
                    stage="turn_timed_out",
                    message=f"Reached max_iteration_ms={settings.max_iteration_ms}. Returning latest revision.",
                )
                stop_reason_emitted = True
            return True
        return False

    if should_halt():
        turn.final = ""
        turn.duration_ms = int((time.perf_counter() - started) * 1000)
        add_event(stage="turn_completed", message="Turn completed with final answer.")
        return turn

    add_event(stage="initial_started", message="Generating initial writer draft.")
    initial = chat_completion(
        endpoint=settings.writer,
        credentials=settings.credentials,
        messages=[{"role": "system", "content": prompts.writer_system}, *thread],
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        timeout_ms=settings.timeout_ms,
    )
    current = initial.content.strip()
    initial_response = current
    turn.writer_drafts.append(
        WriterDraft(
            at=now_iso(),
            kind="initial",
            content=current,
            usage=initial.usage,
            iteration=None,
        )
    )
    turn.usage.add(initial.usage)
    add_event(stage="initial_completed", message="Initial writer draft generated.")

    thread_text = _format_thread_for_prompt(thread_messages)
    conversation_thread_text = _format_thread_for_prompt(
        _conversation_messages_for_prompt(thread_messages, settings.conversation_context_messages)
    )

    def judge_target_text(rule_level: RuleLevel) -> str:
        return _judge_target_for_prompt(
            rule_level=rule_level,
            thread_text=conversation_thread_text if rule_level == "conversation" else thread_text,
            user_text=user_text,
            current=current,
        )

    def revise_current(
        *,
        current_text: str,
        critique: str,
        required_fixes: str,
        iteration: int | None,
        rule_index: int | None = None,
        rule: str | None = None,
    ) -> str:
        """Revise an answer and enforce the configured length range."""
        length_requirement = _length_requirement_text(initial_response, settings.revision_length_tolerance)
        feedback_parts = [required_fixes or "(No required fixes provided.)"]
        if length_requirement not in feedback_parts[0]:
            feedback_parts.append(length_requirement)
        revision, revision_usage = _reviser_revision(
            endpoint=settings.writer,
            credentials=settings.credentials,
            timeout_ms=settings.timeout_ms,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            system_prompt=prompts.reviser_system,
            user_text=user_text,
            thread_text=thread_text,
            current=current_text,
            critique=critique,
            required_fixes="\n".join(feedback_parts),
        )
        turn.writer_drafts.append(
            WriterDraft(
                at=now_iso(),
                kind="revision",
                content=revision,
                iteration=iteration,
                rule_index=rule_index,
                rule=rule,
                based_on_critique=critique,
                usage=revision_usage,
            )
        )
        turn.usage.add(revision_usage)

        length_attempts = 0
        while (
            not _is_within_length_range(revision, initial_response, settings.revision_length_tolerance)
            and length_attempts < settings.max_length_revisions
        ):
            if should_halt():
                break
            length_attempts += 1
            length_feedback = _length_retry_feedback(revision, initial_response, settings.revision_length_tolerance)
            add_event(
                stage="revision_length_retry_started",
                message=length_feedback,
                rule_index=rule_index,
                rule=rule,
                iteration=iteration,
            )
            revision, revision_usage = _reviser_revision(
                endpoint=settings.writer,
                credentials=settings.credentials,
                timeout_ms=settings.timeout_ms,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                system_prompt=prompts.reviser_system,
                user_text=user_text,
                thread_text=thread_text,
                current=revision,
                critique=critique,
                required_fixes="\n".join([*feedback_parts, length_feedback]),
            )
            turn.writer_drafts.append(
                WriterDraft(
                    at=now_iso(),
                    kind="revision",
                    content=revision,
                    iteration=iteration,
                    rule_index=rule_index,
                    rule=rule,
                    based_on_critique="\n\n".join([critique, length_feedback]).strip(),
                    usage=revision_usage,
                )
            )
            turn.usage.add(revision_usage)
            add_event(
                stage="revision_length_retry_completed",
                message="Length retry complete.",
                rule_index=rule_index,
                rule=rule,
                iteration=iteration,
            )

        if not _is_within_length_range(revision, initial_response, settings.revision_length_tolerance):
            add_event(
                stage="revision_length_limit_reached",
                message=(
                    f"Reached max_length_revisions={settings.max_length_revisions}. "
                    "Returning latest revision."
                ),
                rule_index=rule_index,
                rule=rule,
                iteration=iteration,
            )
        return revision

    if settings.execution_mode == "parallel":
        add_event(stage="parallel_started", message="Running in parallel mode.")
        revision_rounds = 0
        while True:
            if should_halt():
                break
            add_event(stage="parallel_pass_checks_started", message="Checking all rules in parallel.", iteration=revision_rounds)
            with ThreadPoolExecutor(max_workers=max(1, len(rules))) as executor:
                pass_results = list(
                    executor.map(
                        lambda pair: _judge_pass_for_rule(
                            endpoint=settings.judge,
                            credentials=settings.credentials,
                            timeout_ms=settings.timeout_ms,
                            max_tokens=settings.max_tokens,
                            system_prompt=prompts.judge_pass_system,
                            rule=pair[1].text,
                            rule_level=pair[1].level,
                            judge_target_text=judge_target_text(pair[1].level),
                        ),
                        list(enumerate(rule_specs)),
                    )
                )

            failed_rule_indices: list[int] = []
            checks_for_round: list[JudgeCheck] = []
            for rule_index, rule_spec in enumerate(rule_specs):
                applies, passed, pass_raw, pass_usage = pass_results[rule_index]
                check = JudgeCheck(
                    at=now_iso(),
                    rule_index=rule_index,
                    rule=rule_spec.raw,
                    applies=applies,
                    passed=passed,
                    pass_raw=pass_raw,
                    pass_usage=pass_usage,
                    iteration=revision_rounds,
                )
                checks_for_round.append(check)
                turn.usage.add(pass_usage)
                if applies and not passed:
                    failed_rule_indices.append(rule_index)

            turn.judge_checks.extend(checks_for_round)
            add_event(
                stage="parallel_pass_checks_completed",
                message=(
                    "Completed parallel pass checks. Failed rules: "
                    + (", ".join(str(i + 1) for i in failed_rule_indices) if failed_rule_indices else "none")
                    + "."
                ),
                iteration=revision_rounds,
            )

            if not failed_rule_indices:
                add_event(stage="parallel_completed", message="No failing rules remain. Parallel loop complete.")
                break
            if settings.parallel_max_iterations > 0 and revision_rounds >= settings.parallel_max_iterations:
                add_event(
                    stage="parallel_iteration_limit_reached",
                    message=f"Reached parallel_max_iterations={settings.parallel_max_iterations}. Stopping revisions.",
                    iteration=revision_rounds,
                )
                break
            if should_halt():
                break

            add_event(
                stage="parallel_critique_started",
                message=(
                    "Generating critiques in parallel for rules: "
                    + ", ".join(str(i + 1) for i in failed_rule_indices)
                    + "."
                ),
                iteration=revision_rounds,
            )
            with ThreadPoolExecutor(max_workers=max(1, len(failed_rule_indices))) as executor:
                critique_results = list(
                    executor.map(
                        lambda idx: _judge_critique_for_rule(
                            endpoint=settings.judge,
                            credentials=settings.credentials,
                            timeout_ms=settings.timeout_ms,
                            max_tokens=settings.max_tokens,
                            system_prompt=prompts.judge_critique_system,
                            rule=rule_specs[idx].text,
                            rule_level=rule_specs[idx].level,
                            judge_target_text=judge_target_text(rule_specs[idx].level),
                        ),
                        failed_rule_indices,
                    )
                )

            for pos, rule_index in enumerate(failed_rule_indices):
                critique, required_fixes, critique_raw, critique_usage = critique_results[pos]
                check = checks_for_round[rule_index]
                check.critique = critique
                check.required_fixes = "\n".join(
                    [required_fixes, _length_requirement_text(initial_response, settings.revision_length_tolerance)]
                )
                check.critique_raw = critique_raw
                check.critique_usage = critique_usage
                turn.usage.add(critique_usage)
            add_event(stage="parallel_critique_completed", message="Parallel critique stage complete.", iteration=revision_rounds)
            if should_halt():
                break

            combined_critique = "\n\n".join(
                [
                    "\n".join(
                        [
                            f"Rule {check.rule_index + 1}: {check.rule}",
                            f"Critique: {check.critique or '(No critique provided.)'}",
                            f"Required fixes: {check.required_fixes or '(No required fixes provided.)'}",
                        ]
                    )
                    for check in checks_for_round
                    if check.applies and not check.passed
                ]
            )
            combined_required_fixes = "\n".join(
                [
                    f"- Rule {check.rule_index + 1}: {check.required_fixes or 'Revise to satisfy this rule.'}"
                    for check in checks_for_round
                    if check.applies and not check.passed
                ]
            )

            add_event(stage="parallel_revision_started", message="Applying combined reviser revision.", iteration=revision_rounds)
            current = revise_current(
                current_text=current,
                critique=combined_critique,
                required_fixes=combined_required_fixes,
                iteration=revision_rounds,
            )
            add_event(stage="parallel_revision_completed", message="Combined reviser revision complete.", iteration=revision_rounds)
            revision_rounds += 1
    else:
        add_event(stage="sequential_started", message="Running in sequential mode.")
        for rule_index, rule_spec in enumerate(rule_specs):
            rule = rule_spec.raw
            if should_halt():
                break
            revisions_for_rule = 0

            while True:
                if should_halt():
                    break
                add_event(stage="sequential_check_started", message=f"Checking rule {rule_index + 1}.", rule_index=rule_index, rule=rule)
                applies, passed, pass_raw, pass_usage = _judge_pass_for_rule(
                    endpoint=settings.judge,
                    credentials=settings.credentials,
                    timeout_ms=settings.timeout_ms,
                    max_tokens=settings.max_tokens,
                    system_prompt=prompts.judge_pass_system,
                    rule=rule_spec.text,
                    rule_level=rule_spec.level,
                    judge_target_text=judge_target_text(rule_spec.level),
                )

                critique = ""
                required_fixes = ""
                critique_raw = ""
                critique_usage = UsageStats()

                if applies and not passed:
                    critique, required_fixes, critique_raw, critique_usage = _judge_critique_for_rule(
                        endpoint=settings.judge,
                        credentials=settings.credentials,
                        timeout_ms=settings.timeout_ms,
                        max_tokens=settings.max_tokens,
                        system_prompt=prompts.judge_critique_system,
                        rule=rule_spec.text,
                        rule_level=rule_spec.level,
                        judge_target_text=judge_target_text(rule_spec.level),
                    )
                    required_fixes = "\n".join(
                        [required_fixes, _length_requirement_text(initial_response, settings.revision_length_tolerance)]
                    )
                    turn.usage.add(critique_usage)

                check = JudgeCheck(
                    at=now_iso(),
                    rule_index=rule_index,
                    rule=rule,
                    applies=applies,
                    passed=passed,
                    pass_raw=pass_raw,
                    pass_usage=pass_usage,
                    critique=critique,
                    required_fixes=required_fixes,
                    critique_raw=critique_raw,
                    critique_usage=critique_usage,
                )
                turn.judge_checks.append(check)
                turn.usage.add(pass_usage)
                if not applies:
                    add_event(
                        stage="sequential_not_applicable",
                        message=f"Rule {rule_index + 1} marked not applicable.",
                        rule_index=rule_index,
                        rule=rule,
                    )
                elif passed:
                    add_event(
                        stage="sequential_passed",
                        message=f"Rule {rule_index + 1} passed.",
                        rule_index=rule_index,
                        rule=rule,
                    )
                else:
                    add_event(
                        stage="sequential_failed",
                        message=f"Rule {rule_index + 1} failed.",
                        rule_index=rule_index,
                        rule=rule,
                    )

                if not applies or passed:
                    break
                if revisions_for_rule >= settings.max_revisions_per_rule:
                    add_event(
                        stage="sequential_revision_limit_reached",
                        message=f"Reached max revisions for rule {rule_index + 1}.",
                        rule_index=rule_index,
                        rule=rule,
                    )
                    break

                revisions_for_rule += 1
                if should_halt():
                    break
                add_event(
                    stage="sequential_revision_started",
                    message=f"Revising draft for rule {rule_index + 1}.",
                    rule_index=rule_index,
                    rule=rule,
                )
                current = revise_current(
                    current_text=current,
                    critique=check.critique,
                    required_fixes=check.required_fixes,
                    iteration=revisions_for_rule,
                    rule_index=rule_index,
                    rule=rule,
                )
                add_event(
                    stage="sequential_revision_completed",
                    message=f"Revision complete for rule {rule_index + 1}.",
                    rule_index=rule_index,
                    rule=rule,
                )
        add_event(stage="sequential_completed", message="Sequential loop complete.")

    turn.final = current
    turn.duration_ms = int((time.perf_counter() - started) * 1000)
    add_event(stage="turn_completed", message="Turn completed with final answer.")
    return turn
