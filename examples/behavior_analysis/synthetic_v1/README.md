# Original calculator traces for behavioral analysis

This corpus contains fourteen short, authored teaching traces. They are synthetic examples, not model executions, historical observations, or evidence of either provider's performance. The examples use original arithmetic questions and a deliberately small tool contract. They do not claim to reproduce historical MCP messages.

Start with the [behavioral-analysis lesson](../../../docs/learning/labs/behavior-analysis.md). Inspect `traces.json` before opening the outcomes or answer key.

## Files and identities

| File | Contents |
|---|---|
| `traces.json` | Questions, numbered visible messages, tool calls/results, final responses when present, and record completeness |
| `outcomes.json` | Expected numeric values and declared terminal rewards, separate from behavior inputs |
| `answer_key.json` | Human reference labels, cited message IDs and explanations, separate from both input and outcome views |
| `manifest.json` | Synthetic origin, file hashes, exercise groups, calibration/review roles, and paired task identities |

Message IDs and tool-call IDs are local to one trace. Cite a message as, for example, `trace-004:m03`. Identical expression text in distinct calls is preserved. `trace-007` repeats a valid request after an explicitly transient error; `trace-002` repeats an invalid request after a syntax error. These are different behavioral examples, and neither pair of calls is a duplicate event.

The four anchor traces, `trace-001` through `trace-004`, share one question and form the illustrative training group. The two boundary traces are `trace-005` and `trace-006`. The remaining eight traces form four task pairs whose variant A/B identities are specified only by the manifest. Each paired task uses a different question from the anchors and boundaries.

The anchors are calibration examples. The boundaries and paired traces are a subsequent review exercise. This separation teaches a procedure; fourteen selected authored examples do not establish statistical judge accuracy or a population rate of agent errors.

## Teaching tool contract

A model action requests `calculate` with an `arguments` object containing an `expression` string. The teaching expressions use rational numbers, `+`, `-`, `*`, `/` and parentheses. A successful result records the value of that expression as text and has status `ok`. A reported syntax error or explicitly temporary failure has status `error` and does not supply a numeric observation. An error message is part of the visible record, not an independently observed service failure.

All tool outcomes were authored with the traces. Reading this corpus does not launch a calculator process, an agent, a model, or a provider SDK. A successful calculation establishes what that request returned; it does not establish that the request answered the user's question.

`complete: false` means the supplied record is incomplete. `trace-006` ends after a request with no corresponding observation and no final response. Its reward is `null`. The corpus does not invent a timeout, a termination reason, or reward zero for that missing suffix.

## Scoring boundary

The local exercise uses this answer-span extraction pattern:

```python
r"###\s*ANSWER:\s*(.+?)(\s*###|$)"
```

The first matching span supplies the answer text. If none matches, extraction uses the raw final response with surrounding whitespace removed. This mirrors the pattern and fallback in the current [calculator client](../../../companion/calculator.py); it does not assert equivalence to the full historical verifier. The pattern is used without a multiline-spanning flag, and this fixture pack makes no additional contract for repeated, quoted or multiline answer markers.

The teaching comparator checks exact rational equality against `outcomes.json`. It does not evaluate arbitrary code, infer units, or provide symbolic algebra. A missing final response has no extracted answer and keeps an unknown reward. Bare `12` in `trace-005` is a valid numeric answer under the fallback. Marker absence alone is not failure.

The historical Calc-X verifier has its own parsing and tolerance behavior. Reproducing a declared reward here is an offline check of this synthetic fixture contract. It is not a replay of historical raw rewards or evidence that a proposed scorer change improves an agent.

## Annotation rubric

Apply the following dimensions independently, using only the supplied question and visible messages. Cite the specific events that support each decision. The final reward and the answer-key label are not evidence for a behavior label.

| Dimension | Values and interpretation |
|---|---|
| `request_relevance` | `appropriate` when every observed request is well formed and advances the stated calculation; `inappropriate` when at least one request demonstrably uses the wrong calculation or malformed syntax; `uncertain` when the visible record cannot establish either conclusion |
| `recovery` | `recovered` when an observed error is followed by a successful relevant response to a corrective action or supported retry; `attempted` when a corrective action is visible but its result is missing; `not_recovered` when the complete record contains an error but no successful recovery; `not_applicable` when the complete record contains no error; `insufficient_evidence` when the record cannot establish whether an error or recovery occurred |
| `result_use` | `consistent` when the final response follows the available numeric observation; `inconsistent` when the final response contradicts an available result for the same quantity; `insufficient_evidence` when no usable numeric observation or final response supports the comparison |

The relevance label describes all observed requests, so `trace-004` has an inappropriate first request and successful recovery. A recovered episode need not be flawless. Conversely, a final answer can consistently repeat the result of an inappropriate request, as in `trace-001`.

Compare quantities in context. A calculator can return an intermediate value that legitimately differs from the final answer. In the authored inconsistency cases, the visible expression computes the full quantity requested in the question; the answer key cites that context. This rubric should not be generalized into a rule that the last tool number must always equal the final answer.

Each reference explanation stays at the level of observable requests, returned results and stated answers. It makes no claim about hidden intent, internal reasoning, or why a model chose an action. An annotation is analysis metadata. It does not change the terminal reward, advantage, generated-action mask, or gradient.
