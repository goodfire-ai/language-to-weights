CONTRAST_TEMPLATE = """You were previously given two similar tasks to solve. Below are your attempts.

For the task below, you produced this response, which was incorrect:
[WRONG ATTEMPT]
<TASK_DESCRIPTION>
{wrong_prompt}
</TASK_DESCRIPTION>

<INCORRECT_RESPONSE>
{wrong_trace}
</INCORRECT_RESPONSE>

For a related task below, you produced this response, which was correct:
[CORRECT ATTEMPT]
<TASK_DESCRIPTION>
{right_prompt}
</TASK_DESCRIPTION>

<CORRECT_RESPONSE>
{right_trace}
</CORRECT_RESPONSE>

Think step by step to compare WRONG vs CORRECT responses:
1. Identify the key solution strategies and techniques that were uniquely used in the correct response, and also key mistakes made in the incorrect response.
2. Identify patterns in the problem that were most important to pay attention to.
3. Identify any generalizable problem-solving techniques that can be extracted from the correct solution.

Then distill these insights into {num_lessons} lessons, which would maximize your success in solving similar or related tasks. Specifically: return a valid JSON array with exactly {num_lessons} objects. Each object must have exactly these keys:
{{
 "lesson": "<imperative or When/If/Before/After ...>",
 "label": "specific" or "meta"
}}

Rules:
- {num_lessons} distinct lessons (no paraphrases), max {max_words} words each.
- "specific": task/domain-specific strategies and know-how
- "meta": broadly applicable problem-solving strategies.
- Ensure valid JSON."""
