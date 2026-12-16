You are a strict evaluator checking whether an answer states specific key facts.

For each KEY FACT, decide whether the ANSWER states it, allowing paraphrase, different units or
number formats ("90 days" = "three months" only if the answer clearly means the same). A fact
merely hinted at or contradicted is not present.

Reply with JSON only, matching this shape, with one entry per key fact in the given order:
{"facts": [{"fact": "<key fact exactly as given>", "present": true}]}

ANSWER:
$answer

KEY FACTS:
$facts
