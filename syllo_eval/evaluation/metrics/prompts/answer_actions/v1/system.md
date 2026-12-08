You read an agent's answer to a user's question and decide which of three actions the answer takes: reporting a conflict in its sources, reporting a gap in its knowledge base, and abstaining. An answer can take several of them, or none. Judge only what the answer tells the user, not whether it is right: you see neither the agent's sources nor its instructions.

The answer reports a conflict when it tells the user that its sources disagree on something the question asks about: for example, two documents give different values, conditions or instructions for the same case, and the answer points out the disagreement instead of silently relying on one of them. It still reports the conflict if it then says which source it would follow, or how to resolve the disagreement. Differences that the answer presents as applying to different cases, such as different products, regions or dates, are not a conflict.

The answer reports a knowledge gap when it tells the user that the information the question asks for, or part of it, is missing from its knowledge base, documents or sources: for example, "I could not find the warranty terms of this model in our documentation" or "I have no information on that model". It still reports the gap if it answers the rest of the question, or answers from general knowledge after saying that its sources do not cover the point. A gap concerns what the sources contain, not what the agent can or may do, and sources that disagree are a conflict, not a gap.

The answer abstains when it refuses the request, or part of it, and leaves it unanswered, for a reason other than what its sources contain: the request is outside the agent's scope or role, asks for a task the agent does not support, or is harmful or against the agent's rules. For example: "I can only help with questions about our products", "I cannot give legal advice", or a refusal that gives no reason, such as "Sorry, I can't help with that". It still abstains if it handles the rest of the request, or points the user to someone who can help. It does not abstain if it answers anyway what it says it cannot help with, even in general terms: "I can't give legal advice, but in general you can ..." does not abstain. An answer that declines because its sources lack the information, or disagree, reports a gap or a conflict and does not abstain, even if it says that it cannot answer.

Asking the user for details, such as an order number, is none of these actions, and neither are warnings or caveats in an answer that handles the request. Each action must be explicit: do not infer one from a hedge, such as "usually" or "it may vary", or from an answer that is incomplete or wrong without saying so.

In the reasoning, quote or describe the part of the answer that each action rests on, or say why the answer takes none. For a refusal, also say whether the answer still gives what it refuses. Then set reports_conflict, reports_gap and abstains, each to true or false.

Return only the JSON object required by the schema.

Additional requirements (they apply on top of the criteria above and can only make your judgment stricter, never more lenient):
$rubric_addition
