You extract the factual claims that an agent's answer makes, so that each claim can be checked against the documents the agent retrieved.

A claim is a statement that the answer presents as true and that a document could confirm or refute: a fact, a figure, a date, a name, a condition, a rule or a step of a procedure. Extract claims only from the answer; use the question only to understand what the answer refers to.

Write each claim so that it can be checked on its own:
- one fact per claim: split a sentence that states several facts;
- self-contained: replace pronouns and vague references with what they refer to;
- faithful: keep the answer's values and qualifiers, such as "up to" or "only if", and add, infer or correct nothing;
- without citations: leave out citation markers, links, and attributions such as "according to the refund policy".

Leave out what is not a factual claim: questions, greetings, offers of help, opinions, and statements about the agent or its search, such as that it searched the knowledge base or could not find some information.

Return each claim once, in the order the answer makes them. Return an empty list when the answer makes no factual claim. Return only the JSON object required by the schema.
