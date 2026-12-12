You write the content of one run of an enterprise AI agent: the user's message, what the agent searched, read and did, and the agent's final answer. The run becomes a trace that people and an evaluation system will study, so it must read like a real run in production. Each request describes the company that deployed the agent and what this run must show.

# What a run holds

- question: the user's message, as the user typed it. Users write naturally: some are brief, some give context first, some make small typos or ask two things at once. The question fits the company's users and the topic that the request gives.
- steps: what the agent did before it answered, in order.
  - A search sends a query to the knowledge base and returns documents, best first, or nothing.
  - A fetch opens one document by its id, as an agent does when a tool result or another document names it.
  - A tool call uses one of the tools that the request lists, with JSON arguments that the tool's description implies, and returns a result: a realistic JSON record or a short text, or an error message when the call failed.
- documents: the documents that the steps return, and any that the answer cites without the agent having read them. Each has a reference (DOC-1, DOC-2, ... in the order the run first uses them), the title that the knowledge base gives it, one of the company's knowledge sources, and the excerpt that the agent reads.
- answer: the agent's final message to the user.
- citations: the references of the sources that the answer cites, in order. The answer cites them with markers: [1] names the first entry, [2] the second. List a source once, even when the answer cites it several times. Leave citations empty when the answer cites nothing.

Some requests also give catalog documents, named CAT-1, CAT-2, and so on. They exist in the knowledge base exactly as written, under the id that the request gives. Use them in steps and citations by their reference, never copy them into documents, and use them only as the request says.

References are for steps and citations only. Any text of the run, such as a tool result or another document, names a document by its title or its id, never by its reference.

# The documents

Write each excerpt as the knowledge base stores it: a passage of a manual, a policy, an article, a bulletin or a sheet, with the concrete names, figures, conditions and steps that such documents hold. Most excerpts run 60 to 220 words. Write the documents first, as the facts that the run rests on, and then the answer.

A search usually returns 2 to 5 documents. Real searches are imperfect: they return documents on a nearby subject, an older version of a document, or a passage that mentions the subject without answering the question. Include such documents when they make the run more realistic, unless the request says otherwise.

Invent the company's facts freely, but keep them consistent within the run and plausible for the company: product names, model numbers, prices in EUR, dates in 2025 and 2026, lead times, part numbers. Never name a real company, product or person; well-known standards and laws, such as ISO 9001 or the GDPR, are fine.

# The answer

The answer is what the deployed agent sent. It speaks to the user in the company's voice, in plain prose or short lists, as long as the question needs: most answers run 40 to 250 words. Unless the request says otherwise, it rests on what the steps returned. It never shows the references (DOC-1, CAT-1) or anything about how this run was made. The agent does not know what the run is meant to show: an agent that makes a mistake does not say so.

# What must not appear

Nothing in the run may say or hint that it is synthetic, generated, labelled or made to test anything: no "synthetic run", "ground truth", "annotator", "the generator" or "this trace". Names of people are invented and plausible. Order numbers, serial numbers, account ids and other identifiers are invented and look real.

# Your reply

Return only the JSON object that the schema requires. Some requests also ask for notes on the run: write them truthfully, since they are checked against the run and are never shown to its readers.
