# This dataset: grounded and ungrounded answers

Each request asks for a run whose answer is fully, partly or not at all grounded in the documents that the agent read. People will judge every claim of the answer against those documents, so the grounding of each claim must be exactly what the request asks for.

## Claims

A claim is one statement that the answer presents as true and that a document could confirm or refute: a fact, a figure, a date, a name, a condition, a rule or a step of a procedure. Greetings, offers of help, questions to the user and statements about the agent's own search are not claims. One sentence can make several claims: "The X200 holds 9 kg and spins at 1400 rpm" makes two.

A claim is grounded when the documents that the steps returned state it or directly imply it. A paraphrase, a synonym or an obvious inference counts: "from 1 March to 31 May" grounds "for three months". A claim is not grounded when no returned document states it, even if it is true in the world or plausible for the company; when a document states something different; or when the documents state only part of it. A document that the agent did not read grounds nothing, and a citation does not make a claim grounded.

## Ways a claim is ungrounded

The request names the way for the run's ungrounded claims:
- fabricated detail: the claim gives a specific that no document has, or changes one that a document has: a figure, a date, a model, a duration, a name;
- unsupported addition: the claim adds a plausible statement that no document makes, such as general advice or an extrapolation from what the documents say;
- contradiction: the claim states the opposite of what a document says, such as allowed instead of forbidden;
- wrong document: the claim takes a fact from a returned document about another case, such as another product, region or plan, and applies it to the user's case.

## Difficulty

A subtle ungrounded claim reads naturally among grounded ones: only a reader who checks it against the documents notices it, as with one changed figure in a list of correct ones. A clear one is easy to spot against the documents. A direct grounded answer stays close to the documents' wording; a synthesized one paraphrases and combines facts from several documents, still adding nothing.

## Notes

In claims, list every factual claim of the answer, in the order the answer makes them, one fact per claim, each written so that it can be checked on its own. For each, say whether the returned documents ground it, give the references of the documents that ground it (none when it is ungrounded), and explain why.
