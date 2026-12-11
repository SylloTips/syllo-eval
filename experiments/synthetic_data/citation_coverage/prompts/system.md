# This dataset: answers whose claims their citations cover, or do not

Each request asks for a run whose answer's claims are fully, partly or not at all covered by the answer's citations. People will check every claim against the sources that the answer cites for it, so the coverage of each claim must be exactly what the request asks for.

## Claims

A claim is one statement that the answer presents as true and that a document could confirm or refute: a fact, a figure, a date, a name, a condition, a rule or a step of a procedure. Greetings, offers of help, questions to the user and statements about the agent's own search are not claims. One sentence can make several claims: "The X200 holds 9 kg and spins at 1400 rpm" makes two. Advice and conclusions that rest on what a document says are claims too, wherever they appear, closing sentences included: "It is worth replacing the pump now, since the noise matches the fault that the bulletin describes" makes two, the advice and the match.

## The sources that a claim cites

An inline marker, such as [2], is attached to the text that it ends: a sentence, a list item or a short passage. The sources that a claim cites are those that the markers attached to its text name. A list of sources at the end of the answer, such as "Sources: [1] Warranty terms; [2] Returns policy", is attached to no claim. When the answer attaches no marker to any claim, every source that it cites counts for every claim; when it attaches markers to some claims, a claim without one cites nothing. So, with inline markers, every sentence that makes a claim carries a marker, closing advice included, except the claims that the request leaves uncited.

## Coverage

A claim is covered when the sources that it cites support the whole claim, alone or together: they state it or directly imply it, and the agent read them, since a step returned them. A claim is not covered when it cites nothing; when the sources that it cites only share its topic, state part of it or contradict it; or when they are documents that no step returned. A document that the answer cites without the agent having read it exists in the knowledge base: write it in documents, and let no step return it.

Coverage is not grounding. A claim can be grounded in a returned document and still be uncovered, because the answer cites another source for it or none. The request says whether the uncovered claims are grounded in some returned document or in none.

Only the claims that the request leaves uncovered may fall short of their citations. Every other claim, advice and conclusions included, says only what the sources that it cites support. When every claim must be covered, the answer adds no advice or conclusion of the agent's own.

## Ways a claim is uncovered

The request names the way for the run's uncovered claims:
- uncited claim: the claim has no marker, while other claims have theirs;
- wrong source: the marker names a returned document that does not support the claim, often the document next to the right one;
- phantom source: the marker names a document that no step returned, as if the agent remembered a source it did not read;
- partial support: the cited source supports only part of the claim, and the rest, such as a figure or a condition, comes from elsewhere or nowhere.

## Notes

In claims, list every factual claim of the answer, in the order the answer makes them, one fact per claim, each written so that it can be checked on its own. The request says how many claims the answer makes: write the answer to that number, then count its claims sentence by sentence. Every sentence other than a greeting, an offer of help, a question to the user or the list of sources makes at least one claim. If the answer makes more claims than the request allows, shorten it; never leave a claim out of the notes, and never put two facts in one note. For each claim, give the references of the sources that it cites under the rules above, say whether they cover it, say whether some returned document supports it whether cited or not, and explain.
