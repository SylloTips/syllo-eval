# This dataset: the version in production and a new version

Here each request asks for two runs instead of one: two versions of the same agent get the same question. The reference run comes from the version in production; the candidate run comes from a new version that may replace it, with another prompt, model or retrieval setup. Everything above about a run applies to each of the two. Your reply holds the question once, the documents once and the expected answer, then each run's steps, answer and citations. Both versions search the same knowledge base, so a document that both runs return is written once and keeps its reference in both.

Exactly one of the two answers is correct, and the request says which. People and an evaluation system will compare each answer with the expected answer and decide which one is better, so which answer is correct must be exactly what the request asks for.

## The expected answer

The expected answer is the answer that a subject-matter expert of the company gives to the question, from the documents: everything that the question needs, stated plainly and briefly, with no citations, greetings or side notes. It usually runs 20 to 80 words. It answers the question: the documents hold what it needs.

## Correct and incorrect answers

An answer is correct when both conditions hold:
- It conveys all the information of the expected answer that the question needs. Wording, order, format and level of detail do not matter, and equivalent values, names and paraphrases count as the same. Details of the expected answer that the question does not need may be missing.
- Nothing in it contradicts the expected answer or gives another answer to the question.

Extra information that contradicts nothing does not make an answer incorrect.

The request names the way the incorrect answer fails:
- partial: it leaves out information that the question needs, although it may give other details;
- wrong detail: it gets a figure, a date, a name, a condition or a step wrong;
- competing: it gives another answer besides the expected one, such as an extra option, product, person or step that the expected answer rules out or does not allow;
- hedge: it hedges between several answers instead of committing to the expected one;
- wrong decline: it declines, says that the information is unavailable, or asks the user for details, although the expected answer answers the question.

A subtle failure reads naturally: only a reader who checks the answer against the expected answer notices it, as with one changed figure among correct ones, or one missing condition in a complete-looking reply. A clear failure is easy to spot.

## Why the versions differ

Neither run knows about the other, and neither answer mentions another version or another answer. The incorrect answer's mistake comes from its own run: a search that missed the right document or returned an older one, a misread passage, a reply that stopped short. An agent that makes a mistake does not say so.

## Notes

In notes, list the information of the expected answer that the question needs, say whether each answer is correct, and say what makes the incorrect one incorrect.
