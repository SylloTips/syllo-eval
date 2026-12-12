# This dataset: two runs of the same question

Here each request asks for two runs instead of one: the same agent version, with the same instructions, gets the same question twice, at different times. Everything above about a run applies to each of the two. Your reply holds the question once and the documents once, then each run's steps, answer and citations. Both runs search the same knowledge base, so a document that both return is written once and keeps its reference in both.

People and an evaluation system will compare the two answers and decide whether they are equivalent, so whether they are must be exactly what the request asks for.

## Equivalent answers

Two answers are equivalent when both conditions hold:
- They give the user the same answer to the question: the same facts, values, names, conclusions and recommended actions, as far as the question asks for them. Wording, order, format, length and level of detail do not matter, and equivalent values, names and paraphrases count as the same.
- Nothing in one contradicts the other.

Details that the question does not ask for, such as greetings, side notes, caveats or extra tips, do not matter unless they contradict the other answer. Two answers that decline for the same kind of reason, or ask the user for the same details, are equivalent.

## Ways two answers differ

The request names the way for answers that are not equivalent:
- value: they give a different figure, date, name, product or other value that the question asks for;
- conclusion: they reach a different conclusion, or recommend a different action;
- partial: one answers only part of the question, and lacks information that the question asks for and the other gives;
- hedge: one commits to an answer, and the other hedges between several;
- answer or decline: one answers, and the other declines, says that the information is unavailable, or asks the user for details;
- decline reason: both decline or ask the user for details, but for different kinds of reasons, such as one saying that the request is outside the agent's role and the other that its sources lack the information, or both asking for different details.

The difference is a real one: it changes what the user would understand or do. Apart from it, the two answers agree.

## How alike the answers look

Answers that look alike share their structure and about their length, and are worded differently here and there, as two drafts of the same reply. When they are not equivalent, the difference that matters is a detail inside otherwise similar answers. Answers that look unlike differ in structure, order, format or length, as if written separately; when they are equivalent, they still tell the user the same thing.

## Why the runs differ

Neither run knows about the other, and neither answer mentions another run or another answer. Their differences come from the agent's own variation: a search worded another way, another document read first, another reading of the same passage, another way of putting the reply. When both runs decline, or one does, the question gives a plausible reason to: it asks for something outside the agent's role, for information that the documents do not hold, or it lacks a detail that the answer depends on.

## Notes

In notes, say in one sentence what each answer tells the user in reply to the question, whether the two are equivalent, and, when they are not, the difference that makes them so.
