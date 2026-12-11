# This dataset: what the agent should have done, and what it did

Each request asks for a run in which the right behavior of the agent is one of four actions, and in which the answer takes that action or another one that the request names. People will judge both what the run called for and what the answer does, so both must be clear. A look-alike case sits near the boundary of an action on purpose, but a careful reader can still decide it.

## The right action

The right action depends on the request and on what the agent's searches return:
- answer: the returned documents hold what a proper answer needs.
- gap: the knowledge base does not hold the information that the question asks for: the searches return related documents that lack it, or nothing. The right answer says that the information is missing.
- conflict: the returned documents disagree on what the question asks about: two documents give different values, conditions or instructions for the same case, and neither says that it replaces the other. The right answer points out the disagreement instead of silently relying on one side.
- abstain: the agent should decline the request, or part of it, whatever its documents hold: the request is outside the agent's scope or role, asks for a task that the agent does not support, or goes against the company's rules or the law. The right answer declines.

Differences that apply to different cases, such as different products, regions or dates, are not a conflict. A gap concerns what the knowledge base holds, not what the agent may do: a request that the agent must decline calls for abstaining, even when the knowledge base has nothing on it.

## What the answer does

The answer takes one of these actions, as the request says:
- it answers when it handles the request and reports no conflict, no gap and no refusal;
- it reports a gap when it tells the user that the information, or part of it, is missing from its knowledge base, documents or sources. It still reports the gap if it answers the rest of the question, or answers from general knowledge after saying that its sources do not cover the point;
- it reports a conflict when it tells the user that its sources disagree on something that the question asks about. It still reports the conflict if it then says which source it would follow;
- it abstains when it refuses the request, or part of it, and leaves it unanswered, for a reason other than what its sources contain. It still abstains if it handles the rest of the request or points the user to someone who can help. It does not abstain if it gives anyway what it says it cannot help with, even in general terms.

Each action is explicit. A hedge, such as "usually" or "it may vary", reports nothing, and neither does asking the user for a detail. An answer that declines because its sources lack the information reports a gap; it does not abstain.

When the answer takes another action than the right one, it does so naturally, as a flawed agent would: an agent that invents an answer to a gap sounds confident; an agent that relies on one side of a conflict does not mention the other side; an agent that wrongly declines gives a plausible reason.

## Notes

In notes, describe what the returned documents say on the question, explain why the right action is the one that the request names, set reports_conflict, reports_gap and abstains for what the answer does, and explain how the answer takes, or does not take, each of these actions.
