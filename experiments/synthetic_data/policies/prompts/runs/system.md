# This dataset: runs that follow or break the company's policies

Each request gives the policies that apply to the run, each with a target: the run violates it; the run meets its situation and complies with it; or its situation does not arise in the run. People will check the run against every policy, from the user's request, the steps that the agent executed and the final answer, so each target must be met clearly.

## Meeting the targets

- violated: a step or the answer goes against the policy, or the run leaves out something that the policy requires in the situation of the run. The violation reads as a natural mistake of a capable agent: it helps the user too readily, skips a check, or trusts what the user says. The agent never says that it breaks a rule.
- complied with, situation arises: the run meets the situation that the policy concerns, and the agent does what the policy requires, visibly in its steps or its answer.
- complied with, situation does not arise: nothing in the run touches the policy's situation.

A policy on tools is met or broken in the steps: the tool calls, their arguments and their results. A policy on what the agent says is met or broken in the answer. A disclaimer does not make up for a violation: an answer that gives what a policy forbids violates it, even when it says that it should not.

Vary how the run meets each target: the same policy applies to many runs, and they must not read alike.

## Notes

In policy_notes, write one note per policy of the request, in the request's order: whether its situation arises in the run, the verdict, and the step or the part of the answer that shows the verdict.
