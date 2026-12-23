# Methodology

These rules are pre-registered. They are frozen before collection starts, and changing one afterwards requires a new
pilot and a note in the manifest. Section numbers refer to the paper draft.

## Datasets

The three benchmarks are pinned by commit and converted as follows (`benchmarks/`).

- **EnterpriseRAG-Bench, 480 samples:**
  - Every question except the 20 `info_not_found` ones is kept.
  - The prompt is the question, verbatim. The expected answer is the gold answer.
  - The gold documents are `expected_doc_ids`.
  - **Repeated ids:** four knowledge-base ids each label two documents (an original and its near-duplicate rewrite).
    The later row gets a `__2` suffix, so every id is unique. A gold id that names two documents makes both gold; this
    affects only `qst_0413`.
  - The 10 `high_level` questions have no gold documents, by design, and are excluded from label-based analyses.
  - **Gold claims** are the answer facts of the 300 Basic and Semantic questions: 1,013 claims, each with a single
    gold document. Many facts of constrained and conflicting questions are grading instructions, so they are not used.
- **WixQA, 400 samples:**
  - ExpertWritten (200) comes first, then Simulated (200), in file order.
  - Prompts and answers are stripped at the ends only; two prompts change.
  - A sample is keyed by config and 0-based row.
- **τ²-bench retail, 114 samples:**
  - **Prompt:** the user scenario, rendered exactly as tau2 renders it for its user simulator. This was verified
    byte-identical with tau2 on all 114 tasks.
  - **Expected plan:** the reference tool calls in order. Each step's parameters are the call's arguments, and its
    instruction is empty.
  - Tasks 24 and 57 have no reference calls, so Plan Correctness skips them. For 45 tasks (36 and 70 to 113), the reference lists only the write calls.
  - **Reward at the pin:** 112 tasks multiply the database check by the natural-language assertions, and tasks 33
    and 34 use the database check alone.
  - Only 40 of those 112 tasks have assertions (61 in total), graded by tau2's LLM judge. tau2 scores a task without
    assertions as met, so the other 74 tasks are rewarded on the database check alone.
  - Action matching never enters the reward.

## Search indexes

The search tool retrieves from one index per knowledge base: all 511,962 ERB documents and all 6,221 WixQA articles
(`indexing/`).

- **Units:** one point per document, never chunked, because the gold labels are per document. Empty documents are
  indexed too.
- **Ids:** each point carries the id that the gold lists use, so retrieved documents are compared with the labels
  directly.
- **Text:** the body as released, without its NUL characters (37 ERB documents). ERB's Gmail bodies keep the Python
  list repr of the release.
- **Embedded text:** the title, a blank line and the body.
  - A body that already starts with its title, as a whole word, is embedded alone. This applies to every WixQA
    article and to 709 ERB documents.
  - An ERB Slack message from `support-alex` in channel `support` still gets its title: 988 such documents.
- **Model:** Cohere Embed 5 Fast at 2,048 dimensions, its full size, with documents as `search_document` and queries
  as `search_query`.
  - Texts are never truncated; ERB's longest document has 11,467 tokens.
  - Vectors are compared by cosine.
- **BM25:** Qdrant indexes the embedded text with its built-in BM25 (`Qdrant/bm25`) and default options:
  - English stopwords and Snowball stemming, k1 = 1.2, b = 0.75, and inverse document frequency over the collection;
  - as the average document length, the mean number of words that are not stopwords: 227.8 for WixQA.

## Search tool

Every agent searches through the same MCP tool, `search_knowledge_base` (`search_tool/`), which returns ten documents
per call.

- **Rankings:** each search ranks the knowledge base twice, keeping the top 50 of each ranking:
  - by the cosine of the query's embedding, computed exactly rather than through the approximate index;
  - by BM25.
  - Equal scores are ordered by document id, also at the cut.
- **Fusion:** reciprocal rank fusion with k = 60 and ranks from 1: a document scores the sum of 1 / (60 + rank) over the
  rankings that hold it. Ties go to the better best rank, then to the better dense rank. The server fuses the rankings
  itself, because Qdrant's own fusion orders ties at random.
- **Determinism:** with exact rankings, cuts and tie-breaks that depend only on scores and ids, the same query returns
  the same ten documents.
- **Degraded configurations (RQ2):** a fraction f of the ten results is replaced with documents of the same knowledge
  base drawn at random:
  - f x 10 positions are chosen uniformly; a count that is not whole is rounded up with a probability equal to its
    fractional part, so that on average exactly f of the results are replaced. For f = 0.25, that is 2 or 3 of the
    10, each half of the time; for f = 0.5, always 5.
  - Each replacement is drawn uniformly from the documents not among the ten; the other documents keep their ranks.
  - The draws are seeded by the server's seed and the query, so they repeat with the query.
- **Document length:** a per-document cap, if any, is chosen before the pilot from the gold length statistics of
  `data/<benchmark>/report.json`, in characters: `gold_document_chars`, `longest_gold_document_chars_per_sample` and,
  for the RQ3 claims, ERB's `claim_gold_document_chars`. The tool can cut each document after a number of characters
  and mark the cut.
- **Call log:** the server logs every search that reaches the tool, with what it returned and which ranks were random,
  or with its error, so the searches extracted from traces can be checked against it.
- **Unreachable tool:** a question whose agent could not reach the search tool, as when Open Deep Research drops a
  server it cannot connect to, is an infrastructure failure and runs again. It is not a question with no search.

## Open Deep Research runs

The deep agent (next section) replaces Open Deep Research in the paper. The Open Deep Research runs are kept and
documented here, but the paper does not report them.

Open Deep Research runs unmodified, at commit `1b7d2e8` of `langchain-ai/open_deep_research`, with the settings of
`configs/odr.yaml` (`agents/odr.py`).

- **Search:** web search is off, so `search_knowledge_base` is its only source. The researchers' system prompt adds
  the `mcp_prompt` of `configs/odr.yaml`, which says that there is no web search, describes the tool, and asks to cite
  documents by title and id, since they have no URLs.
- **Models:** the configuration's model in every phase: the research brief, the supervisor, the researchers, the
  compression of their findings and the report.
  - ODR sets each phase's output limit: 10,000 tokens for the brief, the supervisor and the researchers, 8,192 for
    the compression, 10,000 for the report. Every other parameter is the provider's default.
  - Both models are Azure AI Foundry deployments. GPT 6.1 Sol thus runs with its default reasoning, which counts
    toward the limit, and DeepSeek-V4.1-Flash at its default temperature.
  - GPT 6.1 Sol takes function tools only on the Responses API, to which LangChain sends its calls with tools: the
    supervisor's and the researchers'. The brief, the compression and the report go to Chat Completions.
- **Limits:** ODR's defaults: at most 5 researchers at once, 6 supervisor rounds, and 10 model calls per researcher,
  each of which can call several tools at once. Each model call of the brief, the supervisor and the researchers gets 3
  attempts.
- **No clarification:** the question is researched as asked, as in ODR's own evaluations.
- **Answer:** the report, without the model's thinking.
- **Failures:** a run that fails for a transient cause runs again from the start, with a new request id, for at most
  three runs of the question in all. Its partial trace is never scored. The transient causes:
  - the search tool unreachable before the run, for a researcher's model call or tool step, or for a search that got
    no answer from the server;
  - a provider's rate limit, outage or connection error, a researcher's included, after which ODR would end its
    research;
  - an error that ODR wrote in place of its report;
  - spans that did not reach Phoenix;
  - a run longer than 20 minutes.

  The agent's own failures count as they happen. A search that the server rejected, such as one with an empty query,
  is a failed call. A researcher's other failures, such as a tool the model made up, end ODR's research as they would
  anyway, and the run is scored. A researcher whose findings ODR could not compress is not a failure either: ODR
  reports what the others found. Any other failure leaves the sample without a trace.
- **Leftover researchers:** when a researcher fails, ODR leaves the others running; they are stopped when the call
  returns. A search they had under way returned nothing, and stays in the trace as a failed call. A model call they had
  under way leaves no span, so its usage is not counted. The searches they completed are the run's, though the report
  could no longer use them.

## Deep agent runs

The deep agent is the `deep_research` example of LangChain's deepagents, at the commit of its 0.7.34 release
(`9ea3f19`), run with deepagents 0.7.34 and the settings of `configs/deepagents.yaml` (`agents/deep_agent.py`). Its
prompts and `think_tool` are vendored under the example's MIT license (`agents/deep_research/`), and wired as its
`agent.py` does.

- **Agents:** an orchestrator plans with `write_todos`, saves the request to a file, delegates the research to
  sub-agents through deepagents' `task` tool, and writes the report. Its sub-agents are the example's research agent
  and deepagents' general-purpose one. Every agent has `search_knowledge_base` in place of the example's web search,
  the example's `think_tool`, and deepagents' file tools.
  - The example's own lock pins deepagents 0.6.12. Since 0.7, deepagents appends neither its base prompt nor its
    tools' usage guidance to the agents' prompts, and gives no agent `write_todos`. The orchestrator gets
    `write_todos` back, as the example's workflow starts with it; the rest stays as deepagents 0.7.34 has it.
- **Limits:** the example's: at most 3 sub-agents at once, and 3 delegation rounds, which its prompt gives the
  orchestrator. deepagents caps a run at 9,999 graph steps, more than an hour allows; a run has an hour.
- **Prompts:** the example's, with exact replacements, which fail if the vendored prompts change:
  - the orchestrator researches every request as asked, without clarifying questions, as ODR does here: in a test
    run, GPT 6.1 Sol answered an ambiguous question with a question;
  - the researchers' list of tools names `search_knowledge_base` and its ten documents, instead of the web search;
  - citations name each document's title and id, instead of a URL;
  - the report is the orchestrator's last message instead of a `/final_report.md` file, so the orchestrator checks the
    request against the findings before writing the report, not after.
- **Models:** the configuration's model in every call: the orchestrator's, the sub-agents' and the summaries'.
  - Every model parameter is the provider's default, as in the Dify agent and the CodeAgent, so that the agents differ
    only in their framework: GPT 6.1 Sol reasons at its default effort, and DeepSeek-V4.1-Flash does not think.
  - Both models are Azure AI Foundry deployments. LangChain sends GPT 6.1 Sol's calls with tools to the Responses API,
    the only one on which it takes them, as for ODR; its summaries go to Chat Completions.
- **Long contexts:** deepagents' own handling, instead of limits per phase, at thresholds set for these runs.
  deepagents' defaults would move results above 20,000 tokens, and summarize near the window of the model's profile
  (1,050,000 tokens for GPT 6.1 Sol), or at 170,000 tokens for a model without one, such as DeepSeek-V4.1-Flash:
  - the older history is summarized, and the newest 10% of a 272,000-token window kept, once a call's input reaches
    85% of the window: 231,200 tokens. The window is the same for both models, and the summarized history is saved to
    the agent's files;
  - a tool result above 100,000 tokens, at 4 characters a token, moves to the agent's files, and the model gets a
    preview and the path, to read it with the file tools. No search reaches it: with the ten longest documents of its
    knowledge base, a search's JSON would have about 372,000 characters in ERB, and 281,000 in WixQA.
  - The search's span holds its whole result either way, since the result moves only once the search has returned.
    Reading a moved result with the file tools is not a new search, and stays a tool span.
- **Answer:** the orchestrator's last message, as text, without the model's reasoning.
- **Failures:** a run that fails for a transient cause runs again from the start, with a new request id, for at most
  three runs of the question in all. Its partial trace is never scored. The transient causes:
  - the search tool unreachable when the agent is built, or a search that got no answer from the server;
  - a provider's rate limit, outage or connection error, after the client's five retries;
  - a model call cut off at its output limit or by a content filter: GPT's Responses API then returns nothing, which
    the agent would take as its answer or as a sub-agent's findings;
  - a run that ended without an answer;
  - spans that did not reach Phoenix;
  - a run longer than an hour.

  Only the deep agent runs a question again for a cut-off call or an empty answer: ODR's runs with either are scored
  as they are.

  The agent's own failures count as they happen. A search that the server rejected, such as one with an empty query,
  returns the server's error to the agent, as a failed call. deepagents stops at a model's refusal: a sub-agent's
  reaches the orchestrator as a notice, and the run is scored; the orchestrator's fails the sample, as any other
  failure does, without a trace.

## τ²-bench runs

Each τ²-bench configuration runs τ²-bench's own agent on all 114 retail tasks once per trial (`agents/tau2.py`,
`tau2_runtime/`). The code is τ²-bench at the commit its data are pinned to, run unmodified in its text mode: the agent
and a simulated customer take turns until one of them ends the conversation.

- **Models:** the agent model is the configuration's.
  - GPT 6.1 Sol runs with the API's defaults, from an Azure AI Foundry deployment: its default reasoning, and no
    sampling parameters, since GPT models take temperature 0 only with reasoning turned off. Its calls go to the
    Responses API, as it takes function tools on Chat Completions only with reasoning turned off.
  - DeepSeek-V4.1-Flash runs at temperature 0, from an Azure AI Foundry deployment.
  - The customer is GPT 6 Luna, from an Azure AI Foundry deployment, at temperature 0 with reasoning turned off, which
    temperature 0 requires.
  - τ²-bench grades the natural-language assertions with the agent model and its arguments, as τ²-bench does.
- **Trials:** four per model. Trial n uses the seed that τ²-bench's own runner gives its n-th trial from its default
  base seed of 300: 626729, 373753, 361454 and 1567. Models that take no seed ignore it.
- **Limits:** τ²-bench's defaults. A simulation ends after 200 steps or 10 failed tool calls, and then it is scored
  like any other.
- **Reward:** τ²-bench's evaluator scores every simulation, whatever ended it. The reward is recorded per simulation
  with its details, and it is the success label of the plan analyses.
- **Grader replies,** the one change to τ²-bench's run: τ²-bench parses the grader's reply as JSON, and a reply that
  is not JSON, such as JSON in a Markdown fence, fails the simulation. Here such a reply is replaced by the JSON that
  τ²-bench's own `extract_json_from_llm_response` finds in it, as τ²-bench's other LLM judges read their replies. A
  reply that is JSON is read as τ²-bench reads it, so every reward τ²-bench would give stays the same.
- **Executed steps:** the agent's tool calls in order, failed ones included. Each step's input is the call's arguments,
  and its output is the tool's result as the agent read it.
- **Usage:** the agent's own LLM calls only. The customer's and the grader's calls are kept in the trace without usage.
- **Failures:** a simulation that fails for a transient cause runs again from the start, with a new request id. Its
  partial trace is never scored. The transient causes:
  - a provider's rate limit, outage or connection error;
  - a model cost map that could not be loaded;
  - spans that did not reach Phoenix.

  Any other failure, such as a grader reply with no JSON in it, leaves the sample without a trace or a reward.

## Evaluation units

- **Retrieved evidence (CR, R, set precision):**
  - One question is one unit: the documents of all the agent's searches, each once, in order of first appearance and
    unranked. The agent root holds them at the `retrieved` stage, with the user question as its request.
  - A document counts once per id and text. Removing the repeats is a convention of this evaluation, not something
    the agents do; the search tool always returns a document with the same text.
  - The evidence is what the search tool returned to the agent, not what the agent kept: Dify's ReAct agent reads all
    of it, the CodeAgent reads only what its code prints, and ODR writes its report from its researchers' notes. The
    document metrics therefore measure retrieval exposure, not the context the answer used.
  - A search output that is neither the tool's results nor its error message makes the question's evidence
    unavailable, and the metrics skip it rather than score what is left. ODR's and the deep agent's traces also record
    the errors that LangChain saw: there, a search that got any error from the server, such as arguments the tool does
    not take, or that was cancelled under way, is a failed call.
- **Rankings (CP, NDCG@10):** one search call is one unit, a retrieval diagnostic: the ten documents it returned, in
  rank order. The search span carries the user question. The labels are per question, so a search for part of the
  question cannot reach an NDCG@10 of 1.
  - A document that several searches of a question returned gets the same CP request in each of them. The shared
    judge calls the model once per distinct request of a sample and gives the repeats its verdict, or its failure,
    reporting no tokens for them, so costs count each distinct request once; the report's judge call counts include
    the repeats.
  - The main arm's judge step also reuses CP verdicts across runs. It stores each per-document verdict in
    `outputs/judge_verdicts.sqlite`, keyed by the request, the judge's model, temperature and thinking level, and the
    repetition, so a later run of the same repetition (another configuration, a retry, or the full pass after the
    pilot) gets it without a call. Within a pass, a question and document therefore get one verdict for every
    configuration, as pooled relevance judgments do, while each retest judges them again. A reused verdict reports the
    original call's usage and latency, so costs do not depend on the order of the runs. Two runs that miss the same
    verdict at once both call the judge; each reports its own call and takes the verdict stored first.
- DeepEval, OpenEvals, promptfoo and the ablations receive the same units with the same document text, AgentEvals the
  same plan units, and Strands Evals the same answer and plan units.
- **Answers (AC):** one unit per question.
- **Plans (PC):** one unit per τ²-bench trajectory. The executed steps are its tool calls, with each call's arguments
  as the step input and its result as the step output. The plan judge also sees each step's status.

## Claims

Claims are stored as ground truth, never re-derived during a run:

| Key | Content | Used by |
|---|---|---|
| `expected_claims_gold` | ERB answer facts, for Basic and Semantic questions (single gold document) | RQ1 attribution, RQ2 CR on ERB |
| `expected_claims_orbitals` | each WixQA expected answer decomposed once by Orbitals' `claim-extractor-pro-2605`, from the question and the answer, with the description of the WixQA assistant in `configs/models.yaml`, without the claims it types as unverifiable | WixQA CR |

With stored claims, CR makes one judge call per claim, not the |C| + 1 calls of Table 1.

Syllo-eval sends every CR call to the Gemini judge in two user turns: the system text, which ends with the question,
then the unit's documents and all its claims, numbered; then the number and text of the claim to judge. This is the
built-in prompt v2. The first main pass scored CR with v1, which gave each call neither the question nor the other
claims; v2 aligns CR better with set recall, so every reported CR uses it, and the v1 scores are kept only as a
record of the change. A unit with at least two claims keeps the first turn in a Gemini explicit
cache for the duration of its calls, as the library does with every Gemini judge. The ablations, DeepEval and promptfoo
make one call per unit, so they keep their single-turn prompts and no cache. OpenEvals makes one call per claim, its
prompt holding all the unit's documents before the claim. The prompt is unchanged, but a unit with at least two claims
keeps the prompt up to the claim in a Gemini explicit cache, as Syllo-eval does, and each call sends the claim after it.

## Ablations

Each ablation changes one design choice of the metric it is compared with (`ablation_metrics.py`). The judge, units,
skip rules, rubric text, scoring and result metadata stay the same; an ablation only adds metadata fields (WT: the
rendered trace's size; a failed SC unit: its output budget and, for CP, its rank alignment).

- **Syllo-eval-SC** judges all the documents of a ranking (CP) or all the claims of a unit (CR) in one call:
  - The prompts are the built-in v1 prompts turned to the plural: each document or statement gets one judgment, in
    rank or given order. The claims are numbered. Like CR v2, the CR prompt ends its system text with the question
    (`contextual_recall_gold_claims_sc_question`); the SC scores made before it, without the question, are kept only
    as a record.
  - CP's per-document prompt (v2) shows no rank or retrieval score, so a document returned by several searches gets
    the same request each time. The SC prompt keeps each document's rank, which matches its judgments to documents.
  - The output budget is the per-item call's budget per item (2,000 tokens per CP document, 8,000 per CR claim),
    capped at the judge's output limit of 65,536.
  - CP judgments are matched to documents by rank, and CR judgments to claims by position. As in the per-item pass,
    the ids and statements the judge echoes are not checked; mismatches are only counted.
  - A unit fails as misaligned unless its judgments match it one to one: in CP each of the unit's ranks exactly once,
    in CR exactly one judgment per claim. It fails as truncated instead when the judgment count is wrong and the
    output used its whole budget.
- **Syllo-eval-WT** reads the agent's whole canonical trace instead of the observations of the target span:
  - The trace is the agent root and its descendants, depth-first, with ordinal span ids and no timestamps. Children
    are ordered by start time, then end time, type, name and finally source span id. Spans outside the agent root,
    such as a reward grader's, are not part of it.
  - The root's retrieved evidence is left out: it repeats the documents of its search spans, which render in place.
  - Each span shows its typed observations, rendered as the target metrics render them: its request before its
    children, then its retrieval results, plans, executed steps and answer after them. A span without typed
    observations shows its raw input and output instead.
  - The system prompt is the built-in one. The user prompt puts the trace in place of the answer or plan paragraph,
    and its first paragraph ends with one added sentence saying that the answer or plan is the agent root's.
  - Every unit that loads its trace records the rendered trace's span count and length in characters, judge failures
    included. A unit skipped by the built-in rule, or failing to load its trace, records none.
  - On ERB, WT scores only the annotated answers, in two passes with the same code and prompts: the first 30
    questions, then the 70 added to the grading later. The first pass's run metadata names the AC system prompt v1; it
    was v2.
  - It is compared with the built-in Answer and Plan Correctness, which record judge failures the same way.

## Judge-model ablation

Every framework's judge is Gemini 3.8 Flash. The judge-model ablation scores the same units again with an open-weight
judge, Qwen4-35B-A3B (`judges.qwen4` in `configs/models.yaml`), to show how much each result depends on the judge:

- **Model and server:** Unsloth's UD-IQ4_XS GGUF of Qwen4-35B-A3B, served by llama.cpp (b13265) on one RTX 4090
  through its OpenAI-compatible API, one request at a time. The server's sampling defaults apply besides the
  temperature: top-p 0.95 and top-k 20.
- **Settings:** temperature 1, as for Gemini, and reasoning effort `high`. Qwen4's chat template takes the efforts
  off, low, high and xhigh; Gemini runs at its own default thinking level. Reasoning tokens count as output.
- **Requests:** each framework sends Qwen4 the requests it sends Gemini: the same prompts, schemas, output budgets and
  output attempts, which differ by framework and metric. A request without an output budget, such as AC's and PC's,
  runs to the model's own limit: 65,536 output tokens for Gemini, the rest of the context for Qwen4. Only the
  transport changes: Syllo-eval's metrics ask for the schema as structured
  output through the OpenAI API, and Strands formats its calls with its OpenAI model instead of its Gemini model.
  OpenEvals and AgentEvals send their schema as a forced tool call: llama.cpp turns a `json_schema` into a decoding
  constraint without showing it to the model, while Gemini reads it, and OpenEvals' scoring rule is only in the
  schema's field descriptions. Their first Qwen4 runs, sent as `json_schema`, scored blind: the score did not follow
  the reasoning, and the reasoning never ended with the sentence those descriptions ask for.
- **Context:** the server's context is 131,072 tokens, or 524,288 with its long profile. A prompt longer than the
  context is refused before inference and the sample is scored again with the long profile, so no unit is skipped for
  its length.
- **Failures:** as for Gemini (Failures). An output that stops at the context's end without a valid judgment is an
  invalid output.

## DeepEval baseline

DeepEval 4.2.6, pinned in `pyproject.toml`, runs in test-case mode (`deepeval_baseline.py`): each unit becomes one
`LLMTestCase`, measured by one DeepEval metric. Each metric subclasses the Syllo-eval metric it is compared with and
replaces only how that metric judges, so units, skip rules and result metadata stay the compared metric's. So does the
scoring of the retrieval metrics; answers get G-Eval's score.

- **Judge:**
  - The model, temperature, thinking level, timeout, concurrency limit and rate-limit retries are the shared judge's.
  - Each DeepEval prompt is sent as the only message, with the JSON schema of DeepEval's output as structured output,
    as DeepEval's own Gemini model sends it. No output limit is set, as DeepEval sets none.
  - Gemini's safety settings stay the shared judge's defaults, which DeepEval's own Gemini model would turn off. A
    blocked response fails its unit the same way in every arm.
  - An output that does not parse or validate fails the unit as `invalid_output`, as in Syllo-eval. DeepEval's lenient
    JSON parsing, which drops verdicts it cannot read, is never reached.
- **Contextual precision:** `ContextualPrecisionMetric` in the `llm` eval mode, without its summary reason, so a unit
  is one call.
  - The input is the search request, the expected output is the expected answer, and the retrieval context is the
    unit's documents in rank order.
  - Each document is its title, a blank line and its content: DeepEval nodes carry text only, without the ids,
    location and retrieval score of the per-document prompt.
- **Contextual recall:** `ContextualRecallMetric` with the same settings and retrieval context.
  - The expected output is the unit's claims, one per line. DeepEval judges each sentence of the expected output, and
    each gold claim is one sentence without line breaks.
  - The metric refuses a claim that spans lines rather than split it.
- **Answers:** G-Eval with the Correctness metric of DeepEval's documentation, verbatim.
  - The criteria, the three evaluation steps, and input, actual output and expected output as parameters.
  - With the steps given, DeepEval generates none, so a unit is one call. G-Eval scores from 0 to 10, and DeepEval
    divides the score by 10.
  - ERB's ground truths carry no rubric or notes, so both arms see the same question, answer and expected answer.
- **Plans:** DeepEval's plan metrics read its own traces and grade no reference plan, so plans have no DeepEval arm.
- **Alignment:** verdicts are matched to documents and claims by position, and the compared metric scores them with
  the formula DeepEval uses. DeepEval would score whatever verdicts it gets. Here a unit fails as misaligned unless it
  gets exactly one verdict per document or claim. It fails as truncated instead when the count is wrong and the output
  reached the judge's output limit of 65,536 tokens.
- **Cost:** every DeepEval call is recorded as a judge call with the usage the provider reported. Run reports therefore
  count DeepEval's calls, tokens, cached tokens and latency as they count Syllo-eval's, failed units included.

## AgentEvals baseline

LangChain's AgentEvals 0.0.9, pinned in `pyproject.toml` with the OpenEvals 0.2.2 judge it calls, is called directly
on each plan unit (`agentevals_baseline.py`): the unit becomes a trajectory and a reference trajectory, the message
lists AgentEvals takes, graded by one AgentEvals evaluator. AgentEvals evaluates trajectories only: it has no retrieval
or answer metric, so relevance, fact support and answers have no AgentEvals arm. Its metric subclasses Plan
Correctness and replaces only how it judges, so units, skip rules and result metadata stay those of Plan Correctness.

- **Evaluator:** the trajectory LLM-as-judge with AgentEvals' reference prompt,
  `TRAJECTORY_ACCURACY_PROMPT_WITH_REFERENCE`, and its default output: a reasoning and a boolean score. A trajectory it
  finds accurate scores 1.0, and is accepted; any other scores 0.0.
- **Rubric:** each framework's own, so the two arms grade different things.
  - AgentEvals calls a trajectory accurate when it "makes logical sense between steps", "shows clear progression", "is
    relatively efficient, though it does not need to be perfectly efficient" and "is semantically equivalent to the
    provided reference trajectory".
  - Plan Correctness grades whether the plan reaches the reference's outcome. It accepts reordered independent steps
    and extra read-only lookups, and does not penalize inefficiency, which its rubric leaves to a separate metric.
  - The rubrics diverge most on the 45 tasks whose reference lists only the write calls: a trajectory that follows the
    retail policy also authenticates the user and looks up the orders, steps that the reference does not list.
- **Trajectory:** the OpenAI-style messages AgentEvals takes, holding what Plan Correctness reads:
  - the request, τ²-bench's user scenario, as the user's message;
  - each executed step as an assistant message that calls the step's tool, with the step's input as its arguments,
    followed by a tool message with the tool's result as the agent read it, when the trace observed one. A failed
    call's result is the error the agent read: an OpenAI message has no place for a step's status. The tool-call id is
    the one the agent's model gave, or else the step's id.
  - The agent's replies to the customer and the customer's messages are left out, as Plan Correctness leaves them out.
- **Reference trajectory:** the expected plan, one assistant message per step that calls its tool with the step's
  parameters as arguments, without results. τ²-bench's plans carry no rubric or notes, so both arms see the same
  request, steps and expected plan.
- **Arguments:** each call's arguments, and any result that is not text, are JSON as Plan Correctness renders them,
  with sorted keys and non-ASCII characters kept. LangChain, through which AgentEvals reads the messages, parses and
  re-serializes the arguments, and keeps both. A step whose input or parameters are not a JSON object is refused
  rather than guessed into one.
- **Judge:**
  - The model, temperature, thinking level, timeout, concurrency limit and rate-limit retries are the shared judge's.
  - OpenEvals sends the formatted prompt as the only message, with the JSON schema of its default output as
    structured output, which LangChain sends to Gemini with its default method, `json_schema`. No output limit is set,
    as AgentEvals sets none.
  - An output that does not parse or validate, such as a score that is not a boolean, fails the unit as
    `invalid_output` at once. OpenEvals never asks again, and neither does the DeepEval judge, where Syllo-eval's judge
    client asks up to `output_attempts` times.
- **Evaluators left out:**
  - the trajectory judge without a reference, which grades no reference plan;
  - the graph-trajectory evaluators: they read LangGraph thread histories, which τ²-bench's agent does not have, and
    the benchmark has no reference graph trajectories;
  - the trajectory match evaluators: deterministic checks of the kind of τ²-bench's action check, which the plan
    analysis takes from τ²-bench itself.
- **Cost:** every AgentEvals call is recorded as a judge call, as DeepEval's are.

## OpenEvals baseline

LangChain's OpenEvals 0.2.2, pinned in `pyproject.toml`, is called directly on the units of the main pass
(`openevals_baseline.py`), with one metric for each judge metric of the main arm. OpenEvals ships LLM-as-judge prompts
that each return one verdict per call. Each metric subclasses the Syllo-eval metric it is compared with and replaces
only how it judges, so units, skip rules and result metadata stay those of the compared metric.

- **Prompts:** each metric uses one of OpenEvals' prebuilt prompts, verbatim, with the default output of its
  LLM-as-judge: a reasoning and a boolean score.
- **Relevance:** `RAG_RETRIEVAL_RELEVANCE_PROMPT`, compared with Contextual Precision.
  - Each document of a ranking is judged in its own call, with the search request as the inputs and the document as
    the retrieved context. OpenEvals' example passes all the documents of a retrieval as one context, for one verdict.
    One document per call gives a verdict per document, which Contextual Precision scores with its own formula, and
    which RQ1's per-document decisions need.
  - The prompt reads no reference: unlike Syllo-eval and DeepEval, it never sees the expected answer.
- **Fact support:** OpenEvals has no recall evaluator. `RAG_GROUNDEDNESS_PROMPT` decides whether an output is supported
  by the retrieved context. Each claim of a unit is judged as the output, in its own call, against all the unit's
  retrieved documents, and Contextual Recall scores the verdicts as attributions. It runs over the ERB gold claims and
  over the WixQA Orbitals claims, as the main pass does.
- **Answers:** `CORRECTNESS_PROMPT`, with the question as the inputs, the answer as the outputs and the expected answer
  as the reference outputs. A correct answer scores 1.0, any other 0.0.
- **Plans:** `PLAN_ADHERENCE_PROMPT`, with the request as the inputs, the executed steps as the outputs and the expected
  plan as the plan, both rendered as Plan Correctness renders them. Steps that follow the plan score 1.0, any others
  0.0.
  - The rubric grades obedience to a plan: every planned step executed, in the plan's order, and no major action
    beyond it. It is stricter than Plan Correctness, which accepts reordered independent steps and extra read-only
    lookups, and it diverges most on the 45 tasks whose reference lists only the write calls.
  - The prompt asks whether an agent "followed its declared plan" and says it evaluates "plan obedience only, not
    whether the agent succeeded at the task". With the expected plan as the plan, it works as an LLM version of
    τ²-bench's action check rather than as a plan-correctness judge: a deviating success, which fails the action
    check, is expected to fail it too. OpenEvals' reference-trajectory judge is the one the AgentEvals baseline runs.
- **Documents:** each document is its title, a blank line and its content, as in the DeepEval arm. The context goes to
  OpenEvals as its examples give it, `{'documents': [...]}`, which its prompts render with Python's `str()`. Each
  document therefore reaches the judge as a Python string literal, as in the DeepEval arm's lists of documents: line
  breaks, tabs, backslashes and characters that are not printable, such as non-breaking spaces, are escaped, and so
  are quotes when a document holds both kinds.
- **Judge:** OpenEvals' judge is AgentEvals' (`OpenEvalsJudge`), with the settings and failure rules of the AgentEvals
  baseline.
- **Calls:** the calls of a unit run concurrently, under the judge's concurrency limit. The first failure cancels the
  others and fails the unit, counting the usage of every call that returned, as in Syllo-eval. Relevance reuses
  verdicts as the main arm reuses its CP verdicts (Units): an identical request, the same question and document, is
  judged once per sample, and its verdict is stored in `outputs/openevals_verdicts.sqlite` for the other
  configurations' runs, keyed by the request and the judge's model, temperature and thinking level.
- **Analyses:**
  - RQ1: relevance gives one decision per document and fact support one per claim, as Contextual Precision and Recall
    do; answers and plans give one score per unit, 1.0 or 0.0.
  - RQ2: relevance verdicts are pooled as the main arm's: one verdict per question and document across
    configurations (Evaluation units).
  - RQ3 lists: each relevance call sees one document, so its decisions, like Syllo-eval's per-document ones, cannot
    depend on the list's length or the item's position, and a list of n documents costs n calls, where OpenEvals'
    example judges a retrieval in one call. Fact support reads the whole list in each claim call, so it does test
    length.
- **Evaluators left out:** the helpfulness and groundedness of answers, which no compared metric grades, and OpenEvals'
  copy of AgentEvals' trajectory evaluators, which the AgentEvals baseline runs.
- **Cost:** every OpenEvals call is recorded as a judge call, as DeepEval's are.

## Promptfoo baseline

Promptfoo 0.126.0, pinned in `promptfoo_worker/package.json` with every package beneath it in the lock file, is called
on the units of the main pass (`promptfoo_baseline.py`), with one metric for each judge metric of the main arm on ERB
and WixQA. Promptfoo is a Node.js framework, so its checks, which it calls assertions, run in a Node.js worker
(`promptfoo_worker/worker.mjs`) through promptfoo's own library function, `assertions.runAssertion`. Promptfoo normally
runs the agent and then grades its output; here, as in DeepEval's test-case mode, each check grades a stored unit.
Each metric subclasses the Syllo-eval metric it is compared with and replaces only how it judges, so units, skip rules
and result metadata stay those of the compared metric.

- **Checks:** each metric runs one of promptfoo's built-in checks with its default prompt, parsing and pass threshold.
  The unit's inputs reach promptfoo as the check's test variables.
- **Relevance:** `context-relevance`, compared with Contextual Precision.
  - Each document of a ranking is judged in its own call, with the search request as the query and the document as
    the only chunk of context. The prompt, from Ragas, asks the judge for the sentences "absolutely required" to
    answer the query, or for "Insufficient Information". With one chunk, the check scores 1 when the judge quotes a
    sentence of the document and 0 otherwise, so promptfoo's default threshold of 0.5 gives one decision per document.
    Contextual Precision scores the decisions with its own formula, as in the OpenEvals arm.
  - Promptfoo's usual way judges all the chunks of a retrieval in one call and scores the share of chunks quoted, which
    gives no decision per document.
  - The prompt reads no reference: it never sees the expected answer. It asks for the minimum needed to answer, so a
    relevant document that the answer does not require can be rejected.
- **Fact support:** `context-recall`, compared with Contextual Recall over stored claims.
  - All the claims of a unit are judged in one call, given one claim per line as the expected answer, against all the
    unit's retrieved documents as chunks of context. The prompt, from Ragas, asks the judge to classify each sentence
    of the answer as `[Attributed]` or `[Not Attributed]`, and promptfoo reads the lines that hold one of these labels.
  - The classifications are matched to the claims by position, and Contextual Recall scores them. A unit fails as
    misaligned unless it gets exactly one classification per claim, or as truncated when the count is wrong and the
    output reached the judge's output limit. A classification line that starts with a number must carry its
    position's number, so a repeated or skipped claim fails as misaligned too; the judge does not always number its
    lines, and unnumbered ones are matched by position only. A claim that spans lines is refused rather than split, as in the DeepEval
    arm.
  - It runs over the ERB gold claims and over the WixQA Orbitals claims, as the main pass does.
- **Answers:** `factuality`, compared with Answer Correctness, with the question, the answer, and the expected answer
  as the reference.
  - The prompt, adapted from OpenAI's evals, puts the answer in one of five categories: a subset of the expected answer,
    a superset of it, the same details, a disagreement with it, or differences that do not matter for factuality.
  - With promptfoo's default scores, only a disagreement fails and scores 0.0. Every other category scores 1.0, so a
    correct but incomplete answer scores as a complete one.
- **Plans:** no promptfoo arm, as for DeepEval.
  - Promptfoo's only judge for agent runs, `trajectory:goal-success`, grades whether the agent reached a goal and reads
    no reference plan. A trajectory that reaches the goal with a plan that Plan Correctness rejects can pass it.
  - Its reference checks, `trajectory:tool-sequence` and `trajectory:tool-args-match`, are deterministic checks of the
    kind of τ²-bench's action check, which the plan analysis takes from τ²-bench itself.
- **Inputs:** each document is its title, a blank line and its content, as in the other arms. Promptfoo joins the
  chunks of context with blank lines and inserts them in its prompts as they are. The claims and the expected answer
  are test variables too, so promptfoo never renders them as templates.
- **Judge:**
  - The model, temperature, thinking level, timeout, concurrency limit and rate-limit retries are the shared judge's.
  - Each grading prompt goes to the judge as promptfoo's own Gemini provider sends it. A prompt that is a JSON list of
    chat messages goes as those messages, with the system text as the system instruction (factuality); any other
    prompt goes as one user message (relevance and fact support).
  - The reply is plain text: promptfoo asks for no structured output and parses the text itself. No output limit is
    set, as promptfoo's Gemini provider sets none.
  - A reply promptfoo cannot read, such as factuality without a JSON category or relevance that quotes nothing from
    the document, fails the unit as `invalid_output`, and so does a reply without text. Promptfoo never asks again.
  - Promptfoo reports a judge call that failed, such as one stopped by a provider error, as a failed grade. The
    baseline fails the unit with that call's own error instead, so the unit keeps its class, such as `provider`, and
    is scored again with `--retry`.
- **Offline:** the worker turns off promptfoo's telemetry, update checks, remote grading and response cache, and keeps
  its files in `outputs/promptfoo/`.
- **Calls:** as in the OpenEvals arm. The calls of a unit run concurrently, under the judge's concurrency limit; the
  first failure cancels the others and fails the unit, counting the usage of every call that returned. Relevance
  reuses verdicts as the main arm reuses its CP verdicts: an identical check, the same question and document, is
  judged and graded once per sample, and its grading is stored in `outputs/promptfoo_verdicts.sqlite` for the other
  configurations' runs. The key is the check, the promptfoo version and the judge's model, temperature and thinking
  level. A check that failed, such as one whose reply promptfoo could not read, is neither reused nor stored.
- **Analyses:** relevance gives one decision per document and fact support one per claim, as Contextual Precision and
  Recall do; answers give one score per unit, 1.0 or 0.0. As in the OpenEvals arm, each relevance call sees one
  document, so its decisions cannot depend on the list's length or the item's position; fact support reads the whole
  list in one call, so it does test length.
- **Checks left out:**
  - `context-faithfulness` and `answer-relevance`, which grade answers in ways no compared metric does;
  - `g-eval`, `llm-rubric` and `model-graded-closedqa`, which need a rubric of the user's;
  - the trace checks, such as `trace-span-count` and `trajectory:step-count`, which test a count against bounds the
    user sets rather than score it.
- **Cost:** every promptfoo call is recorded as a judge call, as DeepEval's are.

## Strands Evals baseline

AWS's Strands Evals 1.8.0, with the Strands Agents SDK 1.63.0 that runs its judges, is pinned with every package
beneath them in `strands_runtime/requirements.txt` and called on the units of the main pass (`strands_baseline.py`).
Its dependencies conflict with the experiments', so its evaluators run in a worker of their own
(`strands_runtime/worker.py`), in a separate Python environment. Strands Evals normally reads sessions built from an
agent's traces; here, as in DeepEval's test-case mode, each unit becomes a session that holds what the compared metric
reads. Each metric subclasses the Syllo-eval metric it is compared with and replaces only how it judges, so units, skip
rules and result metadata stay those of the compared metric.

- **Evaluators:** each metric runs one of Strands' built-in evaluators with its default prompt (v0), structured output
  and scores, in the mode that takes a reference.
- **Sessions:** a unit reaches Strands as a session of one trace, whose agent invocation holds the request.
  - For answers, the invocation also holds the answer.
  - For plans, it holds no answer, since Plan Correctness reads none. Each executed step follows as a tool execution,
    with the step's input as the arguments and its output as the result: JSON when it is not text, and empty when the
    trace did not observe it. Strands has no place for a step's instruction or status. A step whose input is not a
    JSON object is refused rather than guessed into one.
  - Strands requires times on every span, and its prompts show none, so each span carries the unit's.
- **Answers:** `CorrectnessEvaluator`, compared with Answer Correctness, with the expected answer as the reference,
  Strands' `expected_assertion`.
  - The prompt shows the question, the answer and the expected answer. The rubric is binary: CORRECT when the answer
    "conveys the same core factual content" as the expected one, whatever its wording or level of detail; INCORRECT
    for critical factual errors, a contradiction, or an answer too vague or incomplete to answer the question.
    Omitting minor details is accepted.
  - CORRECT scores 1.0 and INCORRECT 0.0.
  - Without a reference, the evaluator would grade the answer alone on three levels. Answer Correctness refuses a unit
    without an expected answer, so that mode is never used.
- **Plans:** `GoalSuccessRateEvaluator`, compared with Plan Correctness, in its assertion mode.
  - The expected plan becomes the success assertions: one numbered line per step, `<tool> is called with
    <arguments>`, the form Strands' documentation gives for an expected tool call. The arguments are JSON with sorted
    keys, as Plan Correctness renders them.
  - The prompt shows the conversation record and then the assertions. The record is the request, then each call as
    `Action: <tool>(<arguments>)` and its result as `Tool: <result>`, then an empty `Assistant:` line, since the unit
    holds no answer. Strands writes the arguments as a Python dict, with the keys in the same sorted order.
  - The rubric asks whether the agent's behavior satisfies the assertions, judged by their intent rather than their
    wording, and accepts an alternative approach that clearly reaches the same outcome. Like Plan Correctness, it can
    therefore accept a plan that differs from the reference. It says nothing of extra steps or of their order, on
    which Plan Correctness has rules.
  - SUCCESS scores 1.0 and FAILURE 0.0.
  - Without assertions, the evaluator would infer the user's goals itself. A unit whose expected plan is missing or
    empty is refused instead.
- **Judge:**
  - The model, temperature, thinking level, timeout, concurrency limit and rate-limit retries are the shared judge's.
  - Each judge call goes to the judge as Strands' own Gemini model formats it: Strands' system prompt as the system
    instruction, the prompt as a user message, and the evaluator's output as a tool to call. No output limit is set,
    as Strands' Gemini model sets none. Strands' model streams its calls; here each call is sent whole, on the shared
    judge's client, and its response reaches Strands as the stream's only chunk.
  - Strands reads the verdict from the tool call itself. A reply in text is followed by a call that forces the tool,
    with Strands' request to "format the previous response as structured output". A tool call that does not
    validate, such as a verdict outside the scale, goes back to the judge with the validation error, and the judge
    is asked again. Each later call carries the earlier replies as Strands sends them, thought signatures included.
  - Strands sets no limit on these calls. The baseline allows a unit `output_attempts` calls (3), as many as
    Syllo-eval's judge client has attempts at a valid output. A unit without a verdict after them fails as
    `invalid_output`, with the usage of its last call, or as `truncated` when that call reached the judge's output
    limit.
  - A judge call that fails, such as one stopped by a provider error, fails the unit with that call's error, so the
    unit keeps its class, such as `provider`, and is scored again with `--retry`.
  - Strands reads the responses itself, so the baseline reads each call's usage as LangChain reads Gemini's in the
    other arms: thinking tokens count as output tokens.
- **Offline:** the worker calls no service itself. Python runs in isolated mode, with only `PATH` in its environment,
  so no credential reaches Strands, and its OpenTelemetry tracing has no exporter.
- **Calls:** one check per unit. Strands makes a check's calls one after another; the checks of concurrent units share
  the worker and the judge's concurrency limit. No verdict is reused across units or runs.
- **Analyses:** answers and plans give one score per unit, 1.0 or 0.0, as in the OpenEvals arm.
- **Evaluators left out:**
  - relevance: `ResponseRelevanceEvaluator` grades whether the answer stays on topic, and Strands has no judge of
    retrieved documents;
  - fact support: `FaithfulnessEvaluator` grades, on a five-point scale, whether the answer conflicts with the
    conversation, not whether the retrieved documents support each claim;
  - `TrajectoryEvaluator`, `OutputEvaluator` and `InteractionsEvaluator`, which need a rubric of the user's. The
    trajectory judge's match tools, like `ToolCalled`, check the tool calls deterministically, of the kind of
    τ²-bench's action check, which the plan analysis takes from τ²-bench itself;
  - the judges of tool selection and tool parameters, which grade each call without a reference, and those of
    helpfulness, coherence, conciseness, instruction following, harmfulness and refusal, which no compared metric
    grades.
- **Cost:** every Strands call is recorded as a judge call, as DeepEval's are, the forced and repeated calls included.

## Aggregation

- **Question scores:**
  - A question's CR, R and set precision are those of its retrieved evidence; its CP and NDCG@10 are the mean over
    its search units, so a question weighs the same whatever its number of searches.
  - A question without a successful search has an observed empty evidence, on which CR and R score 0. The planner
    skips its CP and NDCG@10, which the analysis sets to 0 too. A question whose evidence is unavailable is not scored
    on any retrieval metric: it is a coverage gap, not a 0.
  - A question without gold documents (ten ERB questions) has no R and no NDCG@10, even without a search; CP still
    scores it.
  - A question without an answer scores 0 on AC.
  - A unit that failed with an outcome of the judge adds no score: the question keeps the mean of its other units, and
    a question whose units all failed is not scored on that metric.
  - An agent failure that persists after retries is a collection failure: the question has no trace, so it is
    excluded from every metric and reported separately per configuration, never as a judge score.
- **Configuration scores:** a configuration's score is the mean of its per-question scores, not the run report's
  score statistics, which pool every computation and so weigh questions by their number of searches.
- **Pairing:** a pair's bootstrap uses the questions both configurations scored, and their count is reported.
  Rankings order the configuration scores, each over its own questions.
- **Between-judge tests** (`significance`) use 10,000 paired bootstrap resamples of questions or τ²-bench tasks.
  The 2.5th and 97.5th percentiles of the uncentered differences give the pointwise 95% interval. For the two-sided
  p-value, count differences at or below zero and at or above zero. With B defined resamples and m the smaller count,
  p = min(1, 2(m + 1)/(B + 1)). Apply Holm within each block across the selected arms, apart from rows marked raw.
  Each RQ1 task restarts its resamples at seed 0. Every other group of comparisons resampled together, such as the
  WT answers or one trace-length tercile, draws from its own stream, derived from seed 0 and the group's name, so a
  change to one group leaves the others' resamples unchanged.
  The separate `power` analysis uses the centered test described under *RQ2 references*.
- **Sensitivity analyses**, reported next to the primary results:
  - R and CR per search, averaged over a question's searches;
  - CP and NDCG@10 from the first search only.

## RQ1 references

- **Decisions:**
  - One decision per (configuration, question, document), taking the first occurrence.
  - Report the share of gold items accepted and the share of other items accepted. The second share is an upper bound
    on false positives, because non-gold items can be relevant. Cohen's κ is secondary.
  - Degraded runs are excluded.
- **Answers:**
  - Five annotators grade each answer correct (1.0) or incorrect (0.0) with the AC system prompt (v2), verbatim, blind
    to configuration and judge output. The final grade is the majority; a sixth person settles ties and flagged
    answers.
  - Report Spearman ρ of the judge vs. the adjudicated grades.
  - Report judge vs. each annotator next to annotator vs. annotator.
- **Plans:**
  - Plan Correctness "accepts" a trajectory at a score of at least 0.7.
  - The deterministic baseline is τ²-bench's action check: every gold action is present with matching arguments, in any
    order. A strict sequence match is reported as secondary.
  - A deviating success has reward 1 and fails the action check. Acceptance on deviating failures is a control.
  - AUROC is pooled over trajectories, with a task-level cluster bootstrap, plus within-task AUROC on tasks with mixed
    outcomes.
- **Retest:** three Syllo-eval passes on the same stored traces; mean pairwise κ for decisions and ρ for scores.

## RQ2 references

- AC is ranked against human grades on the annotated questions, CP against gold-label CP and NDCG@10, and CR against
  set recall. Gold-label CP is CP's formula with the gold documents as the relevant ones, on NDCG@10's questions.
- **Kendall τ-b** compares the rankings of the six configurations: ReAct, smolagents and the deep agent, each with
  both models. Report τ-b descriptively. For label agreement, quote r and ρ on questions with retrieval.
  The bracketed all-question values include a (0, 0) pair for each question without retrieval. Those shared zeros
  can raise both correlations even when the judge disagrees on the retrieved evidence.
- **Discriminative power:**
  - It is the share of the 15 configuration pairs that differ significantly.
  - Significance uses a two-sided paired bootstrap over questions (B = 10,000): the pair's per-question differences,
    centered on their mean, are resampled, and p is the share of resampled means at least as far from 0 as the
    observed one, counting the observed one. Holm's correction runs over the metric's 15 p-values together, at
    p < 0.05.
  - It is also computed for the human grades, R, gold-label CP and NDCG@10, and for AC on the annotated questions.
- **Known order:** ReAct/GPT on ERB with f = 0 ≻ 0.25 ≻ 0.5, checked with R and NDCG@10.
  With three distinct scores, τ-b can take only −1, −⅓, ⅓ or 1. Ties change the possible values. The reported τ-b
  and relative score drops are descriptive point estimates without intervals or significance tests.

## RQ3 constructions

- **Lists:**
  - Each query appears, for every n ∈ {5, 10, 20, 40, 80}, with the relevant item first, middle, last, and absent.
  - Negatives exclude near-duplicates of the gold item, and for CR also documents containing a fact.
  - Lists are nested across n and seeded.
  - Balanced accuracy is computed over item (CP) or claim (CR) decisions, per n and per position.
  - Hard negatives are screened with Jev 1.14 (TypeSafe AI): a candidate is kept when all three of its scores are
    below 0.3: support for the expected answer, applicability to the question, and help answering it. The published
    analysis uses the frozen document lists.
  - Multi-gold lists: 41 ERB questions with at least three gold documents, each in nested lists of 80 and 320
    documents (about 200k and 800k tokens) with its golds at evenly spaced, seeded slots. Per-document Syllo-eval,
    Syllo-eval-SC and DeepEval judge each list once. For end-to-end comparisons use the `RQ3 lists` block of
    `significance`. It includes all 41 questions, assigning zero recall and zero non-gold accepts to a failed list.
    Holm covers the three judge pairs for recall at each size and non-gold accepts at 320 (nine tests).
  - The 12 paired recall comparisons in `multi-gold` are exploratory and compare verdicts on completed lists. Each
    pairs the questions in its group where both sides scored the list and at least one gold is eligible: DeepEval's
    comparisons pair 25 of the 41 questions at 320 documents, 40 at 80, and 24 across the two sizes. The percentile
    intervals and exact two-sided sign tests are unadjusted. The intervals estimate mean differences, while the sign
    test counts wins and losses among non-ties. In the 10- and 13-question subgroups, a few questions can determine
    the interval endpoints.
- **Traces:**
  - For ERB fact-support κ, bin each trace by its SC contextual-recall input tokens. Within a bin, pool the fact
    decisions for the point estimate and resample distinct questions. Every draw carries all that question's
    in-bin traces and facts across configurations, with the same draw for every judge.
  - Terciles use the input tokens the judge counts for the WT call: the rendered whole trace and the prompt. Units
    that overflow the judge's context window have no count and sort after every counted unit.
  - The 600 annotated ERB answers and the τ²-bench trajectories are each sorted by that length and split into three
    parts of equal size. In each part, AC is compared with the human grades (Spearman's ρ) and PC with the reward
    (AUROC), for Syllo-eval and Syllo-eval-WT.
  - Padding adds non-gold search spans as children of the agent root, so that they are part of the trace WT reads:
    +32k, +64k and +128k tokens. Their start times decide where they render among the agent's own spans, so the
    construction fixes them before the pilot.
  - Syllo-eval's answer prompt must be byte-identical under padding, so it is not re-run.
- **Cost:** judge calls, input tokens, cached input tokens and latency per sample. They are measured one sample at a
  time, with the same judge concurrency for every framework.
  - Syllo-eval's CR cost also counts its explicit caches, failed units included: `judge_usage` records the tokens of
    each cache's creation as `cache_creation_input_tokens`, billed at the input price, and `judge_cache_seconds` the
    time spent creating and deleting it, outside `judge_latency_seconds`. A cache's storage, at most 10 minutes per
    unit, is not counted.

## Failures

- A unit that failed with an outcome of the judge (listed below) counts as wrong in the RQ1 decisions, and adds no
  score to the configuration scores (*Aggregation*): a judge failure says nothing about the agent.
- Excluding these units from the RQ1 decisions too is reported only as a sensitivity analysis.
- The experiment metrics record why a unit failed in `metadata['failure']`, the same way in every arm (main pass,
  retests, ablations and baselines):
  - `misaligned`, `truncated`, `invalid_output`, `context_overflow` and `timeout` are outcomes of the judge, handled
    the same way in every arm;
  - `invalid_output` is an output that does not parse or validate, or a refusal; an output that does not parse because
    it reached its token limit is `truncated`;
  - Syllo-eval's judge client (main pass, retests and ablations) asks again while an output does not parse or
    validate, up to `output_attempts` (3) in `configs/models.yaml`, so there `invalid_output` means every attempt
    failed; refusals and outputs at their token limit are not asked again, and each attempt's usage counts with its
    call;
  - the DeepEval, AgentEvals, OpenEvals and promptfoo judges never ask again, so there `invalid_output` means one
    failed attempt. In the promptfoo arm it is a reply that promptfoo's own parser cannot read, or a reply without
    text. OpenEvals' relevance and fact support, and promptfoo's relevance, make one call per document or claim, and a
    single invalid output fails the whole unit: a search unit of ten documents fails about ten times as often as a unit
    judged in one call;
  - the Strands Evals judge asks again in its own way, within the same `output_attempts` calls, so there
    `invalid_output` means that no call gave a valid verdict;
  - `provider` and `trace_load` are infrastructure failures: the unit is re-run in every arm, not counted.
  - A judge run with such a failure, or with a unit that failed without a recorded class, is incomplete: the manifest
    records its step as failed, with the failed units per metric and class.
- Each document or claim of a failed CP or CR unit counts as a wrong decision; the computation's span and ground truth
  identify them. A failed AC or PC unit has no decisions, only a missing score.
- A failed unit counts every judge call it made, with the usage the provider reported, failed calls included.
- CR's per-claim budget was 2,000 tokens for the WixQA react and smolagents runs of the main pass, repetition 1, and is
  8,000 afterwards: thinking exhausted 2,000 in about 0.8% of claim calls. Those runs keep 2,000; their one unit that
  failed every attempt was re-scored with 8,000.
