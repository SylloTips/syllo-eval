// Runs promptfoo's checks for the promptfoo baseline (promptfoo_baseline.py), which starts it with Node.js 22.22 or
// later. Each judge call a check makes goes back to Python, which answers it with the shared judge model.
//
// Messages are JSON, one per line. Python sends a check, {op: 'check', id, assertion, vars, prompt, output}, and the
// judge's reply to each judge call, {op: 'judged', id, call, output} or {op: 'judged', id, call, error}. The worker
// sends {op: 'ready', promptfoo, node} once promptfoo is loaded, {op: 'judge', id, call, prompt} for each judge call,
// and then the check's grading result, {op: 'result', id, result}, or {op: 'failed', id, error} when the check throws.
// It exits when its input ends.

import { readFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';

// Only the messages go to the real stdout. Anything else written there, such as promptfoo's logs, goes to stderr, so
// it cannot break a message. Promptfoo is loaded after this switch.
const writeMessageLine = process.stdout.write.bind(process.stdout);
process.stdout.write = process.stderr.write.bind(process.stderr);

const { assertions } = await import('promptfoo');
const { version } = JSON.parse(
  await readFile(new URL('./node_modules/promptfoo/package.json', import.meta.url), 'utf8'),
);

// Large inputs that the grading metadata repeats: Python sent them, so they are not sent back.
const ECHOED_METADATA = ['context', 'contextUnits'];

// The pending judge calls, by `${check id}:${call number}`.
const pendingCalls = new Map();

function send(message) {
  writeMessageLine(`${JSON.stringify(message)}\n`);
}

// The grading provider of every check: promptfoo calls it with the rendered grading prompt.
function judgeProvider(id) {
  let calls = 0;
  return {
    id: () => 'syllo-eval-shared-judge',
    callApi: (prompt) =>
      new Promise((resolve) => {
        calls += 1;
        pendingCalls.set(`${id}:${calls}`, resolve);
        send({ op: 'judge', id, call: calls, prompt });
      }),
  };
}

async function runCheck({ id, assertion, vars, prompt, output }) {
  try {
    const result = await assertions.runAssertion({
      assertion,
      test: { vars, options: { provider: judgeProvider(id) } },
      prompt,
      providerResponse: { output },
    });
    const metadata = { ...result.metadata };
    for (const key of ECHOED_METADATA) {
      delete metadata[key];
    }
    send({
      op: 'result',
      id,
      result: { pass: result.pass, score: result.score, reason: result.reason, metadata },
    });
  } catch (error) {
    send({ op: 'failed', id, error: error instanceof Error ? error.stack || error.message : String(error) });
  }
}

function answerJudgeCall({ id, call, output, error }) {
  const key = `${id}:${call}`;
  const resolve = pendingCalls.get(key);
  if (!resolve) {
    console.error(`promptfoo worker: no pending judge call ${key}`);
    return;
  }
  pendingCalls.delete(key);
  resolve(error === undefined ? { output } : { error });
}

const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
lines.on('line', (line) => {
  if (!line.trim()) {
    return;
  }
  const message = JSON.parse(line);
  if (message.op === 'check') {
    void runCheck(message);
  } else if (message.op === 'judged') {
    answerJudgeCall(message);
  } else {
    console.error(`promptfoo worker: unknown message ${message.op}`);
  }
});
lines.on('close', () => process.exit(0));

send({ op: 'ready', promptfoo: version, node: process.version });
