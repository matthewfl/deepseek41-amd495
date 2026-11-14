// Model-free compatibility check against an installed Pi client.
// Usage: node tests/integration/check_pi_responses_stream.mjs <fixture.sse> <pi-ai/openai-responses-shared.js>
// Generate fixture: build/server/ds41-sse-incremental --responses-fixture > fixture.sse
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
const [fixture, adapter, expectedStop = 'stop'] = process.argv.slice(2);
if (!fixture || !adapter) throw new Error('Expected SSE fixture path and Pi Responses adapter path');
const { processResponsesStream } = await import(pathToFileURL(adapter).href);
const events = fs.readFileSync(fixture, 'utf8').split('\n')
    .filter(line => line.startsWith('data: ')).map(line => JSON.parse(line.slice(6)));
async function* source() { yield* events; }
const output = {role: 'assistant', content: [], stopReason: 'stop', usage: {
    input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
    cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0}
}};
const observed = [];
const consume = () => processResponsesStream(source(), output, {push: event => observed.push(structuredClone(event))}, {
    id: 'ds41', provider: 'local-ds41', cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
});
if (expectedStop === 'invalid_tool_call') {
    await assert.rejects(consume(), /invalid_tool_call/);
    assert.equal(output.rawStopReason, 'failed');
    assert(!output.content.some(block => block.type === 'toolCall'));
    console.log('PASS Pi rejects malformed tool response; no partial tool execution');
    process.exit(0);
}
await consume();
assert(observed.some(event => event.type === 'thinking_delta' && event.delta === 'consider carefully'));
assert(observed.some(event => event.type === 'thinking_end' && event.content === 'consider carefully'));
assert(output.content.some(block => block.type === 'text' && block.text === 'answer'));
assert.equal(output.stopReason, expectedStop);
if (expectedStop === 'length') assert.equal(output.rawStopReason, 'incomplete.max_output_tokens');
console.log(`PASS Pi Responses parser: thinking, answer, stopReason=${expectedStop}`);
