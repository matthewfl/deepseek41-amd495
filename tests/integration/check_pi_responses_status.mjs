// Consume an actual captured capped response with the installed Pi parser.
// Usage: node tests/integration/check_pi_responses_status.mjs trace.sse /path/to/openai-responses-shared.js
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
const [fixture, adapter] = process.argv.slice(2);
if (!fixture || !adapter) throw new Error('Expected native SSE trace and Pi Responses adapter path');
const { processResponsesStream } = await import(pathToFileURL(adapter).href);
const events=fs.readFileSync(fixture,'utf8').split('\n')
    .filter(line=>line.startsWith('data: ')).map(line=>JSON.parse(line.slice(6)));
async function* source(){yield* events;}
const output={role:'assistant',content:[],stopReason:'stop',usage:{input:0,output:0,
    cacheRead:0,cacheWrite:0,totalTokens:0,cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}};
await processResponsesStream(source(),output,{push(){}},{id:'ds41',provider:'local-ds41',
    cost:{input:0,output:0,cacheRead:0,cacheWrite:0}});
assert.equal(output.stopReason,'length');
assert.equal(output.rawStopReason,'incomplete.max_output_tokens');
assert(output.usage.output>0);
console.log('PASS installed Pi parser: native truncated response is length, with usage preserved');
