"""Prepare same-state B2/B3/B5 screen; never invent conditional target labels."""
import argparse
import json
from pathlib import Path
import re
import struct


def prepare(run):
    sessions = []
    tokens = []
    for line in (run / 'gdb.log').read_text().splitlines():
        match = re.search(r'\[ds4-spec-token\] out=(\d+) step=(\d+) slot=(\d+) token=(\d+)(.*)', line)
        if match:
            tokens.append(tuple(map(int, match.groups()[:4])) + ('bonus' in match[5],))
        if '[ds4-spec-summary]' in line:
            fields = dict(re.findall(r'(\w+)=([^ ]+)', line))
            sessions.append((fields, tokens))
            tokens = []
    cases = []
    for phase in ('cold', 'continued'):
        manifest = json.loads((run / 'drafts' / phase / 'manifest.json').read_text())
        heads = {row['case']: row for row in map(json.loads, (run / f'{phase}-head-replay.jsonl').read_text().splitlines())}
        start = manifest['cases'][0]['position']
        matching = [(s,t) for s,t in sessions if int(s['start_pos']) == start]
        assert len(matching) == 1
        summary, trace = matching[0]
        assert [t[0] for t in trace] == list(range(int(summary['generated'])))
        position = start
        by_position = {}
        for step in range(int(summary['steps'])):
            group = [t for t in trace if t[1] == step]
            assert group and [t[2] for t in group] == list(range(1, len(group)+1))
            censored = step == int(summary['steps'])-1
            if not censored:
                assert sum(t[4] for t in group) == 1 and group[-1][4]
            by_position[position] = (group, censored)
            position += len(group)
        for entry in manifest['cases']:
            capture = Path(entry['capture'])
            metadata = json.loads((capture / 'metadata.json').read_text())
            assert metadata['block_size'] == 2
            raw = (capture / 'noise_ids.i32').read_bytes()
            noise_ids = struct.unpack('<' + 'i' * (len(raw)//4), raw)
            assert noise_ids[0] == metadata['seed_token'] and len(noise_ids) == 2
            # Official checkpoint config supplies the actual noise token identity.
            config = json.loads((Path(metadata['provenance']['checkpoint']) / 'config.json').read_text())
            assert all(i == config.get('text_config', config)['dspark_noise_token_id'] for i in noise_ids[1:])
            group, censored = by_position[entry['position']]
            observed = heads[entry['name']]['ids'][1:3]
            assert heads[entry['name']]['position'] == entry['position']
            accepted = len(group)-1
            assert observed[:accepted] == [t[3] for t in group[:accepted]] or censored
            known = [group[0][3]]
            if not censored and accepted >= 1 and len(group) >= 2:
                known.append(group[1][3])
            if not censored and accepted >= 2 and len(group) >= 3:
                # The bonus is a third conditional target only on the recorded
                # accepted-two branch. New branches remain unknown.
                known.append(group[2][3])
            cases.append(dict(name=phase+'-'+entry['name'], capture=str(capture),
                              position=entry['position'], phase=phase, recorded=observed,
                              target_known=known, labels_censored=censored,
                              capture_case_id=entry['capture_case_id']))
    return dict(schema='ds41-mtp-phase-screen-v1', source_run=str(run),
                scope='same captured states; conditional labels only; final rounds censored', cases=cases)

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();result=prepare(args.run);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'cases':len(result['cases']), 'phases':{p:sum(c['phase']==p for c in result['cases']) for p in ('cold','continued')}}))
