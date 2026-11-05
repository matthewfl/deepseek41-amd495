#!/usr/bin/env python3
"""Offline actual selection-carrier overlap; raw sliding-window rows excluded."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(path, rows, selected):
    payload = path.read_bytes()
    if len(payload) % (4 * rows):
        raise ValueError(f'{path}: nonintegral I32 carrier shape')
    columns = len(payload) // (4 * rows)
    if columns < selected:
        raise ValueError('carrier narrower than selection')
    values = struct.unpack('<' + 'i' * (len(payload) // 4), payload)
    sets = [set(values[r*columns:r*columns+selected]) for r in range(rows)]
    if any(len(s) != selected or min(s) < 0 for s in sets):
        raise ValueError('expected distinct nonnegative selected IDs per query')
    result = {'path': str(path.resolve()), 'sha256': digest(path),
              'bytes': len(payload), 'carrier_shape': [rows, columns],
              'selection_columns': selected, 'dtype': 'little-endian int32',
              'selected_id_min': min(map(min, sets)),
              'selected_id_max': max(map(max, sets)),
              'selection_sha256': hashlib.sha256(b''.join(
                  payload[r*columns*4:(r*columns+selected)*4] for r in range(rows))).hexdigest(),
              'adjacent_jaccard_mean': statistics.mean(
                  len(a & b)/len(a | b) for a,b in zip(sets,sets[1:])), 'groups': {}}
    for group in (2,4,8,16):
        unions = [len(set.union(*sets[i:i+group])) for i in range(rows-group+1)]
        mean = statistics.mean(unions)
        result['groups'][str(group)] = {
            'sliding_groups':len(unions), 'union_min': min(unions),
            'union_max':max(unions), 'union_mean':mean,
            'dense_compute_amplification':mean/selected,
            'ideal_compressed_fetch_reuse':group*selected/mean}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--rows',type=int,default=256)
    parser.add_argument('--selected',type=int,default=512)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    files=[args.directory/f'state-layer{layer:02d}-selection.bin' for layer in range(20,25)]
    result={'schema':'ds41-selected-id-overlap-v1','raw_window_included':False,
            'scope':'historical actual 4066-token prompt; not 64K/128K',
            'grouping':'all sliding consecutive-query groups; one stream only',
            'analyzer_sha256':digest(Path(__file__)),
            'driver_log':{'path':str((args.directory/'driver.log').resolve()),
                          'sha256':digest(args.directory/'driver.log')},
            'layers':{str(layer):analyze(path,args.rows,args.selected)
                      for layer,path in zip(range(20,25),files)}}
    result['layers_20_through_23_same_selected_carrier']=len({
        result['layers'][str(layer)]['selection_sha256'] for layer in range(20,24)})==1
    args.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
