"""Audit declared view roles and clear-reference OCR without altering raw records."""
import argparse
import json
from pathlib import Path

from nb_code.texture_reliability.protocol_v2 import audit_protocol, audit_references, hash_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path)
    parser.add_argument('--pilot',type=Path,help='Existing pilot directory; audit scene-aggregate clear-reference CER')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.protocol is None and args.pilot is None:
        parser.error('provide protocol and/or pilot')
    result = {'network_training_allowed':False,'scope':'audit only; raw experiment records unchanged'}
    if args.protocol:
        result['protocol_source_sha256'] = hash_file(args.protocol)
        result['protocol'] = audit_protocol(json.loads(args.protocol.read_text()))
    if args.pilot:
        records_path = args.pilot/'records.jsonl'
        unique = {}
        for line in records_path.open():
            record = json.loads(line)
            measured = record['metrics']
            key = str(record['scene'])
            current = {'id':key,'cer':measured.get('reference_cer'),
                       'characters':measured.get('cer_characters',0)}
            if key in unique and unique[key] != current:
                raise ValueError('Reference metrics are not constant within a scene; provide per-region references instead')
            unique[key] = current
        result['reference_source_sha256'] = hash_file(records_path)
        result['reference_granularity'] = 'scene-aggregate known-box reference OCR; not per-word audit'
        readable_records = [r for r in unique.values() if r['cer'] is not None and r['characters']>0]
        result['reference'] = audit_references(readable_records)
        result['reference']['unknown_scene_ids'] = [r['id'] for r in unique.values() if r not in readable_records]
        result['reference']['all_input_scenes'] = len(unique)
        if result['reference']['unknown_scene_ids']:
            result['reference']['all_references_readable'] = False
    args.output.parent.mkdir(parents=True,exist_ok=True)
    payload = json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output.exists() and args.output.read_text()!=payload:
        raise ValueError('audit inputs changed; choose a new output file')
    args.output.write_text(payload)
    print(payload)


if __name__ == '__main__':
    main()
