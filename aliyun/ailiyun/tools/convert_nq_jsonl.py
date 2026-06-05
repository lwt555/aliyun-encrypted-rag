#!/usr/bin/env python3
"""
Convert a JSONL file that may contain malformed lines into a single JSON array file.
This extractor scans the file for top-level JSON objects by tracking braces and string
quoting, which allows recovering objects that span multiple lines. Malformed fragments
that cannot be parsed are written to a separate file for manual inspection.

Outputs:
 - datasets/nq/corpus_fixed.json   : JSON array of recovered objects
 - test_reports/test_logs/jsonl_conversion_report.json : summary report
 - test_reports/test_logs/jsonl_bad_fragments.txt : examples of bad fragments

Usage: run from workspace root. Operates on datasets/nq/corpus.jsonl by default.
"""
import json
import os
import sys
from pathlib import Path


def extract_json_objects(text):
    objs = []
    fragments = []
    i = 0
    n = len(text)
    while i < n:
        # find next '{'
        start = text.find('{', i)
        if start == -1:
            break
        depth = 0
        in_str = False
        esc = False
        j = start
        while j < n:
            ch = text[j]
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        # end of object
                        fragment = text[start:j+1]
                        objs.append(fragment)
                        i = j + 1
                        break
            j += 1
        else:
            # reached EOF without closing object
            fragment = text[start:]
            fragments.append(fragment)
            break
    return objs, fragments


def main():
    root = Path(__file__).resolve().parents[1]
    src = root / 'datasets' / 'nq' / 'corpus.jsonl'
    if not src.exists():
        print('Source file not found:', src)
        sys.exit(2)

    out_dir = root / 'test_reports' / 'test_logs'
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed_path = root / 'datasets' / 'nq' / 'corpus_fixed.json'
    bad_fragments_path = out_dir / 'jsonl_bad_fragments.txt'
    report_path = out_dir / 'jsonl_conversion_report.json'

    text = src.read_text(encoding='utf-8', errors='replace')
    fragments, trailing = extract_json_objects(text)

    success = []
    failed = []

    for idx, frag in enumerate(fragments):
        try:
            obj = json.loads(frag)
            success.append(obj)
        except Exception as e:
            failed.append({'index': idx, 'error': str(e), 'fragment': frag[:1000]})

    # trailing fragments (incomplete at EOF)
    trailing_failed = []
    for t in trailing:
        try:
            obj = json.loads(t)
            success.append(obj)
        except Exception as e:
            trailing_failed.append({'error': str(e), 'fragment': t[:1000]})

    # write fixed json array
    with fixed_path.open('w', encoding='utf-8') as f:
        json.dump(success, f, ensure_ascii=False)

    # write bad fragments sample
    with bad_fragments_path.open('w', encoding='utf-8') as f:
        f.write('FAILED FRAGMENTS (first 20 shown)\n')
        for item in (failed[:20] + trailing_failed[:20]):
            f.write('ERROR: ' + item.get('error', '<no error>') + '\n')
            f.write(item.get('fragment', '') + '\n')
            f.write('---\n')

    report = {
        'source': str(src),
        'output_fixed': str(fixed_path),
        'bad_fragments_file': str(bad_fragments_path),
        'total_fragments_found': len(fragments),
        'parsed_objects': len(success),
        'failed_fragments': len(failed) + len(trailing_failed),
    }

    with report_path.open('w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print('Done. Parsed:', report['parsed_objects'], 'Failed fragments:', report['failed_fragments'])
    print('Report:', report_path)


if __name__ == '__main__':
    main()
