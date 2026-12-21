import json
from pathlib import Path

import pymupdf
import pytest

from pdf_structurer import main, parse_json


def test_wrapped_title_toc_and_line_ownership(tmp_path):
    source = tmp_path / 'fixture.pdf'
    with pymupdf.open() as doc:
        doc.new_page().insert_text((35, 65), 'Prefatory material')
        toc = doc.new_page()
        toc.insert_text((35, 65), 'Contents')
        toc.insert_text((35, 90), 'Unusual Wrapped Title........7')
        page = doc.new_page()
        page.insert_text((216, 80), 'Chapter Twenty', fontsize=14)
        page.insert_text((35, 100), 'Unusual Wrapped', fontsize=21)
        page.insert_text((35, 123), 'Title', fontsize=21)
        page.insert_text((35, 250), 'Some ordinary body text for the fixture.', fontsize=10)
        doc.set_page_labels([{'startpage':2, 'style':'D', 'firstpagenum':7}])
        doc.save(source)
    out = tmp_path / 'out'
    assert main([str(source), '--no-llm', '--export-text', '-o', str(out)]) == 0
    result = json.loads((out / 'structure.json').read_text())
    chapter, = result['headings']
    assert chapter['title'] == 'Unusual Wrapped Title'
    assert (chapter['page'], chapter['printed_page']) == (3, '7')
    assert result['printed_toc'][0]['heading_id'] == chapter['id']
    lines = [line['id'] for path in (out / 'units').glob('*.json')
             for line in json.loads(path.read_text())['lines']]
    assert len(lines) == len(set(lines)) == 7


def test_truncation_requires_retry():
    with pytest.raises(ValueError):
        parse_json('{"entries":[{"id":"H000001","level":1},')


def test_academic_coverage_and_continuation():
    from academic import audit_elements, reconcile
    sources = [{'id': f'P2L{i}', 'text': 'body'} for i in range(1, 5)]
    previous = {'id':'P1L8', 'role':'proof', 'page':1, 'refs':[], 'open':True}
    group = {'role':'proof', 'refs':[1, 2], 'open':False, 'uncertain':False,
             'continues_from':'P1L8'}
    items, issues = reconcile([group, dict(group, refs=[2, 3, 99], continues_from='')],
                              sources, 2, {'P1L8': previous})
    assert issues and items[0]['continues_from'] == 'P1L8'
    assert sorted(r for item in items for r in item['refs']) == [s['id'] for s in sources]
    assert {x['id'] for x in items if x['needs_review']} == {'P2L2', 'P2L4'}
    units, _ = audit_elements([previous, *items], {s['id']:s for s in sources})
    assert units['P1L8'] == ['P1L8','P2L1']
