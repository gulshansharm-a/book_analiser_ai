#!/usr/bin/env python3
"""Book PDF structure detection with grounded heading IDs and exact PDF coordinates.

Dependencies: pip install pymupdf
Ollama: ollama pull gemma3:12b; ollama serve

Examples:
 python pdf_structurer.py book.pdf --backend ollama --model gemma3:12b -o output
 python pdf_structurer.py book.pdf --no-llm -o output
 python pdf_structurer.py book.pdf --backend openai --base-url http://localhost:8000/v1 --model my-model

Coordinates are PDF points, origin top-left (PyMuPDF coordinate space).
A heading starts at the candidate's bbox y0; its content begins immediately after its bbox.
The PDF is not modified. Output is an audit-friendly JSON and optionally split PDFs.
"""
import argparse
import json
import logging
import os
import re
import sys
import time
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from difflib import SequenceMatcher
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf as fitz

LOG = logging.getLogger('pdf_structurer')


@contextmanager
def open_document(source):
    if source.suffix.lower() not in ('.doc', '.docx'):
        with fitz.open(str(source)) as doc:
            yield doc
        return
    converter = shutil.which('soffice')
    if not converter:
        raise ValueError('DOC/DOCX rendering requires LibreOffice Writer.')
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        original = root / ('source' + source.suffix.lower())
        shutil.copyfile(source, original)
        # Each conversion has its own profile; macros remain disabled.
        profile = root / 'profile'
        (profile / 'user').mkdir(parents=True)
        (profile / 'user/registrymodifications.xcu').write_text(
            '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
            '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop>'
            '</item></oor:items>')
        kwargs = {}
        if os.getuid() == 0:
            for path in [root, *root.rglob('*')]:
                os.chown(path, 65534, 65534)
            kwargs = dict(user=65534, group=65534, extra_groups=[])
        subprocess.run([converter, '-env:UserInstallation=' + profile.as_uri(), '--headless',
                        '--convert-to', 'pdf:writer_pdf_Export', '--outdir', folder, str(original)],
                       cwd=folder, env={'HOME':folder, 'PATH':os.defpath, 'LANG':'C.UTF-8'},
                       check=True, timeout=120, **kwargs)
        if not (root / 'source.pdf').is_file():
            raise ValueError('Word conversion failed: file may be damaged, protected or unsupported.')
        with fitz.open(root / 'source.pdf') as doc:
            yield doc


def normalized(text):
    return re.sub(r'\W+', ' ', text.casefold(), flags=re.UNICODE).strip()


def rect_list(bbox):
    return [round(float(x), 2) for x in bbox]


def extract_pages(doc):
    """Extract lines in reading order, including bbox and page dimensions."""
    pages = []
    for pidx, page in enumerate(doc):
        lines = []
        textpage = None
        extraction = 'native'
        images = page.get_image_info()
        native_text = page.get_text().strip()
        sparse_scan = len(native_text) < 30 and any(
            (fitz.Rect(img['bbox']) & page.rect).get_area() > .65 * page.rect.get_area() for img in images)
        if sparse_scan or (not native_text and (images or page.get_drawings())):
            try:
                tessdata = os.getenv('TESSDATA_PREFIX') or next(
                    (str(p) for p in Path('/usr/share/tesseract-ocr').glob('*/tessdata') if p.is_dir()), None)
                textpage = page.get_textpage_ocr(full=True, dpi=220, tessdata=tessdata,
                                                 language=os.getenv('PDF_OCR_LANG', 'eng'))
                extraction = 'ocr'
            except (RuntimeError, ValueError, OSError) as exc:
                LOG.warning('PDF page %d: OCR unavailable: %s', pidx+1, exc)
                extraction = 'ocr_failed'
        data = page.get_text('dict', textpage=textpage, sort=True, flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
        for block in data.get('blocks', []):
            if block.get('type') != 0:
                continue
            for line in block.get('lines', []):
                spans = [s for s in line.get('spans', []) if s.get('text', '').strip()]
                if not spans:
                    continue
                text = ' '.join(s['text'].strip() for s in spans)
                bbox = rect_list(line['bbox'])
                bold = bool(spans) and all((int(s.get('flags', 0)) & 16) or 'bold' in s.get('font', '').lower() for s in spans)
                lines.append({'text': text, 'bbox': bbox, 'size': round(max(float(s['size']) for s in spans), 2),
                              'bold': bold, 'page': pidx + 1, 'line_index': len(lines),
                              'id': f'P{pidx+1}L{len(lines)+1}'})
        # sort=True generally handles reading order; maintain original extraction sequence
        figures = [rect_list(img['bbox']) for img in images]
        figures.extend(rect_list(r) for r in page.cluster_drawings() if r.width > 30 and r.height > 30)
        try:
            label = page.get_label() or None
        except (IndexError, ValueError):
            label = None
        pages.append({'page': pidx + 1, 'printed_page': label,
                      'figures': figures, 'extraction': extraction, 'width': round(page.rect.width, 2),
                      'height': round(page.rect.height, 2), 'lines': lines})
    # Many PDFs omit PageLabels. Trust a visible numeral only when nearby
    # pages independently confirm the same offset (including odd/even folios).
    folios = {}
    for p in pages:
        numbers = {int(line['text']) for line in p['lines'] if
                   re.fullmatch(r'[0-9]{1,5}', line['text']) and
                   (line['bbox'][1] > .88*p['height'] or line['bbox'][3] < .1*p['height'])}
        if len(numbers) == 1:
            folios[p['page']] = numbers.pop()
    for p in pages:
        pn = p['page']
        p['page_number_source'] = 'pdf_label' if p['printed_page'] else None
        if not p['printed_page'] and pn in folios and any(
            q != pn and folios.get(q) == folios[pn] + q - pn for q in range(pn-2, pn+3)):
            p['printed_page'] = str(folios[pn])
            p['page_number_source'] = 'visible_folio'
    return pages


def classify_pages(pages):
    zone = 'front_matter'
    entries = []
    for p in pages:
        lines = [line['text'].strip() for line in p['lines']]
        text = ' '.join(lines).casefold()
        if 'bonus book excerpt' in text and len(text) < 200:
            zone = 'bonus'
        elif zone != 'bonus' and any(normalized(s) == 'about the author' for s in lines[:5]):
            zone = 'back_matter'
        elif zone == 'front_matter' and any(re.fullmatch(r'introduction|chapter \w+', s, re.I) for s in lines[:5]) and 'contents' not in text:
            zone = 'main'
        p['zone'] = zone
        rows = [re.match(r'(.+?)\s*[.·…]{2,}\s*(\d+)\s*$', s) for s in lines]
        if any(normalized(s) in ('contents', 'table of contents') for s in lines) or sum(bool(r) for r in rows) >= 3:
            p['kind'] = 'toc'
            for r in filter(None, rows):
                entries.append({'title': r[1].strip(), 'printed_page': r[2], 'toc_page': p['page'], 'zone': zone})
        elif lines and all(normalized(s) == 'notes' or s.isdigit() for s in lines) and any(normalized(s) == 'notes' for s in lines):
            p['kind'] = 'notes'
        elif zone == 'back_matter' and re.search(r'\b(order|get) your copy|visit \S+\.com|join for free|order at \S+\.com', text):
            p['kind'] = 'advertisement'
        else:
            p['kind'] = 'content'
    return entries


def detect_candidates(pages, toc, max_heading_chars=160):
    sizes = Counter()
    for page in pages:
        for line in page['lines']:
            text = line['text']
            if 25 <= len(text) <= 350:
                sizes[round(line['size'], 1)] += len(text)
    body_size = sizes.most_common(1)[0][0] if sizes else 10.0
    repeats = Counter()
    for page in pages:
        unique = set()
        for line in page['lines']:
            y0, y1 = line['bbox'][1], line['bbox'][3]
            if y1 < page['height'] * .10 or y0 > page['height'] * .90:
                unique.add((normalized(line['text']), round(y0 / page['height'] * 100)))
        repeats.update(unique)
    cutoff = 3
    toc_titles = {(p, normalized(t)) for _, t, p in toc if t.strip()}
    result = []
    for page in pages:
        if page.get('kind') in ('toc', 'notes', 'advertisement'):
            continue
        previous = None
        for line in page['lines']:
            text, bbox = line['text'], line['bbox']
            center = fitz.Rect(bbox).tl + (fitz.Rect(bbox).br - fitz.Rect(bbox).tl) * .5
            if any(center in fitz.Rect(r) and fitz.Rect(r).get_area() < page['width'] * page['height'] * .8
                   for r in page['figures']):
                previous = None
                continue
            if not (2 <= len(text) <= max_heading_chars):
                previous = None
                continue
            if re.fullmatch(r'[\d\s.\-ivxlcIVXLC]+', text):
                previous = None
                continue
            in_margin = bbox[3] < page['height'] * .10 or bbox[1] > page['height'] * .90
            if in_margin and repeats[(normalized(text), round(bbox[1] / page['height'] * 100))] >= cutoff:
                previous = None
                continue
            toc_hit = (page['page'], normalized(text)) in toc_titles
            numbered = bool(re.match(r'^(?:chapter|part|section|appendix)\s+[\w\d]+\b|^\d+(?:\.\d+){0,3}\s+\S', text, re.I))
            headingish = (line['size'] >= body_size * 1.15 or
                          (line['bold'] and line['size'] >= body_size * .97 and len(text) < 110) or
                          toc_hit or (numbered and (line['bold'] or line['size'] >= body_size)))
            if not headingish:
                previous = None
                continue
            # Merge adjacent wrapped heading lines, retaining a combined bbox.
            if (previous and previous['page'] == line['page'] and
                abs(previous['size'] - line['size']) < .1 and previous['bold'] == line['bold'] and
                previous['last_y'] < bbox[1] and
                -line['size'] * .45 <= bbox[1] - previous['bbox'][3] <= line['size'] * .35 and
                min(previous['bbox'][2], bbox[2]) > max(previous['bbox'][0], bbox[0]) and
                len(previous['text']) + len(text) + 1 <= max_heading_chars):
                previous['text'] += ' ' + text
                previous['last_y'] = bbox[1]
                previous['bbox'] = [min(previous['bbox'][0], bbox[0]), previous['bbox'][1],
                                    max(previous['bbox'][2], bbox[2]), bbox[3]]
                previous['toc_match'] = previous['toc_match'] or toc_hit
                continue
            candidate = {'id': f'H{len(result)+1:06d}', 'page': line['page'],
                         'bbox': bbox.copy(), 'text': text, 'size': line['size'], 'last_y': bbox[1],
                         'line_index': line['line_index'], 'zone': page['zone'], 'printed_page': page['printed_page'],
                         'bold': line['bold'], 'toc_match': toc_hit}
            result.append(candidate)
            previous = candidate
    grouped = []
    opening_styles = Counter()
    for prev, title in zip(result, result[1:]):
        if (prev['page'] == title['page'] and prev['line_index'] <= 2 and
            title['line_index'] == prev['line_index'] + 1 and title['size'] >= prev['size'] * 1.3 and
            abs(title['bbox'][1] - prev['bbox'][3]) < title['size']):
            opening_styles[(round(prev['size']), round(title['size']), prev['bold'], title['bold'])] += 1
    for c in result:
        c.pop('last_y')
        prev = grouped[-1] if grouped else None
        if (prev and prev['page'] == c['page'] and
            (re.fullmatch(r'chapter \w+|preface|introduction', prev['text'], re.I) or
             (prev['line_index'] <= 2 and len(prev['text'].split()) <= 5 and
              opening_styles[(round(prev['size']), round(c['size']), prev['bold'], c['bold'])] >= 3)) and
            c['line_index'] == prev['line_index'] + 1 and c['size'] > prev['size'] and
            abs(c['bbox'][1] - prev['bbox'][3]) < c['size']):
            prev['label'] = prev['text']
            prev['title'] = c['text']
            prev['text'] += ' — ' + c['text']
            prev['bbox'] = rect_list(fitz.Rect(prev['bbox']) | fitz.Rect(c['bbox']))
        else:
            grouped.append(c)
    return grouped, body_size


def toc_text(doc, max_pages=12, max_chars=10000):
    start = None
    for i in range(min(50, len(doc))):
        s = doc[i].get_text()[:650].casefold()
        if re.search(r'\b(?:table of contents|contents)\b', s):
            start = i
            break
    if start is None:
        return ''
    return '\n'.join(f'[PDF page {i+1}]\n{doc[i].get_text()}' for i in range(start, min(start + max_pages, len(doc))))[:max_chars]


def parse_json(text):
    raw = text.strip()
    raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.I)
    raw = re.sub(r'\s*```$', '', raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Retry incomplete batches; accepting individual pairs loses omitted headings.
        match = re.search(r'\{[\s\S]*\}', raw)
        if not match:
            raise ValueError(f'LLM returned invalid JSON: {raw[:250]}')
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f'LLM returned truncated/invalid JSON: {raw[:250]}') from exc
    if isinstance(parsed, dict):
        parsed = parsed.get('entries')
    if not isinstance(parsed, list):
        raise ValueError('Expected JSON object with entries array or a JSON array')
    return parsed


def http_post(url, payload, token='', timeout=900):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


SYSTEM = '''You classify REAL structural headings in a book PDF. You see ONLY pre-extracted heading candidates.
Return JSON exactly: {"entries":[{"id":"H000001","level":1},...]}
Levels: 1=chapter/part/front matter, 2=section, 3=subsection.
Copy ONLY candidate IDs. Never invent IDs, titles, pages, or coordinates.
Exclude running headers, captions, body sentences, decorative lines and contents-list items.
Prefer skipping uncertain headings. Respect TOC/bookmark hierarchy and consistent numbering.
Maintain physical reading order. Output ONLY the entries object. NEVER echo, repeat, or copy the input candidates, keys like toc_excerpt/bookmarks/previous_decisions/candidates, or any prompt text. Do not include explanation.'''


def call_model(backend, model, base_url, context, candidates, toc, bookmarks, previous, num_ctx, retries):
    content = {'toc_excerpt': toc, 'bookmarks': bookmarks, 'preceding_context': [c['text'] for c in context],
               'previous_decisions': previous,
               'candidates': [{'id': c['id'], 'page': c['page'], 'text': c['text'],
                               'font_size': c['size'], 'bold': c['bold'],
                               'zone': c['zone'], 'toc_match': c['toc_match'],
                               'y0': c['bbox'][1]} for c in candidates]}
    user = json.dumps(content, ensure_ascii=False, separators=(',', ':'))
    for attempt in range(retries):
        try:
            if backend == 'ollama':
                url = (base_url or 'http://127.0.0.1:11434').rstrip('/') + '/api/chat'
                schema = {'type':'object', 'required':['entries'], 'additionalProperties':False,
                          'properties':{'entries':{'type':'array', 'items':{'type':'object',
                              'required':['id','level'], 'additionalProperties':False,
                              'properties':{'id':{'enum':[c['id'] for c in candidates]},
                                            'level':{'enum':[1,2,3]}}}}}}
                result = http_post(url, {'model': model, 'stream': False, 'think': False, 'format': schema,
                    'options': {'temperature': 0, 'num_ctx': num_ctx, 'num_predict': 2048},
                    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]})
                raw = result['message']['content']
            elif backend == 'openai':
                url = (base_url or 'http://127.0.0.1:8000/v1').rstrip('/') + '/chat/completions'
                result = http_post(url, {'model': model, 'temperature': 0,
                    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]},
                    token=os.environ.get('OPENAI_API_KEY', 'none'))
                raw = result['choices'][0]['message']['content']
            else:
                raise ValueError('Unsupported backend')
            LOG.info('MODEL OUTPUT attempt %s: %s', attempt + 1, str(raw)[:2000])
            entries = parse_json(raw)
            allowed = {c['id'] for c in candidates}
            clean = []
            seen = set()
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                cid = entry.get('id')
                try:
                    level = int(entry.get('level'))
                except (ValueError, TypeError):
                    continue
                if cid in allowed and cid not in seen and 1 <= level <= 3:
                    clean.append({'id': cid, 'level': level})
                    seen.add(cid)
            return clean
        except (ValueError, KeyError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            LOG.warning('Model attempt %s/%s failed: %s', attempt + 1, retries, exc)
            if attempt + 1 == retries:
                raise RuntimeError('LLM classification failed; no unverified output written') from exc
            time.sleep(min(2 ** attempt, 5))
    return []


def select_headings(candidates, doc, backend, model, base_url, num_ctx, chunk_size, overlap, retries):
    if not candidates:
        return [], []
    toc = [{'page':c['page'], 'title':c['text']} for c in candidates if c['toc_match'] or 'label' in c]
    bookmarks = [{'level': level, 'title': title, 'page': page} for level, title, page in doc.get_toc() if page > 0]
    by_id = {c['id']: c for c in candidates}
    selected = {}
    for start in range(0, len(candidates), chunk_size):
        batch = candidates[start:start + chunk_size]
        # Small overlap supplies boundary context without duplicating decisions.
        context = candidates[max(0, start - overlap):start]
        previous = [{'id': cid, 'level': lvl, 'title': by_id[cid]['text']}
                    for cid, lvl in list(selected.items())[-12:]]
        LOG.info('Classifying candidate %s-%s of %s', start + 1,
                 min(start + chunk_size, len(candidates)), len(candidates))
        response = call_model(backend, model, base_url, context, batch,
                              toc[:150], bookmarks[:150],
                              previous, num_ctx, retries)
        for entry in response:
            selected[entry['id']] = entry['level']
    headings = [dict(c, level=selected[c['id']]) for c in candidates if c['id'] in selected]
    return headings, bookmarks


def heuristic_headings(candidates, doc):
    toc = [(level, normalized(title), page) for level, title, page in doc.get_toc() if page > 0]
    if toc:
        chosen = []
        for c in candidates:
            matches = [level for level, title, page in toc
                       if abs(page - c['page']) <= 1 and normalized(c['text']) == title]
            if matches:
                chosen.append(dict(c, level=min(matches[0], 3)))
        return chosen
    # Conservative: do not fabricate chapters from font-size ranking alone.
    return []


def reading_key(h):
    return (h['page'], h['line_index'])


def attach_boundaries(headings, pages):
    headings.sort(key=reading_key)
    n = len(pages)
    stack = []
    for i, heading in enumerate(headings):
        # Heading boundary includes heading itself, next same/higher-level heading ends unit.
        next_heading = next((h for h in headings[i+1:] if h['level'] <= heading['level']), None)
        page = pages[heading['page'] - 1]
        stop = next((p['page'] for p in pages[heading['page']:] if p['zone'] != page['zone'] or p['kind'] != 'content'), n + 1)
        if next_heading and next_heading['page'] >= stop:
            next_heading = None
        heading['start'] = {'page': heading['page'], 'line_index': heading['line_index'], 'x': heading['bbox'][0], 'y': heading['bbox'][1]}
        heading['end_exclusive'] = ({'page': next_heading['page'], 'x': next_heading['bbox'][0],
                                     'line_index': next_heading['line_index'], 'y': next_heading['bbox'][1]} if next_heading else
                                    {'page': stop, 'line_index': 0, 'x': 0, 'y': 0})
        heading['start_page'] = heading['page']
        end = heading['end_exclusive']
        heading['end_page_inclusive'] = end['page'] - int(end['line_index'] == 0)
        heading['end_page_inclusive'] = max(heading['page'], min(n, heading['end_page_inclusive']))
        while stack:
            end = stack[-1]['end_exclusive']
            if stack[-1]['level'] < heading['level'] and reading_key(heading) < (end['page'], end['line_index']):
                break
            stack.pop()
        heading['parent_id'] = stack[-1]['id'] if stack else None
        stack.append(heading)
    return headings


def extract_unit_text(heading, pages):
    """Extract lines within heading's spatial range; same-page headings handled by y offsets.

    For complex multi-column PDFs, reading order may require a layout-specific parser.
    """
    start, end = heading['start'], heading['end_exclusive']
    collected = []
    for page_number in range(start['page'], min(end['page'], len(pages)) + 1):
        page = pages[page_number - 1]
        for line in page['lines']:
            y = line['bbox'][1]
            if page_number == start['page'] and y + .5 < start['y']:
                continue
            if page_number == end['page'] and y >= end['y'] - .5:
                continue
            collected.append({'page': page_number, 'bbox': line['bbox'], 'text': line['text']})
    return collected


def write_outputs(doc, pages, candidates, headings, bookmarks, args, toc, review=()):
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    headings = attach_boundaries(headings, pages)
    flags = list(review)
    if doc.is_repaired:
        flags.append('PDF required structural repair; verify rendered pages.')
    if Path(args.pdf).suffix.lower() in ('.doc', '.docx'):
        flags.append('Coordinates and pagination refer to the LibreOffice PDF rendering.')
    ocr = [p['page'] for p in pages if p['extraction'] != 'native']
    if ocr:
        flags.append(f'OCR attempted: verify recognition and layout on pages {ocr}')
    empty = [p['page'] for p in pages if not p['lines']]
    if empty:
        flags.append(f'No selectable text; inspect for blank pages or OCR: {empty}')
    for row in toc:
        if not row.get('heading_id'):
            flags.append(f"Unmatched printed TOC entry on PDF page {row['toc_page']}: {row['title']}")
    chosen = {h['id'] for h in headings}
    for c in candidates:
        if c['id'] not in chosen and c['zone'] == 'main' and c['bold'] and c['size'] >= 14 and len(c['text']) < 90:
            flags.append(f"Review skipped heading candidate {c['id']} (page {c['page']}): {c['text']}")
    for heading in headings:
        if heading['level'] > 1 and heading['parent_id'] is None:
            flags.append(f"{heading['id']}: level {heading['level']} has no parent")
        if heading['level'] == 1 and not heading['toc_match'] and 'label' not in heading:
            flags.append(f"Confirm top-level heading on page {heading['page']}: {heading['text']}")
        if not heading['toc_match']:
            box = heading['bbox']
            alongside = any(line['bbox'][1] < box[3] and line['bbox'][3] > box[1]
                            and (line['bbox'][2] < box[0] or line['bbox'][0] > box[2])
                            for line in pages[heading['page']-1]['lines'])
            if alongside:
                flags.append(f"Review possible callout or column label on page {heading['page']}: {heading['text']}")
    if doc.get_toc() and not any(h['toc_match'] for h in headings):
        flags.append('No output heading matched an embedded bookmark.')
    if not headings:
        flags.append('No verified headings found. Review OCR, bookmarks, candidate extraction or model response.')
    document = {'schema_version': '2.1', 'source_pdf': str(Path(args.pdf).resolve()),
                'source_type': Path(args.pdf).suffix.lower().lstrip('.'),
                'printed_toc': toc, 'validation_status': 'needs_review' if flags else 'checks_passed',
                'pages': [{k:p[k] for k in ('page','printed_page','page_number_source','zone','kind','figures','extraction')} for p in pages],
                'page_count': len(doc), 'coordinate_system': 'PyMuPDF PDF points, top-left origin',
                'heading_count': len(headings), 'headings': headings, 'warnings': flags}
    (output / 'candidates.json').write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'report.txt').write_text('\n'.join([
        f'Pages: {len(doc)}', f'Candidates: {len(candidates)}', f'Selected headings: {len(headings)}',
        f'Embedded bookmarks: {len(bookmarks)}', *flags]), encoding='utf-8')
    if args.export_text:
        units = output / 'units'
        units.mkdir(exist_ok=True)
        starts = {reading_key(h): h for h in headings}
        owned = defaultdict(list)
        current = None
        for p in pages:
            for line in p['lines']:
                key = reading_key(line)
                current = starts.get(key, current)
                if current:
                    end = current['end_exclusive']
                    if key >= (end['page'], end['line_index']):
                        current = None
                owned[current['id'] if current else 'unassigned'].append(line)
        ids = [line['id'] for lines in owned.values() for line in lines]
        if len(ids) != len(set(ids)) or len(ids) != sum(len(p['lines']) for p in pages):
            raise ValueError('Unit line coverage mismatch')
        document['coverage'] = {'extracted_text_lines': len(ids), 'unique_exported_lines': len(set(ids)),
                                'unassigned_lines': len(owned['unassigned'])}
        (units / 'unassigned.json').write_text(json.dumps({'heading_id': None, 'lines': owned['unassigned']}, ensure_ascii=False))
        for h in headings:
            lines = owned[h['id']]
            payload = {'heading_id': h['id'], 'title': h['text'], 'level': h['level'],
                       'start': h['start'], 'end_exclusive': h['end_exclusive'], 'lines': lines}
            (units / f"{h['id']}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.split:
        split = output / 'split'
        split.mkdir(exist_ok=True)
        for h in headings:
            if h['level'] > args.depth:
                continue
            start = h['start_page'] - 1
            end = h['end_page_inclusive'] - 1
            sub = fitz.open()
            try:
                sub.insert_pdf(doc, from_page=start, to_page=end)
                sub.save(str(split / f"{h['id']}_L{h['level']}.pdf"))
            finally:
                sub.close()
        flags.append('Split PDFs are PAGE-BASED: if two headings share a page, both PDFs may include that page. Use units/*.json for spatial text boundaries.')
        (output / 'report.txt').write_text((output / 'report.txt').read_text(encoding='utf-8') + '\n' + flags[-1], encoding='utf-8')
    (output / 'structure.json').write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pdf')
    parser.add_argument('-o', '--out', default='output')
    parser.add_argument('--backend', choices=['ollama', 'openai'], default='ollama')
    parser.add_argument('--model', default='gemma3:12b')
    parser.add_argument('--base-url', default=None)
    parser.add_argument('--num-ctx', type=int, default=16384)
    parser.add_argument('--chunk-size', type=int, default=40)
    parser.add_argument('--overlap', type=int, default=10)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--no-llm', action='store_true')
    parser.add_argument('--academic', action='store_true', help='Analyze textbook elements with a local vision model')
    parser.add_argument('--book', action='store_true', help='20-page chunk book analysis with rolling memory')
    parser.add_argument('--chunk-pages', type=int, default=20)
    parser.add_argument('--vision-model', default=os.getenv('PDF_VISION_MODEL', 'gemma4:12b-vision-q4'))
    parser.add_argument('--export-text', action='store_true', help='Export exact line-level unit content JSON')
    parser.add_argument('--split', action='store_true', help='Export page-based split PDFs')
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format='%(levelname)s: %(message)s')
    if args.chunk_size < 1 or args.num_ctx < 512 or args.retries < 1 or args.overlap < 0:
        parser.error('chunk-size and retries must be positive; num-ctx >=512; overlap >=0')
    source = Path(args.pdf)
    if (args.academic or args.book) and (args.no_llm or args.backend != 'ollama'):
        parser.error('--academic/--book requires the Ollama vision backend')
    if not source.is_file():
        parser.error(f'PDF does not exist: {source}')
    with open_document(source) as doc:
        if not doc.is_pdf or doc.needs_pass or len(doc) == 0:
            parser.error('PDF invalid, empty or password protected')
        pages = extract_pages(doc)
        scanned = sum(not p['lines'] for p in pages)
        if scanned:
            LOG.warning('%s pages have no selectable text. OCR may be required.', scanned)
        toc = classify_pages(pages)
        doc_toc = doc.get_toc()
        if args.book:
            from book_pipeline import analyze_book
            headings, review = analyze_book(doc, pages, doc_toc, args, http_post)
            write_outputs(doc, pages, headings, headings, doc_toc, args, toc, review)
            return 0
        if args.academic:
            from academic import analyze
            headings, review = analyze(doc, pages, doc_toc, args, http_post)
            for row in toc:
                hits = [h for h in headings if h['page'] > row['toc_page'] and
                        h['printed_page'] == row['printed_page'] and
                        normalized(row['title']) in normalized(h['text'])]
                if len(hits) == 1:
                    hits[0]['toc_match'] = True
                    row['heading_id'] = hits[0]['id']
            write_outputs(doc, pages, headings, headings, doc_toc, args, toc, review)
            return 0
        candidates, body = detect_candidates(pages, doc_toc)
        anchored = set()
        for row in toc:
            pool = [c for c in candidates if c['page'] > row['toc_page']
                    and (c['zone'] == 'bonus') == (row['zone'] == 'bonus')]
            title = normalized(row['title'])
            matches = [c for c in pool if normalized(c.get('title', c['text'])) == title]
            if not matches:
                matches = [c for c in pool if c['printed_page'] == row['printed_page'] and
                           SequenceMatcher(None, normalized(c.get('title', c['text'])), title).ratio() >= .9]
            exact = [c for c in matches if c['printed_page'] == row['printed_page']]
            matches = exact or matches
            if len(matches) == 1:
                c = matches[0]
                c['toc_match'] = True
                row['heading_id'] = c['id']
                anchored.add(c['id'])
        LOG.info('Pages=%s, body font=%s, candidates=%s', len(doc), body, len(candidates))
        if args.no_llm:
            headings = heuristic_headings(candidates, doc)
            bookmarks = doc.get_toc()
        else:
            headings, bookmarks = select_headings(candidates, doc, args.backend, args.model,
                                                   args.base_url, args.num_ctx, args.chunk_size,
                                                   args.overlap, args.retries)
        selected = {h['id']: h for h in headings}
        for c in candidates:
            native = [lvl for lvl, text, pn in doc_toc if pn == c['page'] and
                      normalized(text) in {normalized(c['text']), normalized(c.get('title', ''))}]
            if native:
                selected[c['id']] = dict(c, level=min(native[0], 3))
            elif 'label' in c:
                selected[c['id']] = dict(c, level=1)
            elif c['id'] in anchored:
                selected.setdefault(c['id'], dict(c, level=1))
        result = write_outputs(doc, pages, candidates, list(selected.values()), bookmarks, args, toc)
        LOG.info('Saved %s headings (%s) to %s', result['heading_count'], result['validation_status'], args.out)
        for h in result['headings']:
            print('  ' * (h['level'] - 1) + f"{h['text']} [p{h['page']}, y={h['bbox'][1]}] ({h['id']})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
