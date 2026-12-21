#!/usr/bin/env python3
"""Minimal PDF upload UI backed by local Ollama Gemma 4 12B Q4."""
import html
import json
import os
import re
import shutil
import signal
from collections import Counter
import subprocess
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from cgi import FieldStorage

BASE = Path('/opt/pdf-ui')
UPLOADS = BASE / 'uploads'
OUTS = BASE / 'outputs'
MODEL = os.environ.get('PDF_MODEL', 'gemma4:q4')
SCRIPT = '/opt/pdf_structurer/pdf_structurer.py'
jobs = {}
lock = threading.Lock()


def restore_jobs():
    """Rebuild in-memory job state from disk so old result links survive restarts."""
    for out in OUTS.glob('*'):
        if not out.is_dir():
            continue
        jid = out.name
        log = UPLOADS / f'{jid}.log'
        if (out / 'structure.json').exists():
            state, code = 'done', 0
        elif (out / 'stopped.flag').exists():
            state, code = 'stopped', None
        elif log.exists() and 'Traceback' in log.read_text('utf-8', 'replace'):
            state, code = 'error', 1
        else:
            state, code = 'running', None
        jobs[jid] = {'state': state, 'outdir': out, 'name': jid + '.pdf', 'code': code}

STYLE = """
body{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 16px;
background:#0f1117;color:#e7e9ee}
h1{font-size:24px} .card{background:#191c26;border:1px solid #2b3040;border-radius:12px;
padding:20px;margin:16px 0}
input[type=file],button{font-size:16px;padding:10px;margin:6px 0}
button{background:#4f7cff;color:white;border:0;border-radius:8px;cursor:pointer}
a{color:#7aa2ff} pre{background:#0b0d12;border:1px solid #2b3040;padding:12px;
border-radius:8px;overflow:auto;max-height:360px;white-space:pre-wrap}
.ok{color:#5ddc8a}.bad{color:#ff7b7b}.muted{color:#9aa3b5}
ul{line-height:1.7} code{background:#232838;padding:2px 5px;border-radius:4px}
"""


def page(title, body):
    return ('<!doctype html><html><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>{STYLE}</style></head><body>'
            f'{body}</body></html>').encode('utf-8')


def form():
    return page('PDF Structure', """
<h1>PDF / DOC / DOCX → Document structure</h1>
<div class="card">
<form action="/upload" method="post" enctype="multipart/form-data">
  <input type="file" name="pdf" accept=".pdf,.doc,.docx" required><br>
  <label><input type="checkbox" name="book" checked> Book mode: 20-page chunks, full text + images + rolling memory</label><br>
  <label><input type="checkbox" name="units" checked> line-level text JSON (units/)</label><br>
  <label><input type="checkbox" name="split"> page-based split PDFs</label><br>
  <button type="submit">Upload aur Analyze karo</button>
</form>
<div id="prog" style="display:none;margin-top:14px">
  <div style="height:14px;background:#232838;border-radius:7px;overflow:hidden">
    <div id="bar" style="height:100%;width:0;background:#4f7cff;transition:width .15s"></div>
  </div>
  <div id="ptext" class="muted" style="margin-top:6px">Upload 0%</div>
</div>
<pre id="live" style="display:none"></pre>
</div>
<p class="muted">Model hamesha GPU me loaded hai (keep-alive=-1). Output: structure.json, candidates.json, report.txt.</p>
<script>
document.querySelector('form').addEventListener('submit', function(e){
  e.preventDefault();
  var fd = new FormData(this);
  var xhr = new XMLHttpRequest();
  xhr.open('POST', '/upload', true);
  xhr.setRequestHeader('X-Upload-XHR', '1');
  document.getElementById('prog').style.display = 'block';
  document.getElementById('live').style.display = 'block';
  document.getElementById('live').textContent = 'Upload shuru…';
  xhr.upload.onprogress = function(ev){
    if (ev.lengthComputable) {
      var p = Math.round(ev.loaded / ev.total * 100);
      document.getElementById('bar').style.width = p + '%';
      document.getElementById('ptext').textContent = 'Upload ' + p + '%';
    }
  };
  xhr.onload = function(){
    try {
      var r = JSON.parse(xhr.responseText);
      location.href = '/job?id=' + r.id;
    } catch (err) {
      document.getElementById('live').textContent = 'Upload error: ' + xhr.responseText;
    }
  };
  xhr.onerror = function(){ document.getElementById('live').textContent = 'Network error'; };
  xhr.send(fd);
});
</script>
""")


def run_job(jid, pdf, outdir, units, split, book=False):
    cmd = ['python3', SCRIPT, str(pdf), '--backend', 'ollama', '--model', MODEL, '-o', str(outdir)]
    if units:
        cmd.append('--export-text')
    if book:
        cmd.append('--book')
    if split:
        cmd.append('--split')
    log = UPLOADS / f'{jid}.log'
    with lock:
        jobs[jid]['state'] = 'running'
    with log.open('wb') as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                cwd=str(BASE), start_new_session=True)
        (outdir / 'pid').write_text(str(proc.pid))
        with lock:
            jobs[jid]['proc'] = proc
        code = proc.wait()
    with lock:
        if jobs[jid]['state'] != 'stopped':
            jobs[jid]['state'] = 'done' if code == 0 else 'error'
            jobs[jid]['code'] = code
        jobs[jid].pop('proc', None)


MARKER = re.compile(r'(Exercise|Theorem|Example|Definition)\s+\d+(?:\.\d+)*[.:]?', re.I)


def academic_block(jid, out):
    """Render page-owned academic elements with source links and review flags."""
    path = out / 'academic.json'
    if not path.exists():
        return ''
    data = json.loads(path.read_text('utf-8', 'replace'))
    elements = data.get('elements', [])
    sources = data.get('sources', {})
    review = set(data.get('review_ids', []))
    counts = Counter(e.get('role', '?') for e in elements)
    stats = ' · '.join(f'{k}: {v}' for k, v in counts.most_common())
    markers = []
    for e in elements:
        for ref in e.get('refs', []):
            text = sources.get(ref, {}).get('text', '').strip()
            if MARKER.fullmatch(text):
                expected = {'example': 'solved_example'}.get(MARKER.fullmatch(text)[1].lower(),
                                                              MARKER.fullmatch(text)[1].lower())
                ok = e.get('role') == expected
                markers.append(f'<li>{"✓" if ok else "⚠"} <b>{html.escape(text)}</b> → '
                               f'{html.escape(e.get("role", "?"))} '
                               f'<span class="muted">[p{e.get("page")}, {html.escape(ref)}]</span></li>')
    rows = []
    for e in elements:
        text = ' '.join(sources.get(r, {}).get('text', '').strip() for r in e.get('refs', [])).strip()
        flag = ' ⚠️' if e['id'] in review or e.get('needs_review') else ''
        cont = f' ↩{html.escape(str(e["continues_from"]))}' if e.get('continues_from') else ''
        ref = html.escape(', '.join(e.get('refs', [])))
        rows.append(f'<li><b>{html.escape(e.get("role", "?"))}</b>{flag}{cont} '
                    f'<span class="muted">{html.escape(e["id"])} · '
                    f'<a href="/page?id={jid}&n={e["page"]}">p{e["page"]} image</a> · {ref}</span><br>'
                    f'<span class="muted">{html.escape(text[:160])}{"…" if len(text) > 160 else ""}</span></li>')
    warnings = ''.join(f'<li>{html.escape(w)}</li>' for w in data.get('warnings', [])[:30])
    return (f'<div class="card"><h3>Academic blocks ({len(elements)})</h3>'
            f'<p class="muted">{html.escape(stats)}</p>'
            f'<p><strong>{len(review)}</strong> elements flagged for source review</p>'
            '<details open><summary>Structural markers</summary><ul>'
            + (''.join(markers) or '<li class="muted">Koi marker nahi mila</li>') + '</ul></details>'
            '<details><summary>Warnings</summary><ul>'
            + (warnings or '<li class="muted">Koi warning nahi</li>') + '</ul></details>'
            '<details><summary>All blocks in reading order</summary><ul>'
            + ''.join(rows) + '</ul></details></div>')


def find_pid(out):
    """Find the parser PID, including jobs started before a UI restart."""
    pf = out / 'pid'
    if pf.exists():
        try:
            return int(pf.read_text().strip())
        except ValueError:
            pass
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / 'cmdline').read_bytes().decode('utf-8', 'replace')
        except OSError:
            continue
        if 'pdf_structurer.py' in cmd and str(out) in cmd:
            return int(entry.name)
    return None


def live_records(jid, out):
    """Page-wise results, read from the live file or derived from an older job."""
    path = out / 'live.jsonl'
    if path.exists():
        records = []
        for line in path.read_text('utf-8', 'replace').splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
        return records
    data_file = out / 'academic.json'
    if not data_file.exists():
        return []
    data = json.loads(data_file.read_text('utf-8', 'replace'))
    levels = {}
    structure = out / 'structure.json'
    if structure.exists():
        levels = {h['id']: h.get('level', 1) for h in
                  json.loads(structure.read_text('utf-8', 'replace')).get('headings', [])}
    pages = {}
    for e in data.get('elements', []):
        base = levels.get(e.get('heading_id'), 1)
        level = e.get('level') or (base if e['role'] in ('chapter', 'section', 'subsection')
                                   else min(6, base + 1))
        pages.setdefault(e['page'], []).append(
            {'id': e['id'], 'role': e['role'], 'level': level,
             'heading_id': e.get('heading_id'), 'review': e.get('needs_review', False),
             'refs': e.get('refs', [])})
    summaries = data.get('page_summaries', {})
    return [{'page': n, 'summary': summaries.get(str(n), ''), 'warnings': [],
             'blocks': pages[n]} for n in sorted(pages)]


def render_live(jid, records):
    cards = []
    for rec in records:
        blocks = ''.join(
            f'<li style="margin-left:{(b.get("level") or 1) * 12}px">'
            f'L{b.get("level") or 1} <b>{html.escape(b.get("role", "?"))}</b>'
            f'{" ⚠️" if b.get("review") else ""} '
            f'<span class="muted">{html.escape(b.get("id", ""))}</span></li>'
            for b in rec.get('blocks', []))
        summary = html.escape(rec.get('summary') or '(purana job — summary nahi)')
        cards.append(f'<div class="card"><b>Page {rec["page"]}</b> — {summary} '
                     f'<a href="/page?id={jid}&n={rec["page"]}">page image</a>'
                     f'<ul>{blocks}</ul></div>')
    return ''.join(cards) or '<li class="muted">Abhi koi page complete nahi hua</li>'


def toc_block(out):
    path = out / 'toc.json'
    if not path.exists():
        return ''
    try:
        rows = json.loads(path.read_text('utf-8', 'replace'))
    except ValueError:
        return ''
    items = ''.join(
        f'<li style="margin-left:{(r.get("level") or 1) * 14}px">'
        f'<b>{html.escape(str(r.get("title", "")))}</b> '
        f'<span class="muted">printed p{html.escape(str(r.get("printed_page", "")))}</span></li>'
        for r in rows if isinstance(r, dict))
    return ('<details open><summary>Table of contents (separate data)</summary><ul>'
            + (items or '<li class="muted">Koi TOC entry nahi</li>') + '</ul></details>')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, data, ctype='text/html; charset=utf-8', code=200, extra=''):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        if extra:
            self.send_header('Location', extra)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ('/', '/index.html'):
            return self.send(form())
        if u.path == '/status':
            jid = (q.get('id') or [''])[0]
            with lock:
                j = jobs.get(jid)
            if not j:
                return self.send(b'{"state":"missing"}', 'application/json')
            log = UPLOADS / f'{jid}.log'
            full = log.read_text('utf-8', 'replace') if log.exists() else ''
            partial = j['outdir'] / 'live.partial.txt'
            if partial.exists():
                full = full + '\n\n--- LLM live output ---\n' + partial.read_text('utf-8', 'replace')[-6000:]
            tail = full[-6000:]
            marks = re.findall(r'Classifying candidate (\d+)-(\d+) of (\d+)', full)
            progress = round(int(marks[-1][1]) / int(marks[-1][2]) * 100) if marks else 0
            visual = re.findall(r'Academic page (\d+) of (\d+)', full)
            if visual:
                current, total = map(int, visual[-1])
                progress = (current - 1) * 100 // total
            chunks = re.findall(r'Book chunk (\d+) of (\d+)', full)
            if chunks:
                current, total = map(int, chunks[-1])
                progress = (current - 1) * 100 // total
            if j['state'] == 'done':
                progress = 100
            try:
                since = max(0, int((q.get('since') or ['0'])[0]))
            except ValueError:
                since = 0
            live = live_records(jid, j['outdir'])[since:]
            return self.send(json.dumps({'state': j['state'], 'log': tail,
                                         'progress': progress, 'live': live}).encode(), 'application/json')
        if u.path == '/job':
            jid = (q.get('id') or [''])[0]
            with lock:
                j = jobs.get(jid)
            if not j:
                return self.send(page('Not found', '<h1 class="bad">Job nahi mila</h1><a href="/">Wapas</a>'))
            state = j['state']
            log = UPLOADS / f'{jid}.log'
            tail = html.escape(log.read_text('utf-8', 'replace')[-3000:]) if log.exists() else ''
            if state in ('queued', 'running'):
                body = (f'<h1>Processing… <span id="st" class="muted">{html.escape(state)}</span></h1>'
                        '<div style="height:14px;background:#232838;border-radius:7px;overflow:hidden">'
                        '<div id="bar" style="height:100%;width:0;background:#4f7cff;transition:width .2s"></div></div>'
                        '<div id="ptext" class="muted" style="margin:6px 0">LLM progress 0%</div>'
                        '<h3>Page-wise results (live)</h3><div id="livePages"></div>'
                        '<p><button id="stopBtn" onclick="stopJob()">Stop analysis</button></p>'
                        '<h3>Live LLM output</h3><pre id="live"></pre>'
                        f'''<script>
                        var rendered = 0;
                        function stopJob(){{
                          fetch('/stop?id={jid}',{{method:'POST'}}).then(r=>r.json()).then(d=>{{
                            document.getElementById('st').textContent=d.state;
                            document.getElementById('stopBtn').disabled=true;
                          }});
                        }}
                        function esc(s){{var e=document.createElement('div');e.textContent=s||'';return e.innerHTML;}}
                        function renderLive(live){{
                          var box=document.getElementById('livePages');
                          if(!box || !live || !live.length) return;
                          box.insertAdjacentHTML('beforeend', live.map(function(r){{
                            var rows=(r.blocks||[]).map(function(b){{
                              return '<li style="margin-left:'+((b.level||1)*12)+'px">L'+(b.level||1)+
                                ' <b>'+esc(b.role)+'</b>'+(b.review?' ⚠️':'')+
                                ' <span class="muted">'+esc(b.id)+'</span></li>';
                            }}).join('');
                            return '<div class="card"><b>Page '+r.page+'</b> — '+esc(r.summary)+
                              ' <a href="/page?id={jid}&n='+r.page+'">image</a><ul>'+rows+'</ul></div>';
                          }}).join(''));
                          rendered += live.length;
                        }}
                        function poll(){{
                          fetch('/status?id={jid}&since=' + rendered).then(r=>r.json()).then(d=>{{
                            document.getElementById('bar').style.width = d.progress + '%';
                            document.getElementById('ptext').textContent = 'LLM progress ' + d.progress + '%';
                            document.getElementById('st').textContent = d.state;
                            renderLive(d.live);
                            document.getElementById('live').textContent = d.log || '(waiting…)';
                            var p = document.getElementById('live');
                            p.scrollTop = p.scrollHeight;
                            if (d.state === 'done' || d.state === 'error' || d.state === 'stopped') {{ location.reload(); return; }}
                            setTimeout(poll, 800);
                          }}).catch(function(){{ setTimeout(poll, 1500); }});
                        }}
                        poll();
                        </script>''')
                return self.send(page('Processing', body))
            if state == 'stopped':
                out = j['outdir']
                links = ''.join(f'<li><a href="/file?id={jid}&name={n}">{n}</a></li>'
                                for n in ('academic.json', 'toc.json', 'report.txt', 'structure.json')
                                if (out / n).exists())
                body = (f'<h1>Analysis stopped</h1>'
                        '<p class="muted">Jitne pages complete hue, unke results safe hain. '
                        'Dobara chalane par naya job banega.</p>'
                        '<details open><summary>Partial page-wise results</summary>'
                        + render_live(jid, live_records(jid, out)) + '</details>'
                        + toc_block(out) +
                        '<div class="card"><h3>Available files</h3><ul>' + (links or '<li class="muted">Koi file nahi</li>') + '</ul></div>'
                        f'<details><summary>Log</summary><pre>{tail}</pre></details>'
                        '<p><a href="/">Naya PDF</a></p>')
                return self.send(page('Stopped', body))
            out = j['outdir']
            sp = out / 'structure.json'
            if state != 'done' or not sp.exists():
                return self.send(page('Error', f'<h1 class="bad">Analysis failed</h1><pre>{tail}</pre><a href="/">Wapas</a>'))
            doc = json.loads(sp.read_text('utf-8', 'replace'))
            rows = ''.join(
                f'<li>{"&nbsp;&nbsp;" * (h.get("level", 1) - 1)}'
                f'<b>L{h.get("level")}</b> {html.escape(str(h.get("text", "")))} '
                f'<span class="muted">[p{h.get("page")}, y={h.get("bbox", [0,0])[1]}]</span> '
                f'<code>{h.get("id")}</code></li>' for h in doc.get('headings', []))
            links = ''.join(f'<li><a href="/file?id={jid}&name={n}">{n}</a></li>'
                            for n in ('structure.json', 'academic.json', 'toc.json', 'report.txt', 'candidates.json') if (out / n).exists())
            links += f'<li><a href="/zip?id={jid}">all-outputs.zip</a></li>'
            review = html.escape(doc.get('validation_status', 'not validated').replace('_', ' '))
            body = (f'<h1>Analysis complete — {doc.get("heading_count", 0)} headings</h1>'
                    f'<p>Validation: <strong>{review}</strong> · See report.txt for details.</p>'
                    f'<div class="card"><b>{html.escape(j["name"])}</b> · {doc.get("page_count")} pages</div>'
                    '<div class="card"><h3>Files</h3><ul>' + links + '</ul></div>'
                    '<div class="card"><h3>Headings</h3><ul>' + (rows or '<li class="muted">Koi heading nahi mila</li>') + '</ul></div>'
                    '<details open><summary>Page-wise summary + levels</summary>'
                    + render_live(jid, live_records(jid, out)) + '</details>'
                    + toc_block(out)
                    + academic_block(jid, out) +
                    f'<details><summary>Log</summary><pre>{tail}</pre></details>'
                    '<p><a href="/">Naya PDF</a></p>')
            return self.send(page('Result', body))
        if u.path == '/page':
            jid = (q.get('id') or [''])[0]
            n = (q.get('n') or [''])[0]
            with lock:
                j = jobs.get(jid)
            if not j or not n.isdigit():
                return self.send(b'bad request', 'text/plain', 400)
            img = j['outdir'] / 'pages' / f'{int(n)}.jpg'
            if not img.is_file():
                return self.send(b'missing', 'text/plain', 404)
            return self.send(img.read_bytes(), 'image/jpeg')
        if u.path == '/file':
            jid = (q.get('id') or [''])[0]
            name = (q.get('name') or [''])[0]
            with lock:
                j = jobs.get(jid)
            if not j or not re.fullmatch(r'[A-Za-z0-9._-]+', name):
                return self.send(b'bad request', 'text/plain', 400)
            f = j['outdir'] / name
            if not f.is_file():
                return self.send(b'missing', 'text/plain', 404)
            return self.send(f.read_bytes(), 'application/octet-stream')
        if u.path == '/zip':
            jid = (q.get('id') or [''])[0]
            with lock:
                j = jobs.get(jid)
            if not j:
                return self.send(b'missing', 'text/plain', 404)
            zpath = UPLOADS / f'{jid}.zip'
            if not zpath.exists():
                shutil.make_archive(str(UPLOADS / jid), 'zip', j['outdir'])
            return self.send(zpath.read_bytes(), 'application/zip')
        return self.send(b'not found', 'text/plain', 404)

    def do_POST(self):
        if self.path.split('?')[0] == '/stop':
            jid = (parse_qs(urlparse(self.path).query).get('id') or [''])[0]
            with lock:
                j = jobs.get(jid)
                if not j:
                    return self.send(b'{"state":"missing"}', 'application/json')
                if j['state'] not in ('queued', 'running'):
                    return self.send(json.dumps({'state': j['state']}).encode(), 'application/json')
                j['state'] = 'stopped'
            (j['outdir'] / 'stopped.flag').write_text('stopped')
            pid = j['proc'].pid if j.get('proc') else find_pid(j['outdir'])
            if pid:
                try:
                    os.killpg(pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            return self.send(b'{"state":"stopped"}', 'application/json')
        if self.path.split('?')[0] != '/upload':
            return self.send(b'not found', 'text/plain', 404)
        try:
            fs = FieldStorage(fp=self.rfile, headers=self.headers,
                              environ={'REQUEST_METHOD': 'POST', 'CONTENT_TYPE': self.headers.get('Content-Type', '')})
            item = fs['pdf']
            raw = item.file.read()
        except Exception as exc:
            return self.send(page('Error', f'<h1 class="bad">Upload fail: {html.escape(str(exc))}</h1><a href="/">Wapas</a>'))
        name = getattr(item, 'filename', '') or 'upload.pdf'
        suffix = Path(name).suffix.lower()
        if b'%PDF-' in raw[:1024]:
            suffix = '.pdf'
        elif not ((suffix == '.docx' and raw.startswith(b'PK\x03\x04')) or
                  (suffix == '.doc' and raw.startswith(b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'))):
            return self.send(b'Expected a PDF, DOC or DOCX document.', 'text/plain', 400)
        jid = uuid.uuid4().hex[:10]
        pdf = UPLOADS / f'{jid}{suffix}'
        outdir = OUTS / jid
        pdf.write_bytes(raw)
        outdir.mkdir(parents=True, exist_ok=True)
        name = getattr(item, 'filename', 'upload.pdf') or 'upload.pdf'
        with lock:
            jobs[jid] = {'state': 'queued', 'outdir': outdir, 'name': name}
        threading.Thread(target=run_job, args=(jid, pdf, outdir, 'units' in fs, 'split' in fs, 'book' in fs), daemon=True).start()
        if self.headers.get('X-Upload-XHR') == '1':
            return self.send(json.dumps({'id': jid}).encode(), 'application/json')
        return self.send(b'', code=302, extra=f'/job?id={jid}')


if __name__ == '__main__':
    UPLOADS.mkdir(parents=True, exist_ok=True)
    OUTS.mkdir(parents=True, exist_ok=True)
    restore_jobs()
    ThreadingHTTPServer(('127.0.0.1', 8080), Handler).serve_forever()
