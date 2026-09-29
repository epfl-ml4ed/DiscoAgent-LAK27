#!/usr/bin/env python3
"""Render a run's indicators.csv as an HTML page for expert rating (RQ2).

For each indicator, the page shows its construct, description, reasoning, and
code, and asks for two ratings:
  - Construct Relevance (choose one): unrelated / associated / primarily driven
  - Evidence Fidelity (check all that apply): main input, context,
    transformation, other (with a required note)

The page is blinded: it is titled with an opaque ID instead of the approach or
run, and the mapping from ID to run is only printed to the terminal. Answers
are cached in the browser's localStorage; the Export button downloads
<id>_annotations.csv with the columns
  Indicator Name, Construct Relevance, CR Comment, Evidence Fidelity, EF Notes
which is the rating file referenced in runs.json.

Usage
-----
python analysis/RQ2/annotation_page.py results/PharmaSim/stage2_doc_browser_logs_<ts>
python analysis/RQ2/annotation_page.py results/PharmaSim/baseline_llm_<ts> --id rater-b
"""

import argparse
import ast
import csv
import html
import os
import re
import secrets


RUBRICS = [
    {
        "key": "construct_relevance",
        "label": "Construct Relevance (choose one)",
        "options": [
            (0, "the indicator is likely unrelated to the intended construct (shown in the description)"),
            (1, "the indicator is plausibly associated with the construct but is also significantly driven by other constructs"),
            (2, "the indicator is primarily driven by the construct with minimal confounding"),
        ],
    },
    {
        "key": "evidence_fidelity",
        "label": "Evidence Fidelity (check all that apply)",
        "type": "checkbox",
        "options": [
            ("evidence", "Main input: the trace filter is too narrow (misses relevant traces) or too broad (includes irrelevant ones)"),
            ("context", "Context: denominator, conditioning or normalization should be adapted"),
            ("transformation", "Transformation: applied operation could be improved"),
            ("other", "Other issue"),
        ],
    },
]


def extract_function_source(impl_src_lines, func_name):
    """Return (source, start_line, end_line) for a top-level function, or None."""
    if not func_name or not impl_src_lines:
        return None
    try:
        tree = ast.parse("\n".join(impl_src_lines))
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            start = node.lineno
            end = getattr(node, "end_lineno", None) or len(impl_src_lines)
            return ("\n".join(impl_src_lines[start - 1: end]), start, end)
    return None


def extract_lines_source(impl_src_lines, spec):
    """Return (source, ranges) where ranges is a list of (lo, hi)."""
    if not spec or not impl_src_lines:
        return None
    ranges = [(int(a), int(b)) for a, b in re.findall(r"(\d+)\s*-\s*(\d+)", spec)]
    if not ranges:
        ranges = [(int(n), int(n)) for n in re.findall(r"\b(\d+)\b", spec)]
    chunks = []
    kept = []
    for lo, hi in ranges:
        lo = max(1, lo)
        hi = min(len(impl_src_lines), hi)
        if lo <= hi:
            chunks.append("\n".join(impl_src_lines[lo - 1: hi]))
            kept.append((lo, hi))
    if not chunks:
        return None
    return ("\n...\n".join(chunks), kept)


def resolve_code(row, impl_src_lines):
    """Return dict with 'src', 'ranges' (list of (lo,hi)), 'label', or None."""
    func = str(row.get("Implementation Function") or "").strip()
    if func:
        res = extract_function_source(impl_src_lines, func)
        if res:
            src, start, end = res
            return {"src": src, "ranges": [(start, end)],
                    "label": f"function {func} (lines {start}–{end})"}
    spec = str(row.get("Implementation Lines") or "").strip()
    if spec:
        res = extract_lines_source(impl_src_lines, spec)
        if res:
            src, ranges = res
            rlabel = ", ".join(f"{a}–{b}" for a, b in ranges)
            return {"src": src, "ranges": ranges, "label": f"lines {rlabel}"}
    return None


def resolve_csv(path):
    if os.path.isdir(path):
        candidate = os.path.join(path, "indicators.csv")
        if not os.path.isfile(candidate):
            raise SystemExit(f"No indicators.csv in {path}")
        return candidate
    if not os.path.isfile(path):
        raise SystemExit(f"Not a file: {path}")
    return path


def render_rubric(indicator_id, rubric):
    input_type = rubric.get("type", "radio")
    if input_type == "checkbox":
        input_name = f'{indicator_id}__{rubric["key"]}[]'
    else:
        input_name = f'{indicator_id}__{rubric["key"]}'
    opts = "".join(
        f'''
        <label class="opt">
          <input type="{input_type}" name="{input_name}" value="{value}">
          <span class="desc">{html.escape(desc)}</span>
        </label>'''
        for value, desc in rubric["options"]
    )
    return f'''
    <div class="rubric" data-key="{rubric["key"]}" data-type="{input_type}">
      <div class="rubric-label">{rubric["label"]}</div>
      {opts}
    </div>'''


def render_rubric_with_notes(indicator_id, rubric):
    base = render_rubric(indicator_id, rubric)
    if rubric["key"] == "construct_relevance":
        base += f'''
    <div class="notes-wrap cr-comment-wrap">
      <label class="notes-label" for="{indicator_id}__cr_comment">
        Comment (optional)
      </label>
      <textarea class="cr-comment" id="{indicator_id}__cr_comment" rows="2"
                placeholder="Optional comment on construct relevance..."></textarea>
    </div>'''
    if rubric["key"] == "evidence_fidelity":
        base += f'''
    <div class="notes-wrap">
      <label class="notes-label" for="{indicator_id}__notes">
        How should the indicator be improved under the available data?
        <span class="required-mark" hidden>*required when "Other issue" is selected</span>
      </label>
      <textarea class="notes" id="{indicator_id}__notes" rows="2"
                placeholder="Describe how to improve the indicator..."></textarea>
    </div>'''
    return base


def render_indicator(idx, row, code_info):
    name = row.get("Indicator Name", "").strip()
    indicator_id = f"ind_{idx}"
    construct = row.get("Construct", "") or ""
    description = row.get("Description", "") or ""
    reasoning = row.get("Reasoning", "") or ""
    impl_ref = str(row.get("Implementation Function") or row.get("Implementation Lines") or "")

    code_block = ""
    if code_info:
        first_line = code_info["ranges"][0][0]
        summary_label = f"Code — {html.escape(code_info['label'])}"
        code_block = f'''
        <div class="field code-field">
          <div class="label">Code</div>
          <details class="code-details">
            <summary>
              <span class="chevron">▸</span>
              <span class="summary-text">{summary_label}</span>
              <a class="jump" href="#L{first_line}" onclick="event.stopPropagation()">jump to source ↓</a>
            </summary>
            <pre class="code"><code class="language-python">{html.escape(code_info["src"])}</code></pre>
          </details>
        </div>'''

    rubrics_html = "".join(render_rubric_with_notes(indicator_id, r) for r in RUBRICS)

    return f'''
    <section class="indicator" id="{indicator_id}" data-name="{html.escape(name)}">
      <h2 class="name">{html.escape(name)}</h2>
      <div class="fields">
        {f'<div class="field"><div class="label">Construct</div><div class="value">{html.escape(construct)}</div></div>' if construct.strip() else ""}
        <div class="field"><div class="label">Description</div><div class="value">{html.escape(description)}</div></div>
        <div class="field"><div class="label">Reasoning</div><div class="value">{html.escape(reasoning)}</div></div>
        {f'<div class="field"><div class="label">Implementation</div><div class="value mono">{html.escape(impl_ref)}</div></div>' if impl_ref else ""}
        {code_block}
      </div>
      <div class="rubrics">{rubrics_html}</div>
    </section>'''


def render_full_source(impl_src_lines):
    """Render implementation.py as a numbered, per-line anchored block."""
    if not impl_src_lines:
        return ""
    lines_html = []
    for i, line in enumerate(impl_src_lines, start=1):
        content = html.escape(line) if line else "&nbsp;"
        lines_html.append(
            f'<div class="src-line" id="L{i}">'
            f'<a class="src-ln" href="#L{i}">{i}</a>'
            f'<code class="language-python src-code">{content}</code>'
            f'</div>'
        )
    return f'''
    <section id="full-source" class="full-source">
      <h2>Full implementation.py</h2>
      <div class="src-block">
        {"".join(lines_html)}
      </div>
    </section>'''


CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 1080px; margin: 0 auto; padding: 20px; color: #222;
       font-size: 16px; }
.header-meta { color: #666; font-size: 14px; margin-bottom: 20px; }
.rubric-guide { background: #f6f4fb; border: 1px solid #ddd6ea;
                border-radius: 6px; padding: 16px 20px; margin-bottom: 24px; font-size: 15px; }
.rubric-guide h3 { margin: 10px 0 4px; font-size: 16px; color: #7a3fbf; }
.rubric-guide ul { margin: 4px 0 8px 20px; padding: 0; }
.rubric-guide li { margin-bottom: 4px; }
.indicator { border: 1px solid #ddd; border-radius: 8px; padding: 18px 20px;
             margin-bottom: 20px; background: #fff; }
.indicator.done { border-color: #a8d5a8; background: #f6fbf6; }
.name { color: #7a3fbf; font-family: "Menlo", monospace; font-size: 18px; margin: 0 0 14px; }
.fields { display: grid; grid-template-columns: 150px 1fr; gap: 8px 14px; margin-bottom: 16px; }
.field { display: contents; }
.label { font-weight: 600; font-size: 14px; color: #555; padding-top: 2px; }
.value { font-size: 15px; line-height: 1.5; }
.value.mono { font-family: "Menlo", monospace; font-size: 14px; }
.code { background: #f4f4f4; padding: 12px; border-radius: 4px; overflow-x: auto;
        font-family: "Menlo", monospace; font-size: 13px; line-height: 1.5;
        white-space: pre; margin: 6px 0 0; }
.code code { font-family: inherit; background: transparent; padding: 0; }
.code-details { margin: 0; }
.code-details summary { cursor: pointer; font-size: 14px; padding: 4px 0;
                        list-style: none; display: flex; align-items: center; gap: 8px; }
.code-details summary::-webkit-details-marker { display: none; }
.code-details .chevron { display: inline-block; transition: transform 0.15s;
                         color: #999; font-size: 18px; line-height: 1;
                         width: 16px; text-align: center; }
.code-details[open] .chevron { transform: rotate(90deg); }
.code-details .summary-text { color: #555; }
.code-details .jump { margin-left: auto; color: #7a3fbf; text-decoration: none;
                      font-size: 13px; }
.code-details .jump:hover { text-decoration: underline; }
.rubrics { border-top: 1px dashed #ccc; padding-top: 14px; display: flex;
           flex-direction: column; gap: 14px; }
.rubric-label { font-weight: 600; font-size: 15px; margin-bottom: 6px; color: #333; }
.opt { display: flex; align-items: flex-start; gap: 10px; font-size: 14px;
       padding: 5px 6px; border-radius: 4px; cursor: pointer; }
.opt:hover { background: #f2f2f2; }
.opt input { margin-top: 3px; width: 18px; height: 18px;
             accent-color: #2f6b3a; }
.score { font-weight: 700; color: #7a3fbf; min-width: 14px; }
.desc { flex: 1; line-height: 1.45; }
.notes-wrap { margin-top: 8px; padding-left: 6px; }
.notes-label { display: block; font-size: 13px; color: #666; margin-bottom: 4px; }
.notes, .cr-comment { width: 100%; font-family: inherit; font-size: 14px;
         padding: 7px 9px; border: 1px solid #ccc; border-radius: 4px;
         resize: vertical; min-height: 44px; }
.notes.missing { border-color: #d64545; background: #fff5f5; }
.required-mark { color: #d64545; font-size: 12px; margin-left: 6px; font-weight: 600; }
.rubric.disabled { opacity: 0.45; pointer-events: none; }
.notes-wrap.disabled { opacity: 0.45; pointer-events: none; }
.toolbar { position: sticky; top: 0; background: #fff; padding: 12px 0;
           border-bottom: 1px solid #ddd; z-index: 10; margin-bottom: 16px;
           display: flex; gap: 12px; align-items: center; }
.toolbar button { padding: 9px 16px; border: 1px solid #7a3fbf; background: #7a3fbf;
                  color: #fff; border-radius: 4px; cursor: pointer; font-size: 14px; }
.toolbar button.secondary { background: #fff; color: #7a3fbf; }
.toolbar .progress { font-size: 14px; color: #555; }

#back-btn { position: fixed; bottom: 24px; right: 24px; z-index: 20;
            padding: 10px 16px; border: 1px solid #7a3fbf; background: #7a3fbf;
            color: #fff; border-radius: 24px; cursor: pointer; font-size: 14px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.2); display: none; }
#back-btn.visible { display: block; }
.full-source { margin-top: 40px; border-top: 2px solid #ddd; padding-top: 20px; }
.full-source h2 { font-size: 18px; color: #333; margin-bottom: 10px; }
.src-block { background: #f8f8f8; border: 1px solid #e5e5e5; border-radius: 6px;
             overflow-x: auto; font-family: "Menlo", monospace; font-size: 13px;
             line-height: 1.55; }
.src-line { display: flex; }
.src-line.target { background: #fff5cc; }
.src-line:hover .src-ln { color: #7a3fbf; }
.src-ln { flex: 0 0 48px; text-align: right; padding: 0 10px; color: #aaa;
          user-select: none; text-decoration: none; border-right: 1px solid #e5e5e5; }
.src-code { flex: 1; padding: 0 10px; white-space: pre; background: transparent; }
"""

JS = """
const CACHE_KEY = 'indicator_annotations::' + document.body.dataset.cacheKey;

function load() {
  try { return JSON.parse(localStorage.getItem(CACHE_KEY) || '{}'); }
  catch { return {}; }
}
function save(data) { localStorage.setItem(CACHE_KEY, JSON.stringify(data)); }

const data = load();

document.querySelectorAll('.indicator').forEach(section => {
  const name = section.dataset.name;
  const entry = data[name] || {};
  section.querySelectorAll('.rubric').forEach(r => {
    const key = r.dataset.key;
    const val = entry[key];
    if (val === undefined || val === null) return;
    if (r.dataset.type === 'checkbox' && Array.isArray(val)) {
      val.forEach(v => {
        const input = r.querySelector(`input[value="${v}"]`);
        if (input) input.checked = true;
      });
    } else {
      const input = r.querySelector(`input[value="${val}"]`);
      if (input) input.checked = true;
    }
  });
  const notesEl = section.querySelector('.notes');
  if (notesEl && entry.notes) notesEl.value = entry.notes;
  const crCommentEl = section.querySelector('.cr-comment');
  if (crCommentEl && entry.cr_comment) crCommentEl.value = entry.cr_comment;
  updateEfDisabled(section);
  updateNotesRequired(section);
  updateDone(section);
});

document.addEventListener('change', e => {
  if (e.target.type !== 'radio' && e.target.type !== 'checkbox') return;
  const section = e.target.closest('.indicator');
  if (!section) return;
  const rubric = e.target.closest('.rubric');
  if (!rubric) return;
  const name = section.dataset.name;
  const key = rubric.dataset.key;
  data[name] = data[name] || {};
  if (rubric.dataset.type === 'checkbox') {
    data[name][key] = [...rubric.querySelectorAll('input:checked')].map(i => i.value);
  } else {
    data[name][key] = parseInt(e.target.value, 10);
  }
  save(data);
  updateEfDisabled(section);
  updateNotesRequired(section);
  updateDone(section);
  updateProgress();
});

document.addEventListener('input', e => {
  const section = e.target.closest('.indicator');
  if (!section) return;
  const name = section.dataset.name;
  data[name] = data[name] || {};
  if (e.target.classList.contains('notes')) {
    data[name].notes = e.target.value;
    save(data);
    updateNotesRequired(section);
    updateDone(section);
    updateProgress();
  } else if (e.target.classList.contains('cr-comment')) {
    data[name].cr_comment = e.target.value;
    save(data);
  }
});

function efDisabled(section) {
  return false;
}

function otherIssueChecked(section) {
  const other = section.querySelector('input[name$="__evidence_fidelity[]"][value="other"]');
  return !!other && other.checked;
}

function notesDisabled(section) {
  return efDisabled(section);
}

function updateEfDisabled(section) {
  const disabled = efDisabled(section);
  const efRubric = section.querySelector('.rubric[data-key="evidence_fidelity"]');
  if (efRubric) {
    efRubric.classList.toggle('disabled', disabled);
    efRubric.querySelectorAll('input').forEach(i => {
      i.disabled = disabled;
      if (disabled) i.checked = false;
    });
  }
  const notesEl = section.querySelector('.notes');
  if (notesEl) {
    const nDisabled = notesDisabled(section);
    const notesWrap = notesEl.closest('.notes-wrap');
    if (notesWrap) notesWrap.classList.toggle('disabled', nDisabled);
    notesEl.disabled = nDisabled;
    if (nDisabled) notesEl.value = '';
  }
  if (disabled) {
    const name = section.dataset.name;
    if (data[name]) {
      delete data[name].evidence_fidelity;
      delete data[name].notes;
      save(data);
    }
  } else if (notesDisabled(section)) {
    const name = section.dataset.name;
    if (data[name]) {
      delete data[name].notes;
      save(data);
    }
  }
}

function notesRequired(section) {
  if (efDisabled(section)) return false;
  return otherIssueChecked(section);
}

function updateNotesRequired(section) {
  const notesEl = section.querySelector('.notes');
  if (!notesEl) return;
  const required = notesRequired(section);
  const empty = !notesEl.value.trim();
  const mark = section.querySelector('.required-mark');
  if (mark) mark.hidden = !required;
  notesEl.classList.toggle('missing', required && empty);
}

function updateDone(section) {
  const cr = section.querySelector('input[name$="__construct_relevance"]:checked');
  const notesOk = !notesRequired(section) ||
                  !!(section.querySelector('.notes')?.value.trim());
  section.classList.toggle('done', !!cr && notesOk);
}

function updateProgress() {
  const total = document.querySelectorAll('.indicator').length;
  const done = document.querySelectorAll('.indicator.done').length;
  document.getElementById('progress').textContent = `${done} / ${total} annotated`;
}
updateProgress();

document.getElementById('export-btn').addEventListener('click', () => {
  const missing = [];
  document.querySelectorAll('.indicator').forEach(section => {
    if (notesRequired(section) &&
        !section.querySelector('.notes').value.trim()) {
      missing.push(section.dataset.name);
    }
  });
  if (missing.length) {
    alert('Notes are required when "Other issue" is selected. Missing for:\\n\\n' +
          missing.map(n => '• ' + n).join('\\n'));
    const first = document.querySelector('.notes.missing');
    if (first) { first.scrollIntoView({behavior: 'smooth', block: 'center'}); first.focus(); }
    return;
  }
  const rows = [['Indicator Name', 'Construct Relevance', 'CR Comment',
                 'Evidence Fidelity', 'EF Notes']];
  document.querySelectorAll('.indicator').forEach(section => {
    const name = section.dataset.name;
    const entry = data[name] || {};
    const ef = entry.evidence_fidelity;
    const efStr = Array.isArray(ef) ? ef.join(';') : (ef ?? '');
    rows.push([
      name,
      entry.construct_relevance ?? '',
      entry.cr_comment ?? '',
      efStr,
      entry.notes ?? '',
    ]);
  });
  const csv = rows.map(r => r.map(cell => {
    const s = String(cell);
    return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }).join(',')).join('\\n');
  const blob = new Blob([csv], {type: 'text/csv'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = document.body.dataset.cacheKey + '_annotations.csv';
  a.click();
  URL.revokeObjectURL(a.href);
});

document.getElementById('clear-btn').addEventListener('click', () => {
  if (!confirm('Clear all cached annotations for this page?')) return;
  localStorage.removeItem(CACHE_KEY);
  location.reload();
});

if (location.hash) {
  history.replaceState(null, '', location.pathname + location.search);
  window.scrollTo(0, 0);
}

function jumpTo(id) {
  const target = document.getElementById(id);
  if (!target) return;
  document.querySelectorAll('.src-line.target').forEach(el => el.classList.remove('target'));
  if (target.classList.contains('src-line')) target.classList.add('target');
  target.scrollIntoView({behavior: 'smooth', block: 'start'});
}

let lastIndicatorId = null;
document.querySelectorAll('.code-details .jump').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    e.stopPropagation();
    const section = link.closest('.indicator');
    if (section) lastIndicatorId = section.id;
    const id = link.getAttribute('href').slice(1);
    jumpTo(id);
  });
});

document.querySelectorAll('.src-ln').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    const id = link.getAttribute('href').slice(1);
    jumpTo(id);
  });
});

const backBtn = document.getElementById('back-btn');
const fullSource = document.getElementById('full-source');
backBtn.addEventListener('click', () => {
  if (!lastIndicatorId) return;
  jumpTo(lastIndicatorId);
});

if (fullSource && 'IntersectionObserver' in window) {
  const io = new IntersectionObserver(entries => {
    const visible = entries[0].isIntersecting;
    backBtn.classList.toggle('visible', visible && !!lastIndicatorId);
  }, {threshold: 0});
  io.observe(fullSource);
}

if (window.hljs) {
  document.querySelectorAll('pre code.language-python').forEach(el => {
    hljs.highlightElement(el);
  });
  document.querySelectorAll('code.src-code.language-python').forEach(el => {
    hljs.highlightElement(el);
  });
}
"""


def build_html(title, cache_key, indicators_html, full_source_html):
    rubric_guide_items = ""
    for rubric in RUBRICS:
        items = "".join(
            f"<li>{html.escape(d)}</li>" for _v, d in rubric["options"]
        )
        rubric_guide_items += f"<h3>{rubric['label']} (in this learning context)</h3><ul>{items}</ul>"

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Annotate: {html.escape(title)}</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/styles/github.min.css">
  <script src="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/highlight.min.js"></script>
  <style>{CSS}</style>
</head>
<body data-cache-key="{html.escape(cache_key)}">
  <div class="toolbar">
    <button id="export-btn">Export CSV</button>
    <button id="clear-btn" class="secondary">Clear cache</button>
    <span class="progress" id="progress"></span>
  </div>
  <div class="header-meta">Answers auto-save to your browser (localStorage).</div>
  <div class="rubric-guide">
    <div><b>Rate each indicator on two rubrics:</b></div>
    {rubric_guide_items}
  </div>
  {indicators_html}
  {full_source_html}
  <button id="back-btn" title="Back to indicator">← Back to indicator</button>
  <script>{JS}</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="run directory containing indicators.csv, or the csv path itself")
    ap.add_argument("--id", default=None,
                    help="opaque page ID shown to the rater (default: random)")
    ap.add_argument("--output", default=None,
                    help="output HTML path (default: annotate_<id>.html in the current directory)")
    ap.add_argument("--no-code", action="store_true",
                    help="do not inline implementation code")
    args = ap.parse_args()

    csv_path = resolve_csv(os.path.abspath(args.target))
    folder = os.path.dirname(csv_path)

    impl_src_lines = None
    if not args.no_code:
        impl_path = os.path.join(folder, "implementation.py")
        if os.path.isfile(impl_path):
            with open(impl_path) as f:
                impl_src_lines = f.read().splitlines()

    sections = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if not row.get("Indicator Name"):
                continue
            code_info = resolve_code(row, impl_src_lines) if impl_src_lines else None
            sections.append(render_indicator(idx, row, code_info))

    full_source_html = render_full_source(impl_src_lines) if impl_src_lines else ""

    identifier = args.id or secrets.token_hex(3)
    out_path = args.output or f"annotate_{identifier}.html"
    with open(out_path, "w") as f:
        f.write(build_html(identifier, identifier, "\n".join(sections), full_source_html))
    print(f"Wrote {out_path} ({len(sections)} indicators)")
    print(f"Page ID {identifier} -> {folder}  (keep this mapping away from the rater)")


if __name__ == "__main__":
    main()
