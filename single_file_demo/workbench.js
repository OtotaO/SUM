import { distillRecord, expandRecord } from './distiller.js';
import { ingest, correctionSpans, makeReadingPacket, verifyReadingPacket, openReadingPacket, parsePacketBytes, READING_SCHEMA, READING_SCOPE, MAX_PACKET_BYTES, EngineError } from './engine.js';
import { DETAIL_SCOPE } from './detail_flags.js';
import { hashText, compareTexts, makeReviewPacket, verifyReviewPacket, checkRenderBinding, publicJwks, pinPacketKey, keyWarning, quoteKid, receiptFailure } from './review_packet.js';

const $ = id => document.getElementById(id);
let current = null;
let generation = 0;
let exportRevision = 0;
let render = null;
let jwks = null; // keys carried by an opened packet (unsigned), or null
let siteKeys = null; // this site's /.well-known/jwks.json; a packet never sets it
const status = message => { $('workbench-status').textContent = message; };
// The depth reader sits above the comparison, so it reports beside its own button. A cached page from
// before that line existed falls back to the shared status line instead of failing.
const distillLine = () => $('distill-status') || $('workbench-status');
const distillStatus = message => { distillLine().textContent = message; };

function resetReview() {
  generation++;
  stopDetailChecks();
  current = null;
  $('review-panel').hidden = true;
  $('export-review-btn').disabled = true;
  status('Texts changed. Compare again to start a new review.');
}

function resetReceipt() {
  generation++;
  render = null;
  jwks = null;
  siteKeys = null;
  $('verify-receipt-btn').disabled = true;
  $('verify-receipt-result').textContent = '';
  $('verify-receipt-result').style.display = 'none';
  $('render-trust-status').textContent = 'Receipt not checked:';
  if (current) {
    // The text comparison remains useful, but can no longer export an old
    // receipt after settings change, a failed render, or an input edit.
    current.render = null;
    $('export-review-btn').disabled = false;
    status('Render evidence cleared. The current text comparison remains unsigned.');
  }
}

$('prose').addEventListener('input', resetReview);
$('rewrite').addEventListener('input', () => { window.invalidateRender(); resetReview(); });
document.addEventListener('sum:render-reset', resetReceipt);

// A find action highlights the passage in its box. The box is read-only until the user clicks into it or
// leaves it, so a stray keystroke cannot replace the highlighted text and discard the recorded review.
const FOUND_PASSAGE_WARNING = 'That box is showing a found passage. Click in it to edit; editing the texts starts a new review.';
function selectIn(field, start, end) {
  const box = $(field);
  box.readOnly = true;
  box.focus();
  box.setSelectionRange(start, end);
  scrollToPassage(box, start);
  box.scrollIntoView({ block: 'center' });
}
// Chrome selects a passage without scrolling the box's own text to it, so after a long paste, which leaves
// the box scrolled to its end, a passage near the top stayed out of sight. A hidden copy of the box, with
// its font, padding, border, box sizing, wrapping and text width, measures how far down the passage
// starts, and the box scrolls to put that line near its middle.
const MIRRORED = ['box-sizing', 'padding-top', 'padding-right', 'padding-bottom', 'padding-left',
  'border-top-width', 'border-right-width', 'border-bottom-width', 'border-left-width',
  'border-top-style', 'border-right-style', 'border-bottom-style', 'border-left-style',
  'font-family', 'font-size', 'font-style', 'font-variant', 'font-weight', 'font-stretch', 'line-height',
  'letter-spacing', 'word-spacing', 'tab-size', 'text-indent', 'text-transform'];
function scrollToPassage(box, start) {
  const style = window.getComputedStyle(box), mirror = document.createElement('div'), marker = document.createElement('span');
  for (const name of MIRRORED) mirror.style.setProperty(name, style.getPropertyValue(name));
  const px = name => parseFloat(style.getPropertyValue(name)) || 0;
  // The client width leaves out the border and any scrollbar, so the copy's text is exactly as wide as the box's.
  const width = style.getPropertyValue('box-sizing') === 'border-box'
    ? box.clientWidth + px('border-left-width') + px('border-right-width')
    : box.clientWidth - px('padding-left') - px('padding-right');
  Object.assign(mirror.style, { position: 'absolute', top: '0', left: '-10000px', visibility: 'hidden', overflow: 'hidden',
    whiteSpace: 'pre-wrap', overflowWrap: 'break-word', width: `${width}px` });
  mirror.setAttribute('aria-hidden', 'true');
  // Only the text before the passage moves it down; the marker holds a few characters of the passage,
  // not the rest of the text, so a find near the start of a long text lays out almost nothing.
  marker.textContent = box.value.slice(start, start + 64) || '.';
  mirror.append(box.value.slice(0, start), marker);
  document.body.append(mirror);
  const top = marker.offsetTop;
  mirror.remove();
  box.scrollTop = Math.max(0, top - box.clientHeight / 2);
}
for (const field of ['prose', 'rewrite']) {
  const unlock = () => {
    $(field).readOnly = false;
    if (field === 'prose' && distillLine().textContent === FOUND_PASSAGE_WARNING) distillStatus('');
  };
  $(field).addEventListener('pointerdown', unlock);
  // Switching tab or app also blurs the box; it stays read-only until focus really moves elsewhere on the page.
  $(field).addEventListener('blur', () => setTimeout(() => { if (document.activeElement !== $(field) && document.hasFocus()) unlock(); }, 0));
  $(field).addEventListener('keydown', event => {
    if (!$(field).readOnly || event.key.length !== 1 || event.ctrlKey || event.metaKey) return;
    // Report next to the box: the original's nearest status line is the one under its depth button.
    (field === 'prose' ? distillStatus : status)(FOUND_PASSAGE_WARNING);
  });
}
// A box's value has each CR LF as LF (HTML line-break normalisation). An opened packet's texts can keep
// CR LF, so an offset into them moves back one for each CR LF before it.
const boxOffset = (text, i) => i - (text.slice(0, i).match(/\r\n/g)?.length ?? 0);

function spanCell(span, field) {
  const cell = document.createElement('div');
  if (!span) { cell.textContent = field === 'prose' ? 'No matched source passage.' : 'No literal match in the rewrite.'; return cell; }
  const link = document.createElement('button');
  link.className = 'link-btn';
  link.textContent = `${field === 'prose' ? 'Source' : 'Rewrite'} passage ${span.id.slice(1)}`;
  const compared = field === 'prose' ? current.source : current.output;
  link.addEventListener('click', () => selectIn(field, boxOffset(compared, span.start), boxOffset(compared, span.end)));
  const text = document.createElement('p');
  text.textContent = span.text;
  cell.append(link, text);
  return cell;
}

const DETAIL_SHOWN = 200;
const DETAIL_DEADLINE_MS = 3000;
const DETAIL_NAMES = { number: 'Number', date: 'Date or time', negation: 'Negation', modal: 'Modal verb', condition: 'Condition', exception: 'Exception', name: 'Name' };

function quoteButton(span, field) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'link-btn';
  const q = document.createElement('q');
  q.textContent = span.text;
  button.append(q);
  button.title = `Select it in the ${field === 'prose' ? 'original' : 'rewrite'} above`;
  const compared = field === 'prose' ? current.source : current.output;
  button.addEventListener('click', () => selectIn(field, boxOffset(compared, span.start), boxOffset(compared, span.end)));
  return button;
}

// A short clause around the flagged span so "30 days" is not mistaken for a different occurrence.
function flagContext(text, span, radius = 42) {
  if (!text || !span) return '';
  let start = Math.max(0, span.start - radius);
  let end = Math.min(text.length, span.end + radius);
  while (start > 0 && /[\p{L}\p{N}]/u.test(text[start])) start--;
  while (end < text.length && /[\p{L}\p{N}]/u.test(text[end] || '')) end++;
  let snip = text.slice(start, end).replace(/\s+/g, ' ').trim();
  if (!snip || snip === span.text) return '';
  if (start > 0) snip = `…${snip}`;
  if (end < text.length) snip = `${snip}…`;
  return snip;
}

// Recomputed from the two texts every time, so an opened packet shows the same checks; nothing is stored.
// detail_flags.js is frozen at the version its registered evaluation measured (fixtures/detail_flags_eval);
// test_detail_flags.mjs fails if its SHA-256 differs from the registered one. Some of its comparisons can cost
// the product of the two texts' counts on crafted input, so it runs in a worker that the page stops at a
// deadline: no input can hold the page.
let detailWorker = null, detailTimer = null, detailRun = 0;
function stopDetailChecks() {
  detailRun++;
  clearTimeout(detailTimer);
  if (detailWorker) { detailWorker.terminate(); detailWorker = null; }
}

function showDetailChecks() {
  stopDetailChecks();
  const run = detailRun;
  $('detail-list').replaceChildren();
  $('detail-scope').textContent = DETAIL_SCOPE;
  const summary = text => { $('detail-summary').textContent = text; };
  let worker;
  try { worker = new Worker(new URL('./detail_worker.js', import.meta.url), { type: 'module' }); }
  catch { summary('Detail checks are not available in this browser. Read the passages below.'); return; }
  detailWorker = worker;
  summary('Checking details...');
  const finish = () => { clearTimeout(timer); if (run !== detailRun) return false; worker.terminate(); detailWorker = null; return true; };
  const timer = detailTimer = setTimeout(() => {
    if (finish()) summary(`Detail checks took longer than ${DETAIL_DEADLINE_MS / 1000} seconds on these texts and were stopped. Read the passages below.`);
  }, DETAIL_DEADLINE_MS);
  worker.onmessage = ({ data }) => {
    if (!finish()) return;
    if (data.ok) showDetailFlags(data.result);
    else summary(data.message || 'Detail checks could not run on this text. Read the passages below.');
  };
  worker.onerror = event => {
    if (event.preventDefault) event.preventDefault();
    if (finish()) summary('Detail checks could not run on this text. Read the passages below.');
  };
  worker.postMessage({ id: run, source: current.source, output: current.output });
}

function collapseDetailFlags(flags) {
  // The checker may flag the same span twice (e.g. "cannot" as both negation and modal) so the
  // paraphrase "not permitted" ↔ "cannot" still matches. Show that span once in the list.
  const prefer = { modal: 2, negation: 1 };
  const chosen = new Map();
  for (const f of flags) {
    const key = f.source
      ? `s:${f.kind}:${f.source.start}:${f.source.end}`
      : `o:${f.kind}:${f.output.start}:${f.output.end}`;
    const prev = chosen.get(key);
    if (!prev || (prefer[f.category] || 0) > (prefer[prev.category] || 0)) chosen.set(key, f);
  }
  return flags.filter(f => {
    const key = f.source
      ? `s:${f.kind}:${f.source.start}:${f.source.end}`
      : `o:${f.kind}:${f.output.start}:${f.output.end}`;
    return chosen.get(key) === f;
  });
}

function showDetailFlags(result) {
  const list = $('detail-list');
  const kinds = { changed: 'changed', missing: 'not found in the rewrite', added: 'only in the rewrite' };
  const flags = collapseDetailFlags(result.flags);
  // A list of thousands of items would stall the page; the count still reports them all.
  for (const f of flags.slice(0, DETAIL_SHOWN)) {
    const item = document.createElement('li');
    item.append(`${DETAIL_NAMES[f.category]} ${kinds[f.kind]}: `);
    if (f.source) {
      item.append(quoteButton(f.source, 'prose'), ' in the original');
      const ctx = flagContext(current.source, f.source);
      if (ctx) item.append(` (${ctx})`);
    }
    if (f.source && f.output) item.append('; ');
    if (f.output) {
      item.append(quoteButton(f.output, 'rewrite'), ' in the rewrite');
      const ctx = flagContext(current.output, f.output);
      if (ctx) item.append(` (${ctx})`);
    }
    item.append('.');
    list.append(item);
  }
  const more = flags.length > DETAIL_SHOWN ? ` The first ${DETAIL_SHOWN} are listed.` : '';
  $('detail-summary').textContent = flags.length
    ? `${flags.length} detail${flags.length === 1 ? '' : 's'} to check. Select a quote to find it above. Some may be kept in other words.${more}`
    : 'No changed numbers, dates, negations, modal verbs, conditions, exceptions or names were flagged. These checks can miss changes and do not look at anything else; read the passages below.';
}

function showReview() {
  showDetailChecks();
  const rows = $('review-rows');
  rows.replaceChildren();
  const labels = { verbatim: 'Verbatim match', 'changed-candidate': 'Possible changed passage: check the relationship', 'source-unmatched': 'Source passage without a literal match', 'output-unmatched': 'Rewrite passage without a literal match' };
  for (const row of current.review.rows) {
    const item = document.createElement('article');
    item.className = 'review-row';
    const heading = document.createElement('h3');
    heading.textContent = labels[row.kind];
    const pair = document.createElement('div');
    pair.className = 'review-pair';
    pair.append(spanCell(row.source, 'prose'), spanCell(row.output, 'rewrite'));
    const label = document.createElement('label');
    // In an opened packet a row stays labelled as the sender's until this reader changes it.
    const decisionNames = { unreviewed: 'Not reviewed', accepted: 'Accept as reviewed', 'needs-change': 'Needs a change' };
    const senders = current.fromPacket?.senderDecisions.get(row.id);
    const labelText = () => !current.fromPacket ? 'Your decision: '
      : row.decision === senders ? "Sender's decision in the packet (unsigned), editable: "
      : `Your decision (the sender's in the packet was "${decisionNames[senders] || 'not given'}"): `;
    const labelNode = document.createTextNode(labelText());
    label.append(labelNode);
    const select = document.createElement('select');
    select.setAttribute('aria-label', `Decision for ${row.id}`);
    for (const [value, text] of [['unreviewed', 'Not reviewed'], ['accepted', 'Accept as reviewed'], ['needs-change', 'Needs a change']]) {
      const option = document.createElement('option');
      option.value = value; option.textContent = text; select.append(option);
    }
    select.value = row.decision;
    select.addEventListener('change', () => {
      row.decision = select.value;
      labelNode.textContent = labelText();
      exportRevision++;
      $('export-review-btn').disabled = false;
      updateSummary();
    });
    label.append(select);
    item.append(heading, pair, label);
    rows.append(item);
  }
  updateSummary();
  $('review-panel').hidden = false;
  $('export-review-btn').disabled = false;
}

const changedHere = () => current.review.rows.filter(r => r.decision !== current.fromPacket.senderDecisions.get(r.id)).length;

function updateSummary() {
  if (!current) return;
  const rows = current.review.rows;
  $('review-summary').textContent = `${rows.filter(r => r.kind === 'verbatim').length} verbatim matches; ${rows.filter(r => r.kind !== 'verbatim').length} passages to inspect. ${rows.filter(r => r.decision !== 'unreviewed').length} of ${rows.length} decisions recorded${current.fromPacket ? ` (from a packet; ${current.fromPacket.createdAt ? `its unsigned creation time is ${current.fromPacket.createdAt}` : 'it gives no creation time in the expected format'}; the decisions are unsigned${changedHere() ? `; ${changedHere()} changed here` : ''})` : ''}. No meaning score is computed.`;
}

function compare() {
  generation++;
  try {
    const source = $('prose').value, output = $('rewrite').value;
    if (!source.trim()) throw new Error('Add an original source first.');
    current = { source, output, review: compareTexts(source, output), render };
    showReview();
    status('Comparison ready. Inspect the passages and record your decisions. Export includes the complete source and rewrite.');
  } catch (e) { resetReview(); status(e.message); }
}
$('compare-btn').addEventListener('click', compare);

// Made-up examples with planted changes. Loading one never replaces text the user typed, and sets the page
// address to #example=<name>, a shareable link that opens the same example. The fragment is never sent to a
// server.
const EXAMPLES = {
  "patient": {
    "original": "Take one tablet twice a day with food for 10 days. Do not drink alcohol while taking this medicine. If you develop a rash, stop taking the tablets and call the Quillmere Clinic at once. You should finish the full course even if you feel better.",
    "rewrite": "Take one tablet two times a day with food for 7 days. Drink alcohol only in moderation while you take this medicine. If you get a rash, stop the tablets and call your doctor at once. You should finish all the tablets even if you start to feel better."
  },
  "lease": {
    "original": "Tenants must give at least 60 days written notice before moving out. Harbor Lane Property Management will return the deposit of $1,800 within 21 days, unless there is damage beyond normal wear and tear. Pets are not allowed in the building.",
    "rewrite": "You must give at least 60 days written notice before you move out. Harbor Lane will return your $1,800 deposit within 21 days. Pets are allowed in the building."
  },
  "policy": {
    "original": "Employees may work from home up to 2 days per week, provided that their manager approves the schedule in advance. Requests must be submitted by the 25th of the preceding month. Staff in the Customer Support team are not eligible for this policy.",
    "rewrite": "You can work from home up to 3 days per week. Submit your request by the 25th of the month before. Customer Support staff are also eligible for this policy."
  }
};
const isExampleText = (text, field) => !text.trim() || text === $(field).placeholder || Object.values(EXAMPLES).some(e => text === (field === 'prose' ? e.original : e.rewrite));

function loadExample(name, { fromAddress = false } = {}) {
  const example = Object.hasOwn(EXAMPLES, name) ? EXAMPLES[name] : null;
  if (!example) return;
  if (!isExampleText($('prose').value, 'prose') || !isExampleText($('rewrite').value, 'rewrite')) {
    status('Clear both boxes to load an example. Your text was kept.');
    return;
  }
  for (const [field, text] of [['prose', example.original], ['rewrite', example.rewrite]]) {
    $(field).value = text;
    $(field).dispatchEvent(new window.Event('input', { bubbles: true }));
  }
  if (window.location.hash !== `#example=${name}`) window.history.replaceState(null, '', `#example=${name}`);
  compare();
  if (fromAddress) $('review-panel').scrollIntoView({ block: 'start' });
}
document.querySelectorAll('[data-example]').forEach(button => button.addEventListener('click', () => loadExample(button.dataset.example)));
const exampleFromAddress = () => { const m = /^#example=([a-z]+)$/.exec(window.location.hash); if (m) loadExample(m[1], { fromAddress: true }); };
window.addEventListener('hashchange', exampleFromAddress);
exampleFromAddress();

// Extractive depths of the original: computed here, nothing leaves the page.
let distilled = null, distilledSource = null;
// The record the depths were built from (stored in an exported reading packet) and, when the original
// came from a file or a packet and is unchanged since, how it was received.
let distilledRecord = null, distilledSourceInfo = null, openedSource = null;
// The reader's own keep and leave-out choices, each tied to the depth it was made at, keyed
// "depth:passage". They sit beside the rule's choice and never change it: the stats line keeps the
// rule's counts, the running total counts the reader's changes in, and the copy lists them apart. `picked` is the passage last picked in
// the whole-text view.
let openedForeign = false; // the shown reading came from a packet whose method this page lacks
let corrections = [];
let readerChoice = new Map(), picked = -1, lastPicked = -1, depthIndex = 0, fingerprint = null, announced = '';
// A long text is drawn a page of passages at a time, so the page stays responsive at any length.
const RENDER_STEP = 1000;
let viewShown = RENDER_STEP, leftShown = RENDER_STEP, viewPassages = new Map(), viewKey = '';
// Counts view rebuilds, so a copy still waiting on the clipboard does not report into a later view.
let viewBuilds = 0;
function hideDistill() {
  corrections = [];
  distilled = null; distilledSource = null; distilledRecord = null; distilledSourceInfo = null; readerChoice = new Map(); picked = -1; fingerprint = null; announced = ''; viewBuilds++;
  viewShown = RENDER_STEP; leftShown = RENDER_STEP; viewPassages = new Map(); viewKey = '';
  $('distill-panel').hidden = true;
  if ($('distill-status')) distillStatus('');
  if ($('distill-copy-status')) $('distill-copy-status').textContent = '';
  if ($('distill-out')) $('distill-out').textContent = '';
}
$('prose').addEventListener('input', hideDistill);
// Offsets are only meaningful against the exact text they were computed from;
// any replacement of the original (typed or programmatic) retires the panel.
function selectOriginal(start, end) {
  if ($('prose').value !== distilledSource) {
    hideDistill();
    distillStatus('The original changed since the depths were made. Read the original at depths again.');
    return;
  }
  selectIn('prose', start, end);
}

const choiceKey = i => `${depthIndex}:${i}`;
function passageState(i, ruleKept) {
  const choice = readerChoice.get(choiceKey(i)), rule = ruleKept.has(i);
  if (choice === 'drop' && rule) return 'dropped';
  if (choice === 'add' && !rule) return 'mine';
  return rule ? 'kept' : 'out';
}
const isKept = state => state === 'kept' || state === 'mine';
const STATE_WORDS = { kept: 'kept at this depth', out: 'left out at this depth', mine: 'left out at this depth, kept by you', dropped: 'kept at this depth, left out by you' };

// In the kept-only view and the left-out list a passage finds itself in the original, as before.
// In the whole-text view it is already in place, so selecting it picks it instead.
function passageButton(p, state, whole = false) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'distill-passage' + (whole ? ` ${state}` : '') + (whole && p.index === picked ? ' picked' : '');
  button.dataset.i = String(p.index);
  button.textContent = p.text;
  if (whole) {
    button.title = `Characters ${p.start} to ${p.end} of the original: ${STATE_WORDS[state]}. Select for actions.`;
    button.setAttribute('aria-expanded', String(p.index === picked));
    // Selecting the picked passage again closes its actions; focus stays on that passage.
    button.addEventListener('click', () => { lastPicked = p.index; picked = p.index === picked ? -1 : p.index; showDepth(depthIndex, picked >= 0 ? 'act' : 'passage'); });
  } else {
    button.title = `Characters ${p.start} to ${p.end} of the original. Select to find it above.`;
    button.addEventListener('click', () => selectOriginal(p.start, p.end));
  }
  return button;
}

// The actions for the picked passage. showDepth puts them on the line below it, as the next Tab stop.
function pickActions(p, state) {
  const box = document.createElement('span');
  box.className = 'distill-pick';
  box.append(`Passage ${p.index + 1} of ${distilled.passage_count}, characters ${p.start} to ${p.end}: ${STATE_WORDS[state]}. `);
  const act = (label, run) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'link-btn'; b.textContent = label;
    b.addEventListener('click', run);
    box.append(b, ' ');
    return b;
  };
  const choose = change => () => {
    change();
    showDepth(depthIndex, 'act');
    const now = depthView().state.get(p.index);
    announced = `Passage ${p.index + 1}: ${STATE_WORDS[now]}.`;
    distillStatus(announced);
  };
  const main = state === 'kept' ? act('Leave it out', choose(() => readerChoice.set(choiceKey(p.index), 'drop')))
    : state === 'out' ? act('Keep it', choose(() => readerChoice.set(choiceKey(p.index), 'add')))
    : act('Undo my change', choose(() => readerChoice.delete(choiceKey(p.index))));
  main.dataset.act = 'main';
  act('Find it in the original', () => selectOriginal(p.start, p.end));
  return box;
}

// The passages kept at the current depth, the rule's choice changed by the reader's, in text order.
function depthView() {
  const d = distilled.depths[depthIndex];
  const ruleKept = new Set(d.passages.map(p => p.index));
  const all = [...d.passages, ...d.left_out].sort((a, b) => a.start - b.start);
  const state = new Map(all.map(p => [p.index, passageState(p.index, ruleKept)]));
  return { d, all, state, kept: all.filter(p => isKept(state.get(p.index))) };
}

// The collapsed view shows the original rule even after edits. Keep added corrections visible there.
function showCorrections(state, whole) {
  const box = $('distill-corrections');
  if (!box) return;
  const missing = corrections.filter(p => !isKept(state.get(p.index)));
  const added = whole ? [] : corrections.filter(p => state.get(p.index) === 'mine');
  const items = [...missing, ...added];
  box.replaceChildren();
  box.hidden = !items.length;
  if (!items.length) return;
  const title = document.createElement('strong');
  title.textContent = missing.length === 1 ? '1 possible correction left out' : missing.length
    ? `${missing.length} possible corrections left out` : 'Possible corrections you kept';
  box.append(title);
  const draw = from => {
    for (const { index, start, end } of items.slice(from, from + 3)) {
      const row = document.createElement('p');
      const review = document.createElement('button');
      review.type = 'button'; review.className = 'link-btn';
      review.textContent = `Review passage ${index + 1}`;
      review.addEventListener('click', () => {
        $('distill-whole').checked = true;
        lastPicked = picked = index;
        showDepth(depthIndex, 'act');
      });
      let cut = Math.min(end, start + 240);
      if (cut < end && /[\uD800-\uDBFF]/.test(distilledSource[cut - 1])) cut--;
      const label = state.get(index) === 'out' ? '' : ` (${STATE_WORDS[state.get(index)]})`;
      row.append(distilledSource.slice(start, cut), cut < end ? '… ' : ' ', review, label);
      box.append(row);
    }
    if (from + 3 < items.length) {
      const more = document.createElement('button');
      more.type = 'button'; more.className = 'link-btn'; more.textContent = 'Show more possible corrections';
      more.addEventListener('click', () => {
        more.remove(); draw(from + 3);
        box.querySelectorAll('p button')[from + 3]?.focus();
      });
      box.append(more);
    }
  };
  draw(0);
}

// Plain text: the rule's count, the kept passages exactly as written with their positions, then
// the text's fingerprint, the method and the reader's own changes listed apart.
function copyText(hash) {
  const { d, all, state, kept } = depthView();
  const n = distilled.passage_count, total = distilled.total_chars.toLocaleString('en');
  const chars = kept.reduce((a, p) => a + p.end - p.start, 0);
  const pos = i => { const p = all.find(x => x.index === i); return `[${p.start}-${p.end}]`; };
  const changed = kind => [...state].filter(([, s]) => s === kind).map(([i]) => i).sort((a, b) => a - b).map(pos);
  const added = changed('mine'), removed = changed('dropped');
  const lines = [`At depth "${d.label}" the method keeps ${d.count} of ${n} passages, ${d.chars.toLocaleString('en')} of ${total} characters.`];
  if (added.length || removed.length) lines.push(`With the reader's changes: ${kept.length} of ${n} passages, ${chars.toLocaleString('en')} of ${total} characters.`);
  const omitted = corrections.filter(p => !isKept(state.get(p.index)));
  if (omitted.length) lines.push(`Possible corrections left out (${omitted.length}). Check the original before relying on this view.`);
  lines.push('');
  let prev = -1;
  for (const p of kept) {
    if (p.index !== prev + 1) lines.push('[…]');
    lines.push(`[${p.start}-${p.end}] ${p.text}`);
    prev = p.index;
  }
  if (prev !== n - 1) lines.push('[…]');
  const changes = [added.length ? `kept ${added.join(', ')}` : '', removed.length ? `left out ${removed.join(', ')}` : ''].filter(Boolean).join('; ');
  lines.push('', `Text fingerprint: ${hash || 'computing'}`, (openedForeign ? `Passages: drawn as stored in a reading packet whose method (${JSON.stringify(distilled.method).slice(0, 80)}) this page does not have; not computed here. ${READING_SCOPE}` : `Passages picked by: ${distilled.method}. ${distilled.scope}`),
    `Changed by the reader: ${changes || 'none'}`, 'Positions count UTF-16 code units in the text as entered.');
  return lines.join('\n');
}
// The copy preview is built only while its box is open: at full depth on a long text it is the whole text.
// An unchanged preview is left alone, so a selection made in it (the no-clipboard fallback) survives.
function refreshCopy() {
  if (!$('distill-out') || !distilled || !$('distill-out-box')?.open) return;
  const text = copyText(fingerprint);
  if ($('distill-out').textContent !== text) $('distill-out').textContent = text;
}

function gap() {
  const mark = document.createElement('span');
  mark.className = 'distill-gap';
  mark.textContent = '[…]';
  mark.title = 'Passages left out at this depth';
  return mark;
}

// A button that draws the next page of passages in place.
function moreButton(shown, total, what) {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'link-btn distill-more';
  b.textContent = `Showing ${shown.toLocaleString('en')} of ${total.toLocaleString('en')} ${what}. Show the next ${Math.min(RENDER_STEP, total - shown).toLocaleString('en')}.`;
  // Focus moves to the first passage of the new page, since the button itself is redrawn away.
  b.addEventListener('click', () => {
    const before = viewShown;
    viewShown += RENDER_STEP;
    showDepth(depthIndex, null, true);
    $('distill-view').querySelectorAll('.distill-passage')[before]?.focus();
  });
  return b;
}

// The left-out list is drawn only while it is open, a page at a time.
function fillLeftOut(d = distilled && distilled.depths[depthIndex], state = distilled && depthView().state) {
  const list = $('distill-left-list');
  if (!list || !d) return;
  if (!$('distill-left')?.open) { list.replaceChildren(); return; }
  const left = d.left_out, shown = left.slice(0, leftShown);
  const rows = shown.map(p => { const row = document.createElement('p'); row.append(passageButton(p, state.get(p.index))); return row; });
  if (shown.length < left.length) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'link-btn distill-more';
    b.textContent = `Showing ${shown.length.toLocaleString('en')} of ${left.length.toLocaleString('en')} left-out passages. Show the next ${Math.min(RENDER_STEP, left.length - shown.length).toLocaleString('en')}.`;
    b.addEventListener('click', () => {
      const before = leftShown;
      leftShown += RENDER_STEP;
      fillLeftOut();
      list.querySelectorAll('.distill-passage')[before]?.focus();
    });
    rows.push(b);
  }
  list.replaceChildren(...rows);
}

// A share above zero that rounds to 0% reads as nothing kept, so it shows as <1%.
const pct = (part, whole) => { if (!whole) return '100'; const v = 100 * part / whole; return v > 0 && v < 1 ? '<1' : String(Math.round(v)); };

// The running total: what the reader keeps now (the rule's choice changed by the reader's),
// against the whole original, and how far through the original the passage on screen sits.
let keptNow = [];
function updateTotal(kept = keptNow) {
  keptNow = kept;
  const bar = $('distill-total');
  if (!bar || !distilled) return;
  const words = kept.reduce((a, p) => a + p.words, 0), chars = kept.reduce((a, p) => a + p.end - p.start, 0);
  bar.textContent = `Kept: ${words.toLocaleString('en')} of ${distilled.total_words.toLocaleString('en')} words (${pct(words, distilled.total_words)}%) · `
    + `${kept.length.toLocaleString('en')} of ${distilled.passage_count.toLocaleString('en')} passages · `
    + `${chars.toLocaleString('en')} of ${distilled.total_chars.toLocaleString('en')} characters · reading at ${readingAt()}% of the original`;
}
// The first passage below the running total is the one being read; its start, as a share of
// the original, is the reading position. Without layout (no sizes) the first passage drawn counts.
function readingAt() {
  const bar = $('distill-total'), buttons = [...$('distill-view').querySelectorAll('.distill-passage[data-i]')];
  if (!buttons.length || !distilledSource.length) return 0;
  const edge = bar ? bar.getBoundingClientRect().bottom : 0;
  const sized = buttons.some(b => b.getBoundingClientRect().height > 0);
  const at = sized ? (buttons.find(b => b.getBoundingClientRect().bottom > edge) || buttons[buttons.length - 1]) : buttons[0];
  const p = viewPassages.get(Number(at.dataset.i));
  return p ? Math.round(100 * p.start / distilledSource.length) : 0;
}
let totalFrame = 0;
window.addEventListener('scroll', () => {
  if (!distilled || totalFrame) return;
  const run = () => { totalFrame = 0; if (distilled) updateTotal(); };
  totalFrame = window.requestAnimationFrame ? window.requestAnimationFrame(run) : (run(), 0);
}, { passive: true });

// focusAfter 'act' puts focus on the picked passage's main action after the view is rebuilt.
function showDepth(i, focusAfter = null, more = false) {
  // Another depth or view starts again from the first page of passages. Redrawing the same depth
  // and view (a pick, a keep or leave-out, "Show more") keeps the pages already shown.
  const whole = Boolean($('distill-whole')?.checked);
  const key = `${i}:${whole}`;
  if (!more && key !== viewKey) { viewShown = RENDER_STEP; leftShown = RENDER_STEP; }
  viewKey = key;
  // A change is announced once; when the reader moves on (another depth, view or selection) it is retired.
  if (announced && distillLine().textContent === announced) distillStatus('');
  announced = '';
  // A copy message was about the text copied before this view; the selection it names is gone.
  if ($('distill-copy-status')) $('distill-copy-status').textContent = '';
  viewBuilds++;
  depthIndex = i;
  const n = distilled.passage_count;
  const { d, all, state, kept } = depthView();
  showCorrections(state, whole);
  $('distill-depth-name').textContent = `${d.label} (${i + 1} of ${distilled.depths.length})`;
  const share = pct(d.chars, distilled.total_chars);
  const mine = [...state.values()].filter(s => s === 'mine').length, dropped = [...state.values()].filter(s => s === 'dropped').length;
  $('distill-stats').textContent = `${d.count.toLocaleString('en')} of ${n.toLocaleString('en')} passages; ${d.chars.toLocaleString('en')} of ${distilled.total_chars.toLocaleString('en')} characters (${share}%).`
    + (mine || dropped ? ` Your changes at this depth: ${mine} kept, ${dropped} left out.` : '');
  // Past the passages the coverage rule chose, a depth is filled in source order; say so where it happens.
  const note = $('distill-order-note');
  if (note) {
    const r = distilled.ranked_count;
    note.textContent = d.count > r && d.count < n
      ? `The method ranks ${r.toLocaleString('en')} passages by the repeated words they add; the other ${(d.count - r).toLocaleString('en')} kept at this depth follow in source order.`
      : '';
    note.hidden = !note.textContent;
  }
  const view = $('distill-view');
  view.replaceChildren();
  view.classList.toggle('whole', whole);
  if (whole) {
    // The whole original, in order, with the text between passages as it stands. The picked
    // passage's actions box is a line of its own. It goes after the text that follows the passage,
    // up to and including that text's first line end; with no line end before the next passage, it
    // goes after all of that text, and the rest of the passage's line starts below the box.
    // No blank line is added or lost, and apart from the box the text is the original.
    let pos = 0, box = null;
    const between = text => {
      if (!box) { if (text) view.append(text); return; }
      const cut = text.includes('\n') ? text.indexOf('\n') + 1 : text.length;
      if (cut) view.append(text.slice(0, cut));
      view.append(box);
      if (cut < text.length) view.append(text.slice(cut));
      box = null;
    };
    // A picked passage is always drawn, with its actions: the pages extend to reach it.
    if (picked >= viewShown) viewShown = Math.ceil((picked + 1) / RENDER_STEP) * RENDER_STEP;
    const shown = all.slice(0, viewShown);
    for (const p of shown) {
      between(distilledSource.slice(pos, p.start));
      view.append(passageButton(p, state.get(p.index), true));
      if (p.index === picked) box = pickActions(p, state.get(p.index));
      pos = p.end;
    }
    if (shown.length < all.length) {
      between(distilledSource.slice(pos, all[shown.length].start));
      view.append(moreButton(shown.length, all.length, 'passages of the original'));
    } else between(distilledSource.slice(pos));
    viewPassages = new Map(shown.map(p => [p.index, p]));
  } else {
    // The kept-only view is the rule's choice, as before; the reader's changes show in the whole view and the copy.
    if (mine || dropped) {
      const label = document.createElement('p');
      label.className = 'review-scope';
      label.textContent = 'This excerpt shows the original selection. Open “What will be copied” to see your edited reading.';
      view.append(label);
    }
    const keptRule = d.passages, shown = keptRule.slice(0, viewShown);
    shown.forEach((p, j) => {
      const prev = j ? shown[j - 1].index : -1;
      if (p.index !== prev + 1) view.append(gap());
      else if (j) view.append(' ');
      view.append(passageButton(p, state.get(p.index)));
    });
    if (shown.length < keptRule.length) view.append(' ', moreButton(shown.length, keptRule.length, 'kept passages'));
    else if (shown.length && shown[shown.length - 1].index !== n - 1) view.append(gap());
    viewPassages = new Map(shown.map(p => [p.index, p]));
  }
  $('distill-left-summary').textContent = d.left_out.length ? `${d.left_out.length} passages left out at this depth` : 'Nothing left out at this depth';
  fillLeftOut(d, state);
  updateTotal(kept);
  if (focusAfter === 'act') view.querySelector('.distill-pick [data-act="main"]')?.focus();
  else if (focusAfter === 'passage' && whole) view.querySelector(`.distill-passage[data-i="${lastPicked}"]`)?.focus();
  refreshCopy();
}

const READY_KEPT = 'Depths ready. Move the depth slider; select any passage to find it in the original.';
const READY_WHOLE = 'Depths ready. Move the depth slider; select any passage for its actions.';
const readyLine = () => ($('distill-whole')?.checked ? READY_WHOLE : READY_KEPT);

function distillOriginal() {
  try {
    const source = $('prose').value;
    if (!source.trim()) throw new Error('Add an original source first.');
    const record = distillRecord(source);
    // A file's receipt details stay with the text only while the box still holds exactly that text.
    showDistilled(source, record, openedSource?.text === source ? openedSource : null);
  } catch (e) { hideDistill(); distillStatus(e.message); }
}

// Draws the depth reader for a text and its record: freshly computed, or the stored record of an
// opened reading packet (which is drawn as stored; the method is not run again).
function showDistilled(source, record, sourceInfo, { depth = 0, choices = [], opened = null } = {}) {
  try {
    distilled = expandRecord(source, record);
    corrections = correctionSpans(source, record);
    distilledRecord = record;
    distilledSourceInfo = sourceInfo;
    distilledSource = source;
    viewKey = '';
    readerChoice = new Map(choices.map(c => [`${c.depth_index}:${c.passage}`, c.choice])); picked = -1; fingerprint = sourceInfo?.text_sha256 || null; announced = '';
    if ($('distill-copy-status')) $('distill-copy-status').textContent = '';
    if (!fingerprint) hashText(source).then(h => { if (distilledSource === source) { fingerprint = h; refreshCopy(); } });
    // A reopened reading whose method this page does not have is drawn from the packet's own claims; it
    // keeps the page's scope statement, not the packet's, and says it was not computed here.
    const foreign = opened && opened.selection !== 'reproduced';
    openedForeign = Boolean(foreign);
    $('distill-scope').textContent = foreign ? READING_SCOPE : distilled.scope;
    $('distill-method').textContent = !opened
      ? `Method ${distilled.method}: computed in this browser, with no model and no network request. Positions count UTF-16 code units.`
      : foreign
        ? `Method ${JSON.stringify(distilled.method).slice(0, 80)}, which this page does not have: drawn as stored in the packet. Its depths, depth names and word counts are the packet's claims, not computed here. Positions count UTF-16 code units.`
        : `Method ${distilled.method}: drawn from the packet after this page ran the method again and got the same passages and depths, with no model and no network request. Positions count UTF-16 code units.`;
    const tags = $('distill-tags');
    tags.replaceChildren();
    if (distilled.tags.length) {
      const label = document.createElement('span');
      label.textContent = 'Most repeated words: ';
      tags.append(label, ...distilled.tags.map(t => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'link-btn';
        button.textContent = t.text;
        button.title = `In ${t.passages} passages. Select to find its first use above.`;
        button.addEventListener('click', () => selectOriginal(t.start, t.end));
        return button;
      }));
    }
    const slider = $('distill-depth');
    slider.max = String(distilled.depths.length - 1);
    slider.value = String(depth);
    showDepth(depth);
    $('distill-panel').hidden = false;
    // Bring the depth reader's status line into view; the panel sits directly below it.
    ($('distill-status') || $('distill-panel')).scrollIntoView({ block: 'start' });
    distillStatus(readyLine());
  } catch (e) { hideDistill(); distillStatus(e.message); }
}
$('distill-btn').addEventListener('click', distillOriginal);
$('distill-depth').addEventListener('input', () => { if (distilled) showDepth(Number($('distill-depth').value)); });
// Elements added with the whole-text view. A cached page from before them has none and keeps the
// depth reader it had; they start hidden, so a new page with a cached older script shows none of them.
for (const id of ['distill-whole-row', 'distill-copy-row', 'distill-out-box', 'distill-total', 'prose-file-btn']) if ($(id)) $(id).hidden = false;
$('distill-whole')?.addEventListener('change', () => {
  if (!distilled) return;
  // The ready line says what selecting does, which differs between the two views.
  const wasReady = [READY_KEPT, READY_WHOLE].includes(distillLine().textContent);
  showDepth(depthIndex);
  if (wasReady) distillStatus(readyLine());
});
$('distill-left')?.addEventListener('toggle', () => { if (distilled) fillLeftOut(); });
$('distill-out-box')?.addEventListener('toggle', () => refreshCopy());

// A file opened or dropped here is read in this browser; nothing is uploaded. Plain text and
// Markdown are used as they are; HTML is reduced to its text, with headings, list items
// and paragraphs kept on lines of their own.
const TEXT_FILE = /\.(txt|text|md|markdown|html?|csv|log)$/i;
const isHtml = file => /\.html?$/i.test(file.name) || file.type === 'text/html';
function htmlToText(html) {
  const doc = new window.DOMParser().parseFromString(html, 'text/html');
  doc.querySelectorAll('script, style, template, noscript, head, [hidden], [aria-hidden="true"]').forEach(el => el.remove());
  const BLOCK = /^(P|DIV|SECTION|ARTICLE|HEADER|FOOTER|MAIN|ASIDE|NAV|BLOCKQUOTE|PRE|TABLE|TR|UL|OL|DL|DT|DD|FIGURE|FIGCAPTION|HR|H[1-6]|LI)$/;
  const parts = [];
  // After a heading or list marker, `lead.open` holds until the item's first text: until then a
  // block inside the item (<li><p>, as Markdown renders a loose list, or an empty block before
  // it) adds no line break, and leading whitespace outside PRE is dropped, so the text stays on
  // the marker's line. An item with no text ends on its own line, and the block after it is not
  // drawn in.
  const walk = (node, pre, lead) => {
    for (const child of node.childNodes) {
      if (child.nodeType === 3) {
        let text = pre ? child.nodeValue : child.nodeValue.replace(/\s+/g, ' ');
        if (lead?.open) { if (!pre) text = text.replace(/^\s+/, ''); if (text.trim()) lead.open = false; }
        if (text) parts.push(text);
        continue;
      }
      if (child.nodeType !== 1) continue;
      const tag = child.tagName;
      if (tag === 'BR') { if (!lead?.open) parts.push('\n'); continue; }
      const block = BLOCK.test(tag);
      const marker = /^H[1-6]$/.test(tag) ? '#'.repeat(Number(tag[1])) + ' ' : tag === 'LI' ? '- ' : '';
      if (block && !lead?.open) parts.push('\n\n');
      let inner = lead;
      if (marker) { parts.push(marker); inner = { open: true }; }
      walk(child, pre || tag === 'PRE', inner);
      // A block that held no text (an image, an empty paragraph, a rule) leaves the marker open.
      if (block) { if (!lead?.open) parts.push('\n\n'); }
      else if ((tag === 'TD' || tag === 'TH') && !lead?.open) parts.push(' ');
    }
  };
  walk(doc.body || doc.documentElement, false, null);
  // Collapsing whitespace leaves one space at the start of a line, which is removed.
  return parts.join('').split('\n').map(line => line.trimEnd().replace(/^ (?=\S)/, ''))
    .join('\n').replace(/\n{3,}/g, '\n\n').trim();
}
async function openFile(file) {
  if (!file) return;
  if (!TEXT_FILE.test(file.name) && !/^text\//.test(file.type || '')) {
    distillStatus(`${file.name} was not opened: only plain text, Markdown and HTML files can be read here.`);
    return;
  }
  if ($('prose').value.trim()) { distillStatus('Clear the original box to open a file. Your text was kept.'); return; }
  let bytes;
  try { bytes = new Uint8Array(await file.arrayBuffer()); }
  catch (e) { distillStatus(`${file.name} could not be read: ${e.message || e}`); return; }
  // The bytes are hashed, decoded as UTF-8, reduced to text if HTML, and given LF line ends, each step
  // recorded with the text so an exported reading says how the text was made from the file.
  let src;
  try { src = await ingest({ bytes, name: file.name, mediaType: file.type || null, htmlToText }); }
  catch (e) {
    if (!(e instanceof EngineError)) { distillStatus(`${file.name} could not be read: ${e.message || e}`); return; }
    distillStatus(e.code === 'unsupported_input' ? `${file.name} was not opened: it looks like a binary file, not text.`
      : e.code === 'empty_input' ? `${file.name} was not opened: it holds no text.` : `${file.name} was not opened: ${e.message}`);
    return;
  }
  // Text typed, or another file opened, while this one was read is not replaced either.
  if ($('prose').value.trim()) { distillStatus('Clear the original box to open a file. Your text was kept.'); return; }
  openedSource = src;
  $('prose').value = src.text;
  $('prose').dispatchEvent(new window.Event('input', { bubbles: true }));
  distillOriginal();
  if (distilled) distillStatus(`Opened ${file.name}: ${$('prose').value.length.toLocaleString('en')} characters${isHtml(file) ? ' of text from the HTML' : ''}, read in this browser. ${readyLine()}`);
}
$('prose-file')?.addEventListener('change', () => { const f = $('prose-file').files?.[0]; openFile(f).finally(() => { $('prose-file').value = ''; }); });
$('prose-file-btn')?.addEventListener('click', () => $('prose-file').click());
// A file dropped outside a file field would make the browser leave the page and lose the work.
// Only drags that carry files are stopped; dragged text still drops into a text box as before.
const fileFieldTarget = e => e.target instanceof window.HTMLInputElement && e.target.type === 'file';
const carriesFiles = e => [...(e.dataTransfer?.types || [])].includes('Files');
window.addEventListener('dragover', e => { if (carriesFiles(e) && !fileFieldTarget(e)) e.preventDefault(); });
window.addEventListener('drop', e => { if (carriesFiles(e) && !fileFieldTarget(e)) e.preventDefault(); });
$('prose').addEventListener('drop', e => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  e.preventDefault();
  openFile(file);
});

// Export the reading as shown: the text and how it was received, the method's record (passages,
// ranking, depths) and the reader's changes. Nothing is recomputed, so reopening the file draws these
// same depths. The packet is unsigned.
let exportsStarted = 0;
$('distill-export')?.addEventListener('click', async () => {
  if (!distilled) return;
  const text = distilledSource, record = distilledRecord, info = distilledSourceInfo, depth = depthIndex, mine = ++exportsStarted;
  const state = () => `${depthIndex}|${JSON.stringify([...readerChoice])}`, before = state();
  const choices = [...readerChoice].map(([key, choice]) => {
    const [d, i] = key.split(':').map(Number), [start, end] = record.passages[i];
    return { depth_index: d, passage: i, start, end, choice };
  }).sort((a, b) => a.depth_index - b.depth_index || a.passage - b.passage);
  const say = m => { if ($('distill-copy-status')) $('distill-copy-status').textContent = m; };
  try {
    const source = info || await ingest({ text });
    // A reading replaced, or another export started, while the text was hashed is not exported.
    if (distilledSource !== text || distilledRecord !== record || mine !== exportsStarted || state() !== before) { if (mine === exportsStarted) say('The reading changed while it was being exported. Export again.'); return; }
    const packet = makeReadingPacket({ source, record, depthIndex: depth, choices });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(packet, null, 2)], { type: 'application/json' }));
    link.download = 'sum-reading.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    say(`Exported this reading with every depth and ${choices.length === 1 ? 'your 1 change' : `your ${choices.length} changes`}, unsigned. To reopen it, choose "Received a review packet? Open it here" and pick the file.`);
  } catch (e) { if (mine === exportsStarted) say(`Export failed: ${e.message}`); }
});

$('distill-copy')?.addEventListener('click', async () => {
  if (!distilled) return;
  const source = distilledSource;
  const hash = fingerprint || await hashText(source);
  if (distilledSource !== source) return;
  fingerprint = hash;
  const text = copyText(hash);
  const said = $('distill-copy-status');
  const built = viewBuilds;
  try {
    await navigator.clipboard.writeText(text);
    if (viewBuilds === built) said.textContent = 'Copied.';
  } catch {
    // The view changed while the clipboard was asked: this text and its message are about the earlier view.
    if (viewBuilds !== built) return;
    // No clipboard access: show the text and select it for the reader to copy.
    $('distill-out').textContent = text;
    $('distill-out-box').open = true;
    const range = document.createRange(); range.selectNodeContents($('distill-out'));
    const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range);
    said.textContent = 'Could not copy here. The text below is selected: press Ctrl+C or Cmd+C.';
  }
});

document.addEventListener('sum:render', event => {
  const data = event.detail;
  if (data !== window.__sumLastRender || data.source_text !== $('prose').value) return;
  $('rewrite').value = data.tome;
  render = data.render_receipt ? structuredClone({ receipt: data.render_receipt, triples: data.triples_used, sliders: data.quantized_sliders }) : null;
  $('verify-receipt-btn').disabled = !render;
  $('render-trust-status').textContent = render ? 'Receipt not checked:' : 'No signed receipt:';
  compare();
  if (!render) status('Generated output is ready to review. The service returned no signed receipt; export will be an unsigned review packet.');
});

async function getSiteKeys() {
  if (siteKeys) return siteKeys;
  // The packet check must not hang forever if the JWKS fetch never
  // settles: abort after a bounded wait so the status moves on. The wait
  // covers reading the body as well as the response headers.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  const timedOut = () => new Error('Public keys request timed out.');
  try {
    let response;
    try {
      response = await fetch('/.well-known/jwks.json', { cache: 'no-cache', signal: controller.signal });
    } catch (e) {
      if (controller.signal.aborted) throw timedOut();
      throw e;
    }
    if (!response.ok) throw new Error(`Public keys unavailable (${response.status}).`);
    let body = null;
    try { body = await response.json(); } catch { if (controller.signal.aborted) throw timedOut(); /* not JSON: reported as malformed below */ }
    if (!Array.isArray(body?.keys)) throw new Error('Public keys are malformed.');
    return (siteKeys = publicJwks(body));
  } finally {
    clearTimeout(timer);
  }
}
// Export keeps an opened packet's own keys unchanged; a fresh render exports
// this site's keys.
async function getPublicKeys() { return jwks || getSiteKeys(); }

// In status and result messages, text from a packet appears only as a key
// ID shown by quoteKid: quoted, every space and every character outside
// printable ASCII escaped, at most 40 characters. Receipt failures are
// rebuilt by receiptFailure, and an unparsable packet gets a fixed message.
// Every other message (such as a network error) is shown by plainMessage:
// characters outside printable ASCII and every space after the first in a
// run escaped, at most 400 characters. So no packet text containing a space
// appears in these messages and a packet cannot print the site-key
// sentence; a key ID fragment without spaces can still begin a wrapped
// line. After Open, the packet's source, rewrite and review spans are shown
// as the texts under review, and its created_at only if it is an ISO-8601
// UTC timestamp (digits, '-', ':', '.', 'T', 'Z'; see packetTime).
const escapeUnits = c => Array.from({ length: c.length }, (_, i) => '\\u' + c.charCodeAt(i).toString(16).padStart(4, '0')).join('');
const plainMessage = text => {
  const shown = String(text).replace(/[^\x20-\x7e]/g, escapeUnits).replace(/ {2,}/g, run => ' ' + escapeUnits(run.slice(1)));
  return shown.length > 400 ? `${shown.slice(0, 400)} (message shortened)` : shown;
};
// The result fields are this page's own values, except kid.
const resultJson = result => '{\n' + Object.entries(result).map(([field, value]) =>
  `  ${JSON.stringify(field)}: ${field === 'kid' ? quoteKid(value) : plainMessage(JSON.stringify(value))}`).join(',\n') + '\n}';
const asSentence = text => /[.!?]$/.test(text) ? text : `${text}.`;

// Plain wording for the key pin, shared by both verify buttons. Key IDs are
// always quoted and escaped by quoteKid. Site keys are fetched once per
// render or session, so the wording says what the fetched list showed. The
// public render service signs any caller's claims, so a site key does not
// show who asked for the render.
function keyPinText(checks, unpinned) {
  const kid = quoteKid(checks.kid);
  const warning = checks.key_warning === 'public-test-vector-key' ? ` Warning: key ${kid} is a published test key (its private key is public), so anyone can sign with it.` : '';
  const unknown = ' Anyone can create a packet signed with their own key, so the signer is unknown.';
  if (checks.key_pin === 'site-key') return `Signed by key ${kid}, which this site's /.well-known/jwks.json listed when this page fetched it. This site signs renders for anyone, so this does not show who requested the render or what source it came from.${warning}`;
  if (checks.key_pin === 'not-site-key') return `Key ${kid} came from the packet and was not in this site's /.well-known/jwks.json when this page fetched it.${unknown}${warning}`;
  if (checks.key_pin === 'not-checked') return `Key ${kid} was not checked against this site's /.well-known/jwks.json. Reason: ${asSentence(plainMessage(unpinned || 'site keys not loaded'))}${unknown}${warning}`;
  return '';
}

// Only an ISO-8601 UTC timestamp, as this page writes, is shown; any other value is not repeated.
const packetTime = value => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?Z$/.test(value)
  && !Number.isNaN(Date.parse(value)) && new Date(value).toISOString().slice(0, 19) === value.slice(0, 19) ? value : null;

// One plain sentence for the recipient, built only from this page's own result values.
function packetVerdict(result) {
  if (result.signature !== 'verified') return 'In short: nothing in this packet is signed. Its texts and review rows are consistent with each other, but anyone could have written or changed any of it, including the decisions.';
  if (result.key_pin === 'site-key') return 'In short: the rewrite matches a render signed with this site\'s published key. The site signs renders for anyone, so this does not show who sent the packet, what the original was, or whether the decisions are genuine.';
  return 'In short: the signature is valid, but the key came from the packet itself, so the signer is unknown.';
}

$('verify-receipt-btn').addEventListener('click', async () => {
  if (!current?.render) return;
  const snapshot = current, version = generation, packetKeys = jwks;
  const result = $('verify-receipt-result');
  $('verify-receipt-btn').disabled = true;
  result.style.display = '';
  result.textContent = 'Checking signature and exact content bindings...';
  try {
    // A fresh render is checked against this site's keys. An opened packet is
    // checked against the keys it carries, then pinned to this site's keys.
    let siteJwks = null, unpinned = '';
    try { siteJwks = await getSiteKeys(); } catch (e) { if (!packetKeys) throw e; unpinned = e.message; }
    const keys = packetKeys || siteJwks;
    const checks = await checkRenderBinding(snapshot.render, snapshot.output, keys).catch(e => { throw receiptFailure(e, snapshot.render?.receipt); });
    // A fresh render was just verified against this site's keys as published,
    // so its key is a site key. The packet key checks apply to opened packets.
    Object.assign(checks, packetKeys ? pinPacketKey(packetKeys, siteJwks, checks.kid) : { key_pin: 'site-key', ...keyWarning(siteJwks, checks.kid) });
    if (version !== generation || current !== snapshot) return;
    const siteKey = checks.key_pin === 'site-key';
    $('render-trust-status').textContent = siteKey ? 'Signature and render bytes verified:' : 'Signature valid, signer unknown:';
    result.textContent = `${siteKey ? 'Verified the signature, output bytes, selected claims and slider settings.' : 'The signature is valid, and the output bytes, selected claims and slider settings match the signed receipt.'} ${keyPinText(checks, unpinned)} Original source and human decisions are unsigned. Revocation and freshness were not checked. Meaning preservation was not measured.`;
  } catch (e) {
    if (version !== generation || current !== snapshot) return;
    $('render-trust-status').textContent = 'Verification failed:';
    result.textContent = plainMessage(e.message);
  } finally {
    if (version === generation && current === snapshot) $('verify-receipt-btn').disabled = false;
  }
});

$('export-review-btn').addEventListener('click', async () => {
  if (!current) return;
  const snapshot = structuredClone(current), version = generation;
  const exportVersion = ++exportRevision;
  $('export-review-btn').disabled = true;
  try {
    // Export is not a trust promotion. Preserve the receipt unchanged even
    // if verification has not run, and require the recipient to recheck it.
    const keys = snapshot.render ? await getPublicKeys() : null;
    const packet = await makeReviewPacket({ ...snapshot, jwks: keys, openUrl: OPEN_URL });
    if (version !== generation || exportVersion !== exportRevision) return;
    const blob = new Blob([JSON.stringify(packet, null, 2)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'sum-review-packet.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    const open = snapshot.review.rows.filter(r => r.decision === 'unreviewed').length;
    status(`${open ? `${open} of ${snapshot.review.rows.length} passages are still Not reviewed. ` : ''}Review packet exported with the complete source, exact rewrite, passage decisions and available render receipt/public keys. The packet itself is unsigned. To have someone check it, send them the file; they open ${OPEN_URL}, choose "Received a review packet? Open it here" and pick the file.`);
  } catch (e) {
    if (version === generation && exportVersion === exportRevision) status(`Export failed: ${e.message} The signed receipt has not been silently dropped. Try again when public keys are available.`);
  } finally {
    if (version === generation && exportVersion === exportRevision && current) $('export-review-btn').disabled = false;
  }
});

// The page a recipient opens to check an exported packet: this page when it
// is served over http(s), otherwise (a local file) the public site.
const OPEN_URL = /^https?:$/.test(window.location.protocol) ? window.location.origin + window.location.pathname : 'https://sum-demo.ototao.workers.dev/';
$('open-received-packet').addEventListener('click', event => {
  event.preventDefault();
  $('packet-verifier-panel').open = true;
  $('packet-verifier-panel').scrollIntoView({ block: 'start' });
  $('packet-file').focus();
});
// Choosing a packet file fills the paste box and runs the same check. After a
// successful read the picker keeps showing the chosen file until the box is
// edited by hand; then it is cleared, since it no longer describes the box,
// and choosing the same file again fires change again. A failed read clears it.
let fillingFromFile = false;
function fillPacketInput(text) {
  fillingFromFile = true;
  try { $('packet-input').value = text; $('packet-input').dispatchEvent(new window.Event('input')); } finally { fillingFromFile = false; }
}
$('packet-file').addEventListener('change', async () => {
  const file = $('packet-file').files?.[0];
  if (!file) return;
  if (file.size > MAX_PACKET_BYTES) {
    fillPacketInput('');
    $('packet-file').value = '';
    $('packet-status').textContent = `${file.name} is ${file.size.toLocaleString('en')} bytes; this page opens packets of at most ${MAX_PACKET_BYTES.toLocaleString('en')} bytes.`;
    return;
  }
  let text = '';
  try {
    // The same strict reading as Node and Python: UTF-8 without a byte order mark, nothing replaced.
    const bytes = new Uint8Array(await file.arrayBuffer());
    parsePacketBytes(bytes, file.name);
    text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch (e) {
    fillPacketInput(''); // drops any earlier checked packet
    $('packet-file').value = '';
    $('packet-status').textContent = `Could not read ${file.name}: ${e.message}`;
    return;
  }
  fillPacketInput(text);
  $('verify-packet-btn').click();
});

let packetRevision = 0;
let checkedPacket = null, checkedReading = null;
$('packet-input').addEventListener('input', () => {
  packetRevision++; checkedPacket = null; checkedReading = null; $('open-packet-btn').disabled = true; $('packet-status').textContent = 'Packet changed. Verify again.';
  if (!fillingFromFile) $('packet-file').value = '';
});
$('verify-packet-btn').addEventListener('click', async () => {
  const version = ++packetRevision;
  checkedPacket = null; checkedReading = null;
  $('open-packet-btn').disabled = true;
  $('packet-status').textContent = 'Checking packet...';
  try {
    let packet;
    try { packet = JSON.parse($('packet-input').value); } catch { throw new Error('The packet is not valid JSON.'); }
    if (packet?.schema === READING_SCHEMA) {
      const result = await verifyReadingPacket(packet);
      if (version !== packetRevision) return;
      checkedPacket = packet; checkedReading = result;
      $('open-packet-btn').disabled = false;
      const again = result.selection === 'reproduced' ? 'Running the method again on the text gives the same passages and depths.'
        : `This page does not have the method ${JSON.stringify(result.method).slice(0, 80)}, so the depths were not recomputed; they are shown as the packet stores them.`;
      $('packet-status').textContent = `Checks completed (reading):\nIn short: the text matches its hash and every passage is a span of it. ${again} Nothing in a reading is signed, so anyone could have written or changed it.\n${resultJson(result)}\nMeaning preservation was not measured.`;
      $('packet-status').scrollIntoView({ block: 'nearest' });
      return;
    }
    // Only a signed packet needs this site's keys; the packet's keys never stand in for them.
    let siteJwks = null, unpinned = '';
    if (packet?.render) siteJwks = await getSiteKeys().catch(e => { unpinned = e.message; return null; });
    const result = await verifyReviewPacket(packet, { siteJwks });
    if (version !== packetRevision) return;
    checkedPacket = packet;
    $('open-packet-btn').disabled = false;
    const pin = keyPinText(result, unpinned);
    $('packet-status').textContent = 'Checks completed:\n' + packetVerdict(result) + '\n' + (pin ? pin + '\n' : '') + resultJson(result) + '\nSource and human decisions are unsigned.' + (packet.render ? ' Included keys do not establish real-world issuer identity.' : '') + ' Meaning preservation was not measured.';
    $('packet-status').scrollIntoView({ block: 'nearest' });
  } catch (e) {
    if (version === packetRevision) $('packet-status').textContent = 'Verification failed: ' + plainMessage(e.message);
  }
});

$('open-packet-btn').addEventListener('click', () => {
  if (!checkedPacket) return;
  if (checkedPacket.schema === READING_SCHEMA) {
    // The depth reader is redrawn from the packet's stored record and changes; the method is not run.
    const opened = openReadingPacket(structuredClone(checkedPacket));
    window.invalidateSource();
    $('prose').value = opened.text;
    window.updateCharCount();
    resetReview();
    hideDistill();
    openedSource = opened.source;
    showDistilled(opened.text, opened.record, opened.source, { depth: opened.depthIndex, choices: opened.choices, opened: checkedReading });
    if (distilled) distillStatus(`Opened the reading: ${opened.text.length.toLocaleString('en')} characters, ${distilled.depths.length} depths and ${opened.choices.length === 1 ? '1 change' : `${opened.choices.length} changes`} by its reader, drawn as stored. The reading is unsigned.`);
    return;
  }
  const packet = structuredClone(checkedPacket);
  window.invalidateSource();
  $('prose').value = packet.source.text;
  $('rewrite').value = packet.output.text;
  window.updateCharCount();
  resetReview();
  hideDistill();
  // Imported evidence can be exported unchanged; the generated-output pane
  // remains hidden because this is a recipient opening a supplied packet.
  render = packet.render;
  jwks = packet.jwks;
  current = { source: packet.source.text, output: packet.output.text, review: packet.review, render, fromPacket: { createdAt: packetTime(packet.created_at), senderDecisions: new Map(packet.review.rows.map(r => [r.id, r.decision])) } };
  showReview();
  status('Opened the checked packet. Review decisions are supplied by the packet and remain unsigned.');
  $('review-panel').scrollIntoView({ block: 'start' });
});
