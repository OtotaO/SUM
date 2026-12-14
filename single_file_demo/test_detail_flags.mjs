import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { detailFlags, DETAIL_FLAGS_ID } from './detail_flags.js';

// Hand-made examples only. The frozen evaluation corpus (fixtures/detail_flags_eval) is scored by
// fixtures/detail_flags_eval/score.mjs, never used here.
const flagsOf = (s, o) => detailFlags(s, o).flags.map(f => [f.category, f.kind, f.source?.text ?? null, f.output?.text ?? null]);

test('each kind of detail change is flagged at the changed words', () => {
  const cases = [
    ['Cancel at least 48 hours before check-in for a full refund.', 'Cancel at least 24 hours before check-in for a full refund.', ['number', 'changed', '48 hours', '24 hours']],
    ['Send the form to the Benefits Office by 30 June 2027.', 'Send the form to the Benefits Office by 13 June 2027.', ['date', 'changed', '30 June 2027', '13 June 2027']],
    ['The warranty does not cover accidental damage.', 'The warranty covers accidental damage.', ['negation', 'missing', 'not', null]],
    ['You must return the device by Friday.', 'You should return the device by Friday.', ['modal', 'changed', 'must', 'should']],
    ['You can return items within 30 days.', 'You can return items within 30 days if you have the receipt.', ['condition', 'added', null, 'if']],
    ['Visitors can park in Lot B unless an event is scheduled.', 'Visitors can park in Lot B.', ['exception', 'missing', 'unless', null]],
    ['Questions go to Priya Shah in Payroll.', 'Questions go to Priya Patel in Payroll.', ['name', 'changed', 'Priya Shah', 'Priya Patel']],
    ['The monthly fee is $24.99 and rises by 10% in June.', 'The fee is about $25 each month and goes up by ten percent in June.', ['number', 'changed', '$24.99', '$25']],
  ];
  for (const [source, output, expected] of cases) assert.deepEqual(flagsOf(source, output), [expected], source);
});

test('details kept in other words are not flagged', () => {
  const cases = [
    ['Dr. Maria Alvarez will see you on March 3, 2027 at 5 p.m. You must bring two forms of ID. If you are late by more than 15 minutes, you may need to rebook.',
      'Your appointment with Dr. Alvarez is on 3 March 2027 at 17:00. You have to bring 2 forms of ID. If you arrive more than fifteen minutes late, you might need to book again.'],
    ['Smoking is not permitted anywhere in the building. Tenants must give 30 days notice before moving out, unless the lease says otherwise. Northgate Housing Association will return the deposit within 14 days.',
      'You cannot smoke anywhere in the building. You need to tell us 30 days before you move out, except where your lease says something different. Northgate Housing will give back your deposit within two weeks.'],
    ['Your policy covers water damage from burst pipes. It does not cover damage caused by flooding from outside the home. Claims must be filed within 60 days of the incident.',
      'Water damage from burst pipes is covered. Flood water coming in from outside is not covered. File any claim no more than 60 days after it happens.'],
    ['Students may leave the school grounds at lunch provided that a parent has signed the permission form. Year 7 students are not allowed to leave under any circumstances.',
      'Students can go off school grounds at lunch as long as a parent signed the permission form. Year 7 students can never leave.'],
  ];
  for (const [source, output] of cases) assert.deepEqual(flagsOf(source, output), [], source);
});

test('the membership example flags the shortened refund window and the dropped notice period', () => {
  const flags = flagsOf('You may cancel this membership at any time with 30 days written notice. Fees already paid are refundable only if you cancel within 14 days of joining. We may change these terms after giving you 60 days notice. Disputes are handled by the courts of your home state.',
    'You can cancel your membership at any time. Fees already paid are refundable only if you cancel within 30 days of joining. We may change these terms after giving you 60 days notice. You can contact support with any questions.');
  assert.deepEqual(flags.filter(f => f[0] === 'number'), [['number', 'missing', '30 days', null], ['number', 'changed', '14 days', '30 days']]);
});

const bills = JSON.parse(await readFile(new URL('../fixtures/meaning_receipts_billsum/corpus_billsum_test_first64.json', import.meta.url))).pairs;
const texts = ['', ' \n ', 'No.', 'May 5 or may not.', ...bills.slice(0, 24).flatMap(p => [p.source, p.rendering || ''])].filter(t => typeof t === 'string');

test('a text compared with itself has no flags, and every span is copied from its text', () => {
  for (const text of texts) {
    let result;
    try { result = detailFlags(text, text); } catch (e) { assert.match(e.message, /up to 300/); continue; }
    assert.equal(result.method, DETAIL_FLAGS_ID);
    assert.deepEqual(result.flags, [], text.slice(0, 80));
  }
  for (let i = 0; i + 1 < texts.length; i++) {
    let result;
    try { result = detailFlags(texts[i], texts[i + 1]); } catch (e) { assert.match(e.message, /up to 300/); continue; }
    for (const f of result.flags) {
      if (f.source) { assert.equal(f.source.text, texts[i].slice(f.source.start, f.source.end)); assert.ok(f.source.end - f.source.start <= 80); }
      if (f.output) { assert.equal(f.output.text, texts[i + 1].slice(f.output.start, f.output.end)); assert.ok(f.output.end - f.output.start <= 80); }
      assert.ok(f.source || f.output);
    }
    assert.deepEqual(detailFlags(texts[i], texts[i + 1]), result);
  }
});

test('the checks make no network request and need no model', async () => {
  for (const file of ['./detail_flags.js', './detail_worker.js']) {
    const code = await readFile(new URL(file, import.meta.url), 'utf8');
    assert.doesNotMatch(code, /\bfetch\(|XMLHttpRequest|WebSocket|import\(/, file);
  }
});

test('v1.1 regressions: no failure on "half", equal units and currencies, rates, and two crafted inputs under 3 seconds', () => {
  for (const t of ['Pay half.', 'You pay half', 'Half-price tickets.', 'Pay half, then the rest.', 'Wait a half-hour.', 'Keep the other half.']) assert.deepEqual(detailFlags(t, t).flags, [], t);
  assert.deepEqual(flagsOf('The fee is $1,000.', 'The fee is 1000.'), []);
  assert.deepEqual(flagsOf('Cover up to $2 million.', 'Cover up to $2,000,000.'), []);
  assert.deepEqual(flagsOf('Reply within 48 hours.', 'Reply within two days.'), []);
  assert.deepEqual(flagsOf('It costs $10 a month.', 'It costs $10 per month.'), []);
  assert.deepEqual(flagsOf('Once you pay, we ship.', 'After you pay, we ship.'), []);
  assert.deepEqual(flagsOf('Pay by the end of the month.', 'Pay by the end of this month.'), []);
  assert.deepEqual(flagsOf('You must not park here.', 'You should not park here.'), [['modal', 'changed', 'must not', 'should']]);
  const line = (w, n) => Array(n).fill(w).join(' ') + '.';
  for (const [x, y] of [[Array(299).fill(line('10', 33)).join('\n'), Array(299).fill(line('ten', 25)).join('\n')], ['twenty '.repeat(14000), 'thirty '.repeat(14000)]]) {
    const started = Date.now();
    detailFlags(x, y);
    assert.ok(Date.now() - started < 3000, `crafted input of ${x.length} characters took too long`);
  }
});

test('the checker is the registered one: its id and SHA-256 match fixtures/detail_flags_eval/PREREG_V2.md', async () => {
  assert.equal(DETAIL_FLAGS_ID, 'sum.detail_flags.lexical_v1.1');
  const prereg = await readFile(new URL('../fixtures/detail_flags_eval/PREREG_V2.md', import.meta.url), 'utf8');
  const registered = /`sum\.detail_flags\.lexical_v1\.1`, SHA-256\s+`([0-9a-f]{64})`/.exec(prereg)?.[1];
  assert.ok(registered, 'PREREG_V2.md names the checker and its SHA-256');
  const actual = createHash('sha256').update(await readFile(new URL('./detail_flags.js', import.meta.url))).digest('hex');
  assert.equal(actual, registered,
    'detail_flags.js differs from the registered checker, whose measured result the page states; a changed checker needs its own registration and a held-out set it has not seen');
});

test('a range kept in other words, or a heading number before a spaced dash, is not flagged', () => {
  for (const [source, rewrite] of [
    ['Refunds arrive in 5-10 business days.', 'Refunds arrive in 5 to 10 business days.'],
    ['Refunds arrive in 5-10 business days.', 'Refunds arrive between 5 and 10 business days after approval.'],
    ['Refunds arrive in 5-10 business days.', 'Refunds arrive in five to ten business days.'],
    ['Refunds arrive in 5 to 10 business days.', 'Refunds arrive in 5-10 business days.'],
    ['Step 2 - 10 minutes of rest.', 'Step 2: rest for 10 minutes.'],
    ['Section 3 – 14 days to appeal.', 'Section 3 gives you 14 days to appeal.'],
    ['Clause 4 — 30 days notice is required.', 'Clause 4 requires 30 days notice.'],
  ]) assert.deepEqual(flagsOf(source, rewrite), [], `${source} -> ${rewrite}`);
  // A changed range is still flagged, at the number that changed.
  assert.deepEqual(flagsOf('Refunds arrive in 5-10 business days.', 'Refunds arrive in 7-10 business days.'), [['number', 'changed', '5', '7']]);
});

test('a second identical duration can be the missing one', () => {
  const source = 'Customers may return unused items within 30 days of delivery. The store may deny returns after purchase after 30 days.';
  const rewrite = 'Customers can return unused items within 30 days.';
  const numbers = flagsOf(source, rewrite).filter(f => f[0] === 'number');
  assert.deepEqual(numbers, [['number', 'missing', '30 days', null]]);
  const flags = detailFlags(source, rewrite).flags.filter(f => f.category === 'number');
  assert.equal(flags.length, 1);
  assert.match(source.slice(flags[0].source.start - 20, flags[0].source.end + 5), /after 30 days/);
});
