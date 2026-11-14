// Run: node --test tests/test_recorded_timeline.js
const test = require('node:test');
const assert = require('node:assert/strict');
const {shotsAtTime} = require('../app/recorded/static/timeline.js');
const {shotsForMap,filterShots,shootingSummary} = require('../app/recorded/static/timeline.js');
const rows = [
  {playback:{release_seconds:2,decision_seconds:4},shooting:{outcome:'made'},court:{xy:[.2,.4]}},
  {playback:{release_seconds:null,decision_seconds:9},shooting:{outcome:'missed'},court:{xy:null}},
];
test('no future locations or outcomes; release appears pending',()=>{
  assert.equal(shotsAtTime(rows,1).length,0);
  assert.equal(shotsAtTime(rows,2)[0].outcome,'pending');
  assert.equal(shotsAtTime(rows,3.99)[0].outcome,'pending');
  assert.equal(shotsAtTime(rows,4)[0].outcome,'made');
});
test('unlocated attempt remains in history at decision time',()=>{
  assert.equal(shotsAtTime(rows,8).length,1);
  const seen=shotsAtTime(rows,9);
  assert.equal(seen.length,2);
  assert.equal(seen[1].row.court.xy,null);
  assert.equal(seen[1].outcome,'missed');
  assert.match(seen[1].timeBasis,/release unavailable/);
});
test('seeking backwards removes later attempts without changing data',()=>{
  const original=JSON.stringify(rows);
  assert.equal(shotsAtTime(rows,30).length,2);
  assert.equal(shotsAtTime(rows,3).length,1);
  assert.equal(shotsAtTime(rows,0).length,0);
  assert.equal(JSON.stringify(rows),original);
});
test('microsecond seek rounding does not hide the release marker',()=>{
  assert.equal(shotsAtTime(rows,1.9999999).length,1);
  assert.equal(shotsAtTime(rows,1.9999).length,0);
});
test('session percentage excludes unknowns and includes unmapped shots',()=>{
  const records=[...rows,{shooting:{outcome:'unknown'},court:{xy:null}}];
  const before=JSON.stringify(records);
  assert.deepEqual(shootingSummary(records),{attempts:3,made:1,missed:1,unknown:1,resolved:2,percentage:50});
  assert.equal(JSON.stringify(records),before);
  assert.equal(shootingSummary([]).percentage,null);
  assert.equal(shootingSummary([{shooting:{outcome:'unknown'}}]).percentage,null);
});
test('filtering preserves original selection indices and unavailable locations',()=>{
  const missed=filterShots(rows,'missed');
  assert.equal(missed.length,1);assert.equal(missed[0].index,1);
  assert.equal(missed[0].row,rows[1]);assert.equal(missed[0].row.court.xy,null);
  assert.equal(filterShots(rows,'unknown').length,0);
});
test('all-shot map is explicit and never alters playback outcomes',()=>{
  const before=JSON.stringify(rows);
  assert.equal(shotsForMap(rows,0,false).length,0);
  const all=shotsForMap(rows,0,true);
  assert.equal(all.length,2);assert.equal(all[0].outcome,'made');
  assert.equal(all[1].row.court.xy,null);
  assert.equal(shotsForMap(rows,2,false)[0].outcome,'pending');
  assert.equal(JSON.stringify(rows),before);
});
