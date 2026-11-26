// Posture-cue presentation: parsing of the frozen scorer's sentences (courtvision/pose/live.py) and session summaries.
const test = require('node:test'), assert = require('node:assert/strict');
const cues = require('../app/recorded/static/form-cues.js');

test('a deviation sentence gives phase, joint and direction', () => {
  const cue = cues.parseCue('Release: shooting elbow further out than your usual shots');
  assert.deepEqual({kind: cue.kind, phase: cue.phase, joint: cue.joint, direction: cue.direction},
    {kind: 'deviation', phase: 'release', joint: 'shooting elbow', direction: 'further out'});
  assert.match(cues.plainCue(cue), /During the release, your shooting elbow was further from your body’s centre line/);
  assert.match(cues.reviewTip(cue), /shooting elbow during the release/);
});

test('a "close to your usual shots" sentence is marked as within the usual range', () => {
  const cue = cues.parseCue('Set: close to your usual shots (largest difference: head higher than your usual shots)');
  assert.equal(cue.kind, 'close');
  assert.equal(cue.joint, 'head');
  assert.match(cues.plainCue(cue), /^Close to your usual form/);
});

test('a lowest-phase sentence keeps the phase score and the joint phase separately', () => {
  const cue = cues.parseCue('Load: further from your usual shots than the other phases (31/100). Largest joint difference: guide hand lower than your usual shots, in set.');
  assert.deepEqual([cue.kind, cue.phase, cue.phaseScore, cue.jointPhase, cue.joint, cue.direction],
    ['phase', 'load', 31, 'set', 'guide hand', 'lower']);
});

test('hyphenated joints and phases are parsed whole', () => {
  const cue = cues.parseCue('Follow-through: shooting-side knee closer in than your usual shots');
  assert.deepEqual([cue.phase, cue.joint, cue.direction], ['follow-through', 'shooting-side knee', 'closer in']);
});

test('unknown or empty text is not reinterpreted', () => {
  for (const text of ['', null, 'Release not found', '<img src=x>', 'Release: something unexpected'])
    assert.equal(cues.parseCue(text), null);
  assert.equal(cues.plainCue(null), '');
});

test('every cue in the saved recorded session parses', () => {
  const data = require('../integration/results/combined_recorded_v6.json');
  const sentences = data.records.map(r => r.pose.feedback).filter(Boolean);
  assert.ok(sentences.length > 0);
  for (const sentence of sentences) assert.ok(cues.parseCue(sentence)?.joint, sentence);
});

test('session summary groups by joint and direction, most frequent first', () => {
  const groups = cues.summariseCues([
    {index: 0, sentence: 'Set: head higher than your usual shots'},
    {index: 3, sentence: 'Release: head higher than your usual shots'},
    {index: 4, sentence: 'Set: close to your usual shots (largest difference: head higher than your usual shots)'},
    {index: 5, sentence: 'Load: shooting elbow higher than your usual shots'},
    {index: 6, sentence: 'not a cue'}
  ]);
  assert.equal(groups.length, 2);
  assert.deepEqual([groups[0].joint, groups[0].direction, groups[0].count, groups[0].noticeable], ['head', 'higher', 3, 2]);
  assert.deepEqual(groups[0].shots, [0, 3, 4]);
  assert.deepEqual(groups[0].phases, {set: 2, release: 1});
});
