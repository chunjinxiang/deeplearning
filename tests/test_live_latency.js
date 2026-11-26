// Live result timing (display only): delay from a shot's start to its result appearing on the page.
const test = require('node:test'), assert = require('node:assert/strict');
const {createResultTiming, updateResultTiming} = require('../app/recorded/static/dashboard-live.js');

test('delay is measured from the shot start to the first frame where its result appears', () => {
  const state = createResultTiming();
  let view = updateResultTiming(state, {events: [], pending: 1}, 10.0);
  assert.equal(view.waiting, 0);
  view = updateResultTiming(state, {events: [], pending: 1}, 12.5);
  assert.equal(view.waiting, 2.5);
  view = updateResultTiming(state, {events: [{id: 1, start_seconds: 10.2}], pending: 0}, 14.0);
  assert.equal(view.waiting, null);
  assert.ok(Math.abs(view.rows[0].delay - 3.8) < 1e-9);
  // Later snapshots keep the first-seen time.
  view = updateResultTiming(state, {events: [{id: 1, start_seconds: 10.2}], pending: 0}, 20.0);
  assert.ok(Math.abs(view.last - 3.8) < 1e-9);
});

test('median and slowest summarise the session; Stop-closed shots are not timed', () => {
  const state = createResultTiming();
  updateResultTiming(state, {events: [{id: 1, start_seconds: 0}], pending: 0}, 3);
  updateResultTiming(state, {events: [{id: 1, start_seconds: 0}, {id: 2, start_seconds: 10}], pending: 0}, 16);
  const view = updateResultTiming(state, {events: [{id: 1, start_seconds: 0}, {id: 2, start_seconds: 10},
    {id: 3, start_seconds: 20, terminal: true}], pending: 0, closed: true}, 21);
  assert.equal(view.count, 2);
  assert.equal(view.median, 4.5);
  assert.equal(view.slowest, 6);
  assert.equal(view.rows[2].onStop, true);
  assert.equal(view.rows[2].delay, null);
  assert.equal(view.waiting, null);
});

test('missing frame time never invents a delay', () => {
  const state = createResultTiming();
  const view = updateResultTiming(state, {events: [{id: 1, start_seconds: 2}], pending: 1}, undefined);
  assert.equal(view.rows[0].delay, null);
  assert.equal(view.waiting, null);
  assert.equal(view.median, null);
});
