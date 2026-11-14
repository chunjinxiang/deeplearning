/* Pure playback logic: no outcome is revealed on the map before its decision. */
function shotsAtTime(records, seconds) {
  // Browsers round currentTime to microseconds when seeking to a release.
  const now = seconds + 1e-6;
  return records.flatMap((row, index) => {
    const p = row.playback;
    const at = p.release_seconds ?? p.decision_seconds;
    if (now < at) return [];
    return [{row, index, at, timeBasis: p.release_seconds == null ? 'decision time; release unavailable' : 'estimated release',
      outcome: now >= p.decision_seconds ? row.shooting.outcome : 'pending'}];
  });
}
// The same function is tested with Node; the browser uses it directly.
if (typeof module !== 'undefined') module.exports = {shotsAtTime};
