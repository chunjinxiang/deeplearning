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
// Presentation helpers preserve the source rows and original shot indices.
function shotsForMap(records, seconds, showAll=false) {
  if(!showAll) return shotsAtTime(records,seconds);
  return records.map((row,index)=>({row,index,outcome:row.shooting.outcome,
    at:row.playback.release_seconds ?? row.playback.decision_seconds,timeBasis:'all saved outcomes'}));
}
function filterShots(records, outcome='all') {
  return records.flatMap((row,index)=>outcome==='all' || row.shooting.outcome===outcome?[{row,index}]:[]);
}
function shootingSummary(records) {
  const made=records.filter(r=>r.shooting.outcome==='made').length;
  const missed=records.filter(r=>r.shooting.outcome==='missed').length;
  const resolved=made+missed;
  return {attempts:records.length,made,missed,unknown:records.length-resolved,resolved,
    percentage:resolved?100*made/resolved:null};
}
if(typeof module!=='undefined') module.exports={shotsAtTime,shotsForMap,filterShots,shootingSummary};
