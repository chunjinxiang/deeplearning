// Presentation-only analytics: do not change coordinates or outcome predictions.
const test=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {courtRegion,courtSummary,courtRegionSummary,courtFilter,courtDensity,onCourtDiagram}=require('../app/recorded/static/court_analytics.js');
const {shotsAtTime}=require('../app/recorded/static/timeline.js');
const item=(xy,outcome='made',index=0)=>({row:{court:{xy},shooting:{outcome}},outcome,index});
test('regions use saved paint boundaries, not the illustrative three-point arc',()=>{
  for(const [xy,region] of [[[0,0],'paint'],[[1,1],'paint'],[[-.1,.5],'left'],[[1.1,.5],'right'],[[.5,1.1],'beyond'],[[.5,-.1],'baseline'],[[4,4],'outside'],[null,'unmapped'],[[NaN,0],'unmapped']])assert.equal(courtRegion(item(xy).row),region);
  assert.equal(onCourtDiagram(item([4,4]).row),false);
});
test('unmapped and unresolved attempts stay in totals, not heat or percentage denominator',()=>{
  const items=[item([.5,.5]),item(null,'missed'),item([.5,.6],'pending'),item(null,'unknown')];
  assert.deepEqual(courtSummary(items),{attempts:4,made:1,missed:1,unresolved:2,mapped:2,unmapped:2,plotted:2,percentage:50});
  assert.equal(courtDensity(items).count,2);
  assert.equal(courtSummary([]).percentage,null);
  assert.equal(courtSummary([item(null,'pending')]).percentage,null);
});
test('filters compose without renumbering or fabricating locations',()=>{
  const items=[item([.5,.5],'made',2),item(null,'made',7),item([-.1,.5],'missed',9)];
  const before=JSON.stringify(items);
  assert.deepEqual(courtFilter(items,{outcome:'made',location:'unmapped'}).map(s=>s.index),[7]);
  assert.deepEqual(courtFilter(items,{region:'left',location:'mapped'}).map(s=>s.index),[9]);
  assert.equal(courtFilter(items,{region:'left',outcome:'made'}).length,0);
  courtRegionSummary(items);courtDensity(items);
  assert.equal(JSON.stringify(items),before);
});
test('time filtering does not leak the future outcome into a made filter',()=>{
  const row={...item([.5,.5]).row,playback:{release_seconds:2,decision_seconds:4}};
  assert.equal(courtFilter(shotsAtTime([row],2),{outcome:'made'}).length,0);
  assert.equal(courtSummary(shotsAtTime([row],2)).unresolved,1);
  assert.equal(courtFilter(shotsAtTime([row],4),{outcome:'made'}).length,1);
  assert.equal(courtSummary(shotsAtTime([row],0)).attempts,0);
});
test('heat uses exact locations with fixed scale, keeps missing/outside locations out',()=>{
  const one=courtDensity([item([.5,.5])]);
  const two=courtDensity([item([.5,.5]),item([.5,.5])]);
  assert.equal(two.peak,2*one.peak);
  const excluded=courtDensity([item(null),item([7,7]),item([.5,-.1])]);
  assert.equal(excluded.peak,0);assert.equal(excluded.count,0);
  assert.ok(two.cells.every(c=>Number.isFinite(c.value)&&c.x>=30&&c.x+c.width<=630&&c.y+c.height<=590));
});
test('active snapshot preserves all 44 attempts and the five withheld shots',()=>{
  const records=JSON.parse(fs.readFileSync(path.join(__dirname,'../integration/results/combined_recorded_v6.json'),'utf8')).records;
  const before=JSON.stringify(records);
  const items=records.map((row,index)=>({row,index,outcome:row.shooting.outcome}));
  const s=courtSummary(items),regions=courtRegionSummary(items);
  assert.equal(s.attempts,44);assert.equal(s.mapped,39);assert.equal(s.plotted,39);
  assert.equal(s.made,19);assert.equal(s.missed,25);
  assert.deepEqual(courtFilter(items,{location:'unmapped'}).map(s=>s.index+1),[3,24,28,36,40]);
  assert.equal(regions.reduce((n,r)=>n+r.attempts,0),44);
  assert.equal(regions.reduce((n,r)=>n+r.made,0),19);
  assert.equal(regions.reduce((n,r)=>n+r.missed,0),25);
  assert.equal(courtDensity(items).count,39);
  assert.equal(JSON.stringify(records),before);
});
