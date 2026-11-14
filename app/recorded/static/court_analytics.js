// Display-only analytics from saved predictions and local paint coordinates.
// These regions do not label shot outcomes or infer measured 2/3-point zones.
const COURT_REGIONS = [
  ['paint','Inside paint'], ['left','Left of paint'], ['right','Right of paint'],
  ['beyond','Beyond free-throw line'], ['baseline','Baseline side'],
  ['outside','Outside diagram'], ['unmapped','Unmapped']
];
function hasCourtLocation(row) {
  const xy=row.court?.xy;
  return Array.isArray(xy) && xy.length===2 && xy.every(Number.isFinite);
}
function onCourtDiagram(row) {
  if(!hasCourtLocation(row))return false;
  const [u,v]=row.court.xy, x=232+196*u, y=30+232*v;
  return x>=30 && x<=630 && y>=30 && y<=590;
}
function courtRegion(row) {
  if(!hasCourtLocation(row))return 'unmapped';
  const [u,v]=row.court.xy;
  // Baseline-side positions are still identified but lie outside this half-court.
  if(v<0)return 'baseline';
  if(!onCourtDiagram(row))return 'outside';
  if(u<0)return 'left';
  if(u>1)return 'right';
  return v>1?'beyond':'paint';
}
function courtFilter(items,{outcome='all',location='all',region='all'}={}) {
  return items.filter(item=>(outcome==='all'||item.outcome===outcome) &&
    (location==='all'||(location==='mapped')===hasCourtLocation(item.row)) &&
    (region==='all'||courtRegion(item.row)===region));
}
function courtSummary(items) {
  const made=items.filter(s=>s.outcome==='made').length;
  const missed=items.filter(s=>s.outcome==='missed').length;
  const mapped=items.filter(s=>hasCourtLocation(s.row)).length;
  return {attempts:items.length,made,missed,unresolved:items.length-made-missed,
    mapped,unmapped:items.length-mapped,plotted:items.filter(s=>onCourtDiagram(s.row)).length,
    percentage:made+missed?100*made/(made+missed):null};
}
function courtRegionSummary(items) {
  return COURT_REGIONS.map(([id,label])=>({id,label,...courtSummary(items.filter(s=>courtRegion(s.row)===id))}));
}
function courtDensity(items,step=15,bandwidth=34) {
  if(!(step>0 && bandwidth>0))throw Error('Positive display spacing and smoothing required.');
  const points=items.filter(s=>onCourtDiagram(s.row)).map(s=>[232+196*s.row.court.xy[0],30+232*s.row.court.xy[1]]);
  const cells=[];let peak=0;
  for(let y=30;y<590;y+=step)for(let x=30;x<630;x+=step){
    const width=Math.min(step,630-x),height=Math.min(step,590-y);
    const cx=x+width/2,cy=y+height/2;
    const value=points.reduce((sum,[px,py])=>sum+Math.exp(-((cx-px)**2+(cy-py)**2)/(2*bandwidth**2)),0);
    peak=Math.max(peak,value);cells.push({x,y,width,height,value});
  }
  return {cells,peak,count:points.length};
}

// Heat values use the whole recording's fixed scale, so filtering cannot make a
// lone attempt look as dense as the largest cluster. Locations are never shifted.
function drawCourtHeat(items,referencePeak,enabled) {
  const layer=document.getElementById('court-heat');layer.replaceChildren();
  if(!enabled)return;
  const density=courtDensity(items);
  for(const cell of density.cells){
    const strength=referencePeak>0?cell.value/referencePeak:0;
    if(strength<0.01)continue;
    const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
    for(const key of ['x','y','width','height'])rect.setAttribute(key,cell[key]);
    rect.setAttribute('fill',`rgb(255, ${Math.round(105+140*strength)}, ${Math.round(35+70*strength)})`);
    rect.setAttribute('fill-opacity',Math.min(.85,.9*strength));layer.append(rect);
  }
}
if(typeof module!=='undefined')module.exports={COURT_REGIONS,hasCourtLocation,onCourtDiagram,courtRegion,courtFilter,courtSummary,courtRegionSummary,courtDensity};
