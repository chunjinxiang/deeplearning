// Presentation only: local paint coordinates stay unchanged in the saved data.
// The surrounding half-court is a schematic, not a measured full-court calibration.
function paintToCourt([u, v]) {
  return [232 + 196 * u, 30 + 232 * v];
}

function drawHalfCourt(svg, cumulative) {
  const prefix = svg.id;
  svg.setAttribute('viewBox', '0 0 660 620');
  svg.classList.add('basketball-court');
  svg.innerHTML = `
    <defs>
      <pattern id="${prefix}-wood" width="60" height="560" patternUnits="userSpaceOnUse">
        <rect width="60" height="560" fill="#22252a"/>
        <rect width="30" height="560" fill="#24272c"/>
        <path d="M0 0V560 M30 0V560 M60 0V560" stroke="#737984" stroke-opacity=".22"/>
        <path d="M0 140H30 M30 280H60 M0 420H30" stroke="#737984" stroke-opacity=".17"/>
      </pattern>
      <clipPath id="${prefix}-floor"><rect x="30" y="30" width="600" height="560"/></clipPath>
      <filter id="${prefix}-heat-soft"><feGaussianBlur stdDeviation="7"/></filter>
    </defs>
    <rect width="660" height="620" rx="20" fill="#17191d"/>
    <rect x="30" y="30" width="600" height="560" fill="url(#${prefix}-wood)"/>
    <rect x="232" y="30" width="196" height="232" fill="#30343b"/>
    ${cumulative ? `<g clip-path="url(#${prefix}-floor)" pointer-events="none"><g id="court-heat" filter="url(#${prefix}-heat-soft)"></g></g>` : ''}
    <g class="court-lines" fill="none" stroke="#757c88" stroke-width="3">
      <rect x="30" y="30" width="600" height="560"/>
      <rect x="232" y="30" width="196" height="232"/>
      <!-- Corner lines meet the three-point arc; basket remains at the top. -->
      <path d="M66 30V150 A270 270 0 0 0 594 150V30"/>
      <path d="M258 262 A72 72 0 0 0 402 262"/>
      <path d="M258 262 A72 72 0 0 1 402 262" stroke-dasharray="9 8" opacity=".8"/>
      <path d="M280 93 A50 50 0 0 0 380 93"/>
      <circle cx="330" cy="590" r="72" clip-path="url(#${prefix}-floor)"/>
      <path d="M222 102H232 M428 102H438 M222 138H232 M428 138H438
               M222 174H232 M428 174H438 M222 210H232 M428 210H438"/>
    </g>
    <path d="M294 78H366" stroke="#c3c8d0" stroke-width="5" stroke-linecap="round"/>
    <path d="M330 78V85" stroke="#ff802f" stroke-width="4"/>
    <circle cx="330" cy="93" r="9" fill="none" stroke="#ff802f" stroke-width="4"/>
    <text x="330" y="19" text-anchor="middle" class="court-end-label">BASKET END</text>
    <text x="330" y="611" text-anchor="middle" class="court-end-label">HALF COURT</text>
    <text x="330" y="420" text-anchor="middle" class="court-brand">COURTVISION</text>
    <text x="330" y="443" text-anchor="middle" class="court-caption">SHOT MAP</text>
    ${cumulative ? '<g id="timeline-dots"></g>' : '<circle id="dot" r="13" fill="#117c63" stroke="white" stroke-width="3" visibility="hidden"/>'}
  `;
}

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

if (typeof document !== 'undefined') {
  drawHalfCourt(document.getElementById('timeline-court'), true);
  const selectedCourt=document.getElementById('court');
  if(selectedCourt) drawHalfCourt(selectedCourt, false);
}
if (typeof module !== 'undefined') module.exports = {
  paintToCourt, COURT_REGIONS, hasCourtLocation, onCourtDiagram, courtRegion,
  courtFilter, courtSummary, courtRegionSummary, courtDensity
};
