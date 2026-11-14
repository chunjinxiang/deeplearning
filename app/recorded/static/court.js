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

if (typeof document !== 'undefined') {
  drawHalfCourt(document.getElementById('timeline-court'), true);
  const selectedCourt=document.getElementById('court');
  if(selectedCourt) drawHalfCourt(selectedCourt, false);
}
if (typeof module !== 'undefined') module.exports = {paintToCourt};
