/* Form-cue presentation: turns the pose scorer's feedback sentence into a readable posture cue.
 *
 * Display only. The sentence, phase scores and joint come from the frozen scorer
 * (courtvision/pose/live.py: FormScorer.score / feedback_sentence); nothing here
 * scores, infers or changes a result. The cue compares a shot with the player's
 * own reference shots. It is not a correctness grade or a make probability.
 */
(function(root) {
  const PHASES = ['load', 'set', 'release', 'follow-through'];
  const PHASE_LABELS = {load: 'Load', set: 'Set', release: 'Release', 'follow-through': 'Follow-through'};
  // The scorer mirrors every player to shoot right-handed, so joints are named by role.
  const JOINTS = ['shooting-side knee', 'shooting-side foot', 'shooting-side hip', 'shooting shoulder', 'shooting elbow',
    'shooting hand', 'guide-side knee', 'guide-side foot', 'guide-side hip', 'guide shoulder', 'guide elbow',
    'guide hand', 'head'];
  const DIRECTIONS = ['further out', 'closer in', 'higher', 'lower'];
  const DIRECTION_TEXT = {
    higher: 'higher than', lower: 'lower than',
    'further out': 'further from your body’s centre line than', 'closer in': 'closer to your body’s centre line than'
  };

  function parseLabel(label) {
    // "<joint> <direction> than your usual shots"
    const text = String(label || '').trim();
    for (const joint of JOINTS) {
      if (!text.startsWith(joint + ' ')) continue;
      const rest = text.slice(joint.length + 1);
      const direction = DIRECTIONS.find(d => rest.startsWith(d + ' ') || rest === d);
      if (direction) return {joint, direction};
    }
    return null;
  }

  function phaseKey(text) {
    const key = String(text || '').trim().toLowerCase();
    return PHASES.includes(key) ? key : null;
  }

  /** Parse one feedback sentence into {kind, phase, joint, direction, jointPhase, phaseScore}.
   *  Returns null for empty or unrecognised text; callers then show the sentence unchanged. */
  function parseCue(sentence) {
    const text = String(sentence || '').trim();
    if (!text) return null;
    let m = text.match(/^([A-Za-z-]+): further from your usual shots than the other phases \((\d+)\/100\)\. Largest joint difference: (.+), in ([A-Za-z-]+)\.$/);
    if (m && phaseKey(m[1])) {
      const label = parseLabel(m[3]);
      return {kind: 'phase', phase: phaseKey(m[1]), phaseScore: Number(m[2]), jointPhase: phaseKey(m[4]),
              joint: label?.joint || null, direction: label?.direction || null, sentence: text};
    }
    m = text.match(/^([A-Za-z-]+): close to your usual shots \(largest difference: (.+)\)$/);
    if (m && phaseKey(m[1])) {
      const label = parseLabel(m[2]);
      return {kind: 'close', phase: phaseKey(m[1]), jointPhase: phaseKey(m[1]),
              joint: label?.joint || null, direction: label?.direction || null, sentence: text};
    }
    m = text.match(/^([A-Za-z-]+): (.+)$/);
    if (m && phaseKey(m[1])) {
      const label = parseLabel(m[2]);
      if (label) return {kind: 'deviation', phase: phaseKey(m[1]), jointPhase: phaseKey(m[1]), ...label, sentence: text};
    }
    return null;
  }

  function phaseName(key) { return (PHASE_LABELS[key] || key || '').toLowerCase(); }

  /** One plain-language sentence a player can act on. */
  function plainCue(cue) {
    if (!cue) return '';
    const where = cue.joint && cue.direction ?
      `your ${cue.joint} was ${DIRECTION_TEXT[cue.direction]} in your reference shots` : '';
    if (cue.kind === 'deviation') return `During the ${phaseName(cue.phase)}, ${where}.`;
    if (cue.kind === 'close') return `Close to your usual form. Largest difference: during the ${phaseName(cue.phase)}, ${where}.`;
    return `The ${phaseName(cue.phase)} differed most from your usual shots (${cue.phaseScore}/100).` +
      (where ? ` Largest joint difference: during the ${phaseName(cue.jointPhase)}, ${where}.` : '');
  }

  /** What to watch when reviewing the shot. Neutral: it compares with the player's own references. */
  function reviewTip(cue) {
    if (!cue || !cue.joint) return '';
    return `Watch your ${cue.joint} during the ${phaseName(cue.jointPhase || cue.phase)} and compare it with your reference shots.`;
  }

  /** Group cues across shots: [{key, joint, direction, count, shots:[index], phases:{phase:count}}], most frequent first. */
  function summariseCues(items) {
    const groups = new Map();
    for (const {index, sentence} of items || []) {
      const cue = parseCue(sentence);
      if (!cue || !cue.joint) continue;
      const key = `${cue.joint}|${cue.direction}`;
      const group = groups.get(key) || {key, joint: cue.joint, direction: cue.direction, count: 0, noticeable: 0, shots: [], phases: {}};
      group.count++; group.shots.push(index);
      if (cue.kind !== 'close') group.noticeable++;
      const phase = cue.jointPhase || cue.phase;
      group.phases[phase] = (group.phases[phase] || 0) + 1;
      groups.set(key, group);
    }
    return [...groups.values()].sort((a, b) => b.count - a.count || b.noticeable - a.noticeable || a.key.localeCompare(b.key));
  }

  // ---------------------------------------------------------------- rendering (browser only)
  const SVG = 'http://www.w3.org/2000/svg';
  // Schematic front view, shooting side drawn on the right with the ball raised in the set position.
  const FIGURE = {
    head: [60, 20], 'guide shoulder': [42, 48], 'shooting shoulder': [78, 48], 'guide elbow': [33, 70],
    'shooting elbow': [94, 40], 'guide hand': [50, 54], 'shooting hand': [86, 16], 'guide-side hip': [50, 98],
    'shooting-side hip': [70, 98], 'guide-side knee': [47, 128], 'shooting-side knee': [73, 128],
    'guide-side foot': [45, 158], 'shooting-side foot': [75, 158]
  };
  const BONES = [['guide shoulder', 'shooting shoulder'], ['guide shoulder', 'guide elbow'], ['guide elbow', 'guide hand'],
    ['shooting shoulder', 'shooting elbow'], ['shooting elbow', 'shooting hand'], ['guide shoulder', 'guide-side hip'],
    ['shooting shoulder', 'shooting-side hip'], ['guide-side hip', 'shooting-side hip'], ['guide-side hip', 'guide-side knee'],
    ['guide-side knee', 'guide-side foot'], ['shooting-side hip', 'shooting-side knee'], ['shooting-side knee', 'shooting-side foot']];

  function svg(doc, tag, attrs, text) {
    const node = doc.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    if (text != null) node.textContent = text;
    return node;
  }

  function arrowFor(joint, direction) {
    const [x, y] = FIGURE[joint] || [60, 90];
    const outward = joint.startsWith('guide') ? -1 : 1;
    // Sideways head movement has no fixed side in this schematic; the chips still name it.
    if (joint === 'head' && (direction === 'further out' || direction === 'closer in')) return null;
    const d = {higher: [0, -1], lower: [0, 1], 'further out': [outward, 0], 'closer in': [-outward, 0]}[direction];
    if (!d) return null;
    const start = [x + d[0] * 9, y + d[1] * 9], end = [x + d[0] * 24, y + d[1] * 24];
    return {start, end};
  }

  function bodyDiagram(doc, cue) {
    const box = svg(doc, 'svg', {viewBox: '0 0 120 178', class: 'cue-body', role: 'img',
      'aria-label': cue?.joint ? `Body diagram highlighting the ${cue.joint}` : 'Body diagram'});
    const defs = svg(doc, 'defs');
    const marker = svg(doc, 'marker', {id: 'cue-arrow', viewBox: '0 0 10 10', refX: 6, refY: 5, markerWidth: 5, markerHeight: 5, orient: 'auto-start-reverse'});
    marker.append(svg(doc, 'path', {d: 'M0,0 L10,5 L0,10 z', class: 'cue-arrow-head'}));
    defs.append(marker); box.append(defs);
    for (const [a, b] of BONES) {
      const [x1, y1] = FIGURE[a], [x2, y2] = FIGURE[b];
      box.append(svg(doc, 'line', {x1, y1, x2, y2, class: 'cue-bone'}));
    }
    box.append(svg(doc, 'line', {x1: 60, y1: 30, x2: 60, y2: 48, class: 'cue-bone'}));
    for (const [name, [x, y]] of Object.entries(FIGURE)) {
      const flagged = cue && cue.joint === name;
      box.append(svg(doc, 'circle', {cx: x, cy: y, r: name === 'head' ? 9 : flagged ? 6 : 3.4,
        class: flagged ? 'cue-joint cue-joint-flagged' : name === 'head' ? 'cue-head' : 'cue-joint'}));
    }
    const arrow = cue?.joint && arrowFor(cue.joint, cue.direction);
    if (arrow) box.append(svg(doc, 'line', {x1: arrow.start[0], y1: arrow.start[1], x2: arrow.end[0], y2: arrow.end[1],
      class: 'cue-arrow', 'marker-end': 'url(#cue-arrow)'}));
    box.append(svg(doc, 'text', {x: 6, y: 174, class: 'cue-side'}, 'guide side'));
    box.append(svg(doc, 'text', {x: 114, y: 174, class: 'cue-side', 'text-anchor': 'end'}, 'shooting side'));
    return box;
  }

  function phaseStrip(doc, cue, phases) {
    const strip = doc.createElement('ol'); strip.className = 'cue-phases';
    strip.setAttribute('aria-label', 'Shot phases');
    for (const key of PHASES) {
      const item = doc.createElement('li'); item.dataset.phase = key;
      if (cue && (cue.phase === key || cue.jointPhase === key)) item.dataset.flagged = 'true';
      const name = doc.createElement('span'); name.textContent = PHASE_LABELS[key]; item.append(name);
      if (phases && phases[key] != null && Number.isFinite(Number(phases[key]))) {
        const value = Math.max(0, Math.min(100, Number(phases[key])));
        const bar = doc.createElement('i'); bar.style.setProperty('--fill', `${value}%`); item.append(bar);
        const score = doc.createElement('small'); score.textContent = `${value.toFixed(0)}/100`; item.append(score);
      }
      strip.append(item);
    }
    return strip;
  }

  /** Render a cue card into ``container``. ``options``: {title, sentence, phases, top, reason, onReview, reviewLabel, empty}. */
  function renderCueCard(container, options = {}) {
    if (!container) return null;
    const doc = container.ownerDocument || root.document;
    container.replaceChildren();
    let cue = parseCue(options.sentence);
    if (!cue && options.top?.name && DIRECTIONS.includes(options.top.direction) && phaseKey(options.top.phase))
      cue = {kind: 'deviation', phase: phaseKey(options.top.phase), jointPhase: phaseKey(options.top.phase),
             joint: options.top.name, direction: options.top.direction, sentence: options.sentence || ''};
    container.dataset.state = cue ? cue.kind : options.sentence ? 'text' : 'empty';
    const eyebrow = doc.createElement('p'); eyebrow.className = 'eyebrow'; eyebrow.textContent = 'POSTURE FEEDBACK';
    container.append(eyebrow);
    if (options.title) { const title = doc.createElement('p'); title.className = 'cue-title'; title.textContent = options.title; container.append(title); }
    if (!cue && !options.sentence) {
      const empty = doc.createElement('p'); empty.className = 'small';
      empty.textContent = options.empty || options.reason || 'No posture feedback for this shot.';
      container.append(empty); return null;
    }
    const headline = doc.createElement('p'); headline.className = 'cue-headline';
    headline.textContent = cue ? plainCue(cue) : options.sentence; container.append(headline);
    if (cue?.joint) {
      const chips = doc.createElement('div'); chips.className = 'cue-chips';
      for (const [label, value] of [['Phase', PHASE_LABELS[cue.jointPhase || cue.phase]], ['Joint', cue.joint], ['Change', cue.direction]]) {
        const chip = doc.createElement('span'); chip.className = 'cue-chip';
        const l = doc.createElement('b'); l.textContent = label; chip.append(l, doc.createTextNode(' ' + value)); chips.append(chip);
      }
      if (cue.kind === 'close') {
        const chip = doc.createElement('span'); chip.className = 'cue-chip cue-chip-quiet'; chip.textContent = 'Within your usual range';
        chips.append(chip);
      }
      container.append(chips);
    }
    const body = doc.createElement('div'); body.className = 'cue-body-wrap';
    body.append(bodyDiagram(doc, cue), phaseStrip(doc, cue, options.phases));
    container.append(body);
    const tip = reviewTip(cue);
    if (tip) { const p = doc.createElement('p'); p.className = 'small cue-tip'; p.textContent = tip; container.append(p); }
    if (options.onReview && cue) {
      const button = doc.createElement('button'); button.type = 'button'; button.className = 'cue-review';
      button.textContent = options.reviewLabel || 'Replay this shot at 0.25×'; button.onclick = options.onReview;
      container.append(button);
    }
    const source = doc.createElement('p'); source.className = 'small cue-source';
    source.textContent = `Scorer wording: “${cue?.sentence || options.sentence}”`;
    container.append(source);
    return cue;
  }

  const api = {PHASES, parseCue, plainCue, reviewTip, summariseCues, renderCueCard};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.CourtVisionFormCues = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
