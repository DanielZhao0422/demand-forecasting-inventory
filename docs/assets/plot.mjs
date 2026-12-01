import { get, node, number } from './ui.mjs';

const namespace = 'http://www.w3.org/2000/svg';
function svgNode(tag, attrs, value) {
  const element = document.createElementNS(namespace, tag);
  for (const [key, attr] of Object.entries(attrs)) element.setAttribute(key, attr);
  if (value != null) element.textContent = value;
  return element;
}

export function plot(id, { title, dates, lines, flags = [], flagLabel = 'Stockout flag', warmup = 0 }) {
  const holder = get(id);
  const frame = node('div', null, 'plot');
  const W = 740, H = 265, left = 47, right = 706, top = 21, bottom = 226;
  const topValue = Math.max(.001, ...lines.flatMap(line => line.values.filter(v => v != null))) * 1.055;
  const x = index => left + index * (right - left) / Math.max(1, dates.length - 1);
  const y = value => bottom - (value / topValue) * (bottom - top);
  const svg = svgNode('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': title });
  if (warmup) {
    const edge = x(warmup - .5);
    svg.append(svgNode('rect', { x: left, y: top, width: edge - left, height: bottom - top, fill: '#eeedf7' }));
    svg.append(svgNode('text', { x: left + 4, y: top + 13, fill: '#4f3eb3' }, 'Warm-up'));
  }
  for (let i = 0; i <= 4; i++) {
    const value = topValue * i / 4;
    svg.append(svgNode('line', { x1: left, x2: right, y1: y(value), y2: y(value), stroke: '#e2e3e0' }));
    svg.append(svgNode('text', { x: left - 6, y: y(value) + 4, 'text-anchor': 'end', fill: 'currentColor' },
      number(value, topValue < 5 ? 1 : 0)));
  }
  const interval = Math.ceil((dates.length - 1) / 6);
  dates.forEach((date, i) => {
    if ((i % interval === 0 && dates.length - i > interval / 2) || i === dates.length - 1) {
      svg.append(svgNode('text', { x: x(i), y: H - 12, 'text-anchor': 'middle', fill: 'currentColor' }, date.slice(5)));
    }
    if (flags[i]) {
      const d = 'M' + (x(i) - 3) + ',' + (bottom + 5) + 'h6l-3,6z';
      svg.append(svgNode('path', { d, fill: '#99424b' }));
    }
  });
  for (const line of lines) {
    let path = '';
    let active = false;
    line.values.forEach((value, i) => {
      if (value == null) { active = false; return; }
      path += (active ? 'L' : 'M') + x(i) + ',' + y(value);
      active = true;
    });
    svg.append(svgNode('path', { d: path, fill: 'none', stroke: line.color, 'stroke-width': 2,
      'stroke-dasharray': line.dash ?? '', 'vector-effect': 'non-scaling-stroke' }));
    const finite = line.values.reduce((indices, value, i) => {
      if (value != null) indices.push(i);
      return indices;
    }, []);
    if (finite.length === 1) {
      const [i] = finite;
      svg.append(svgNode('circle', { cx: x(i), cy: y(line.values[i]), r: 4, fill: line.color }));
    }
  }
  const cursor = svgNode('line', { y1: top, y2: bottom, stroke: '#606274', 'stroke-dasharray': '3 3',
    'aria-hidden': 'true', visibility: 'hidden' });
  svg.append(cursor);
  const legend = node('div', null, 'legend');
  for (const entry of [...lines, ...(flags.some(Boolean) ? [{ label: flagLabel, color: '#99424b', dash: true }] : [])]) {
    const text = node('span', entry.label);
    text.style.setProperty('--series', entry.color);
    if (entry.dash) text.style.setProperty('--pattern', 'dashed');
    legend.append(text);
  }
  const tooltip = node('p', 'Choose a date to inspect the values.', 'chart-tooltip');
  const picker = node('input');
  picker.type = 'range';
  picker.min = 0; picker.max = dates.length - 1; picker.value = dates.length - 1;
  picker.setAttribute('aria-label', 'Inspect chart date');
  const update = index => {
    picker.value = index;
    cursor.setAttribute('visibility', 'visible');
    cursor.setAttribute('x1', x(index));
    cursor.setAttribute('x2', x(index));
    const text = dates[index] + ' · ' + lines.filter(line => line.values[index] != null)
      .map(line => line.label + ' ' + number(line.values[index], 2)).join(' · ');
    tooltip.textContent = text + (flags[index] ? ' · ' + flagLabel : '');
    picker.setAttribute('aria-valuetext', tooltip.textContent);
  };
  svg.addEventListener('pointermove', event => {
    const bounds = svg.getBoundingClientRect();
    const position = (event.clientX - bounds.left) / bounds.width * W;
    const fraction = Math.max(0, Math.min(1, (position - left) / (right - left)));
    update(Math.round((dates.length - 1) * fraction));
  });
  picker.addEventListener('input', () => update(Number(picker.value)));
  update(dates.length - 1);
  frame.append(svg, legend, picker, tooltip);
  holder.replaceChildren(frame);
}
