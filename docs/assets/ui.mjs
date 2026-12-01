export const models = {
  conventional: 'Conventional', ses: 'Exponential smoothing',
  ridge_standard: 'Ridge', ridge_stockout: 'Stockout-aware ridge',
  boost_standard: 'LightGBM', boost_stockout: 'Stockout-aware LightGBM',
};

export const number = (value, digits = 3) => value == null ? '—' : Number(value).toLocaleString(
  'en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits },
);
export const pct = (value, digits = 2) => value == null ? '—' : number(value * 100, digits) + '%';
export const signed = (value, digits = 2) => value == null ? '—' :
  (value > 0 ? '+' : value < 0 ? '−' : '') + pct(Math.abs(value), digits);
export const get = id => document.getElementById(id);
export const say = (id, value) => { get(id).textContent = value; };

export function node(tag, value, className) {
  const element = document.createElement(tag);
  if (value != null) element.textContent = value;
  if (className) element.className = className;
  return element;
}

export function table(id, caption, headers, rows) {
  const region = node('div', null, 'table-wrap');
  region.tabIndex = 0;
  region.setAttribute('role', 'region');
  region.setAttribute('aria-label', caption);
  const view = node('table');
  view.append(node('caption', caption));
  const head = node('tr');
  headers.forEach((value, i) => {
    const cell = node('th', value, i > 0 ? 'numeric' : '');
    cell.scope = 'col';
    head.append(cell);
  });
  view.append(node('thead'));
  view.tHead.append(head);
  const body = view.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((value, i) => {
      const cell = node(i === 0 ? 'th' : 'td', value, i > 0 ? 'numeric' : '');
      if (i === 0) cell.scope = 'row';
      tr.append(cell);
    });
  }
  region.append(view);
  get(id).replaceChildren(region);
}

export function select(id, entries, value) {
  const input = get(id);
  input.replaceChildren(...entries.map(([key, label]) => new Option(label, key)));
  if (entries.some(([key]) => String(key) === String(value))) input.value = value;
}

export function policy(id) {
  if (id === 'static_base_stock') return 'Static base stock';
  if (id === 'constant_order') return 'Constant order';
  const [method, model] = id.split('__');
  const label = {
    residual: 'grouped residual', pooled: 'pooled residual', empirical: 'historical empirical',
    direct: 'direct quantile', unbuffered: 'point order', buffered: 'common buffer',
  }[method] ?? method;
  const family = method === 'direct' ? (model === 'stockout' ? models.boost_stockout : models.boost_standard) :
    (models[model] ?? model);
  return family + ' · ' + label;
}

export const regime = id => {
  const [base, variant] = id.split('|');
  if (variant !== 'complete') return {
    empty_start: 'Boundary · empty starting stock', incoming_day_1: 'Boundary · initial receipt',
    last_3_days_runoff: 'Boundary · final three days without orders',
    terminal_holding: 'Boundary · extra terminal holding',
  }[variant];
  if (base === 'l1-r1-b4') return 'Primary · lead 1 / review 1 / shortage 4';
  const [, lead, review, shortage] = base.match(/^l(\d+)-r(\d+)-b(\d+)$/);
  return 'Lead ' + lead + ' / review ' + review + ' / shortage ' + shortage;
};

export async function load(filename) {
  const response = await fetch(new URL('./data/' + filename + '.json', import.meta.url));
  if (!response.ok) throw new Error('Could not load ' + filename);
  return response.json();
}

export function officialTable(id, official, metric = 'wape', names = Object.keys(models)) {
  table(id, 'Official benchmark on the common eligibility mask', ['Model', 'WAPE', 'Signed WPE', 'MAE', 'MSE'],
    [...names].sort((a, b) => official.metrics[a][metric] - official.metrics[b][metric]).map(model => {
      const m = official.metrics[model];
      return [models[model], pct(m.wape), signed(m.wpe), number(m.mae), number(m.mse)];
    }));
}

export function pointTable(id, caption, data, names = Object.keys(models)) {
  table(id, caption, ['Model', 'WAPE', 'Signed WPE', 'MAE', 'MSE', 'Cases'],
    [...names].sort((a, b) => data[a].wape - data[b].wape).map(model => {
      const m = data[model];
      return [models[model], pct(m.wape), signed(m.wpe), number(m.mae), number(m.mse), number(m.cases, 0)];
    }));
}

export function probabilityTable(id, data, caption) {
  table(id, caption, ['Method', 'Cases', 'Mean pinball', '80% interval coverage', 'Mean width', 'Interval score', 'Crossing'],
    Object.keys(data).sort((a, b) => data[a].mean_pinball - data[b].mean_pinball).map(arm => {
      const m = data[arm];
      const name = arm.startsWith('raw__') ? policy(arm.slice(5)) + ' (raw)' : policy(arm);
      return [name, number(m.cases, 0), number(m.mean_pinball), pct(m.interval_coverage), number(m.interval_width),
        number(m.interval_score), pct(m.crossing_rate)];
    }));
}
