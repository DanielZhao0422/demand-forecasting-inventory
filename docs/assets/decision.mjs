const nonnegative = value => Number.isFinite(value) && value >= 0;
const sum = values => values.reduce((total, value) => total + value, 0);

export function criticalFractile(overage, shortage) {
  if (![overage, shortage].every(v => Number.isFinite(v) && v > 0)) {
    throw new RangeError('Use positive finite penalties.');
  }
  // Division by the larger value keeps the calculation finite for large inputs.
  return shortage >= overage ? 1 / (1 + overage / shortage) : (shortage / overage) / (1 + shortage / overage);
}

export function orderTarget(issued, model, method, levels, overage, shortage, buffer) {
  const tau = criticalFractile(overage, shortage);
  const point = issued?.point[model];
  if (!nonnegative(point)) throw new RangeError('This target was not issued.');
  if (method === 'point') return point;
  if (method === 'buffered') {
    if (!nonnegative(buffer)) throw new RangeError('No common buffer was registered for this ratio.');
    return point + buffer;
  }
  const index = levels.findIndex(level => Math.abs(level - tau) <= 1e-12);
  if (index === -1) throw new RangeError('The requested quantile was not issued. Choose a supported penalty ratio.');
  const name = method === 'direct' ? 'direct__' + model.split('_')[1] : method + '__' + model;
  const value = issued.q[name]?.[index];
  if (!nonnegative(value)) throw new RangeError('This forecast and uncertainty method were not issued together.');
  return value;
}

export function retrospectiveLoss(quantity, observed, overage, shortage) {
  criticalFractile(overage, shortage);
  if (![quantity, observed].every(nonnegative)) throw new RangeError('Missing or invalid order or realized quantity.');
  const excess = Math.max(0, quantity - observed);
  const short = Math.max(0, observed - quantity);
  return { excess, short, loss: overage * excess + shortage * short };
}

export function replay(demand, targets, initial, scenario, options = {}) {
  const { lead, review, holding, shortage } = scenario;
  const { incoming = [], runoff = 0, warmup = 7, constant = false, terminalHolding = false } = options;
  const days = demand.length;
  criticalFractile(holding, shortage);
  if (!Number.isInteger(lead) || lead < 0 || !Number.isInteger(review) || review < 1 ||
      !Number.isInteger(runoff) || runoff < 0 || runoff > days ||
      !Number.isInteger(warmup) || warmup < 0 || warmup >= days ||
      targets.length !== days || ![initial, ...demand, ...targets, ...incoming].every(nonnegative)) {
    throw new RangeError('Invalid replay parameters or incomplete canonical path.');
  }
  const fields = ['opening', 'receipts', 'position', 'orders', 'fulfilled', 'lost', 'closing'];
  const ledger = Object.fromEntries(fields.map(field => [field, []]));
  const pipeline = Array(Math.max(days + Math.max(lead, 1), incoming.length)).fill(0);
  incoming.forEach((value, i) => { pipeline[i] = value; });
  let stock = initial;
  let outstanding = sum(incoming);

  for (let t = 0; t < days; t++) {
    const opening = stock;
    let arrival = pipeline[t];
    outstanding -= arrival;
    const position = opening + arrival + Math.max(outstanding, 0);
    const order = t % review === 0 && t < days - runoff ?
      (constant ? targets[t] : Math.max(0, targets[t] - position)) : 0;
    if (lead === 0) arrival += order;
    else {
      pipeline[t + lead] += order;
      outstanding += order;
    }
    const filled = Math.min(opening + arrival, demand[t]);
    stock = opening + arrival - filled;
    const values = [opening, arrival, position, order, filled, demand[t] - filled, stock];
    fields.forEach((field, i) => ledger[field].push(values[i]));
  }
  ledger.terminal_pipeline = pipeline.slice(days);
  const lost = sum(ledger.lost.slice(warmup));
  const fulfilled = sum(ledger.fulfilled.slice(warmup));
  const holdingCost = sum(ledger.closing.slice(warmup)) * holding;
  const shortageCost = lost * shortage;
  const terminalCharge = terminalHolding ? holding * stock : 0;
  return { ledger, score: {
    cases: days - warmup, holding_cost: holdingCost, shortage_cost: shortageCost,
    total_cost: holdingCost + shortageCost + terminalCharge,
    mean_cost: (holdingCost + shortageCost) / (days - warmup),
    fill: lost + fulfilled > 0 ? fulfilled / (lost + fulfilled) : null,
    lost, fulfilled, terminal_stock: stock, terminal_pipeline: sum(ledger.terminal_pipeline),
  } };
}

export function simulate(series, scenarioBlock, variant, arm, levels, buffers) {
  const { scenario } = scenarioBlock;
  const horizon = scenario.lead + scenario.review;
  const [rule, submodel] = arm.split('__');
  const method = rule === 'unbuffered' ? 'point' : rule;
  const model = rule === 'direct' ? 'boost_' + submodel : submodel;
  const ratio = scenario.shortage / scenario.holding;
  const demand = series.observed.map(row => row[1]);
  const targets = series.observed.map(([day]) => {
    if (arm === 'static_base_stock') return series.mean28 * horizon;
    if (arm === 'constant_order') return series.mean28 * scenario.review;
    return orderTarget(series.cumulative[day]?.[horizon], model, method, levels,
      scenario.holding, scenario.shortage, buffers[horizon]?.[ratio]);
  });
  return replay(demand, targets, variant === 'empty_start' ? 0 : 2 * series.mean28, scenario, {
    incoming: variant === 'incoming_day_1' ? [series.mean28] : [],
    runoff: variant === 'last_3_days_runoff' ? 3 : 0,
    terminalHolding: variant === 'terminal_holding', constant: arm === 'constant_order',
  });
}
