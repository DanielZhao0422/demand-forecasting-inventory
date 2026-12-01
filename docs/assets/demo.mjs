import { criticalFractile, orderTarget, retrospectiveLoss, simulate } from './decision.mjs';
import { plot } from './plot.mjs';
import { get, load, models, node, number, officialTable, pct, pointTable, policy, probabilityTable,
  regime, say, select, signed, table } from './ui.mjs';

const value = id => get(id).value;
const read = id => Number(value(id));
const option = (n, label = n) => [String(n), String(label)];
const watch = (ids, update) => ids.forEach(id => get(id).addEventListener('change', update));
const ink = '#333847', violet = '#5946c0', green = '#19715d', rusty = '#ac4b48';
const ratios = [[1, '1:1'], [2, '2:1'], [4, '4:1']];
const mainArms = ['pooled__conventional', 'residual__boost_stockout'];

function session(results, samples) {
  const { series, buffers } = samples;
  const levels = results.levels;
  const activeSeries = () => series[read('series')];
  const scenarios = Object.keys(results.sequential);
  const scenariosList = [results.primary_scenario, ...scenarios.filter(id => id !== results.primary_scenario)]
    .map(id => [id, regime(id)]);

  function renderForecast() {
    const item = activeSeries();
    const origin = value('origin');
    const path = [...item.history, ...item.observed];
    const originIndex = path.findIndex(row => row[0] === origin);
    const records = path.slice(originIndex - 14, originIndex + read('days'));
    const model = value('family') + '_' + value('features');
    const seriesName = models[model];
    const predicted = (key, day) => day < 14 ? null : item.daily[origin][day - 13][key];
    const lines = [
      { label: 'Recorded sales', color: ink, values: records.map(row => row[1]) },
      { label: 'Conventional', color: green, dash: '6 3', values: records.map((_, i) => predicted('conventional', i)) },
      { label: seriesName, color: violet, values: records.map((_, i) => predicted(model, i)) },
    ];
    say('series-note', 'Prior 28 days: mean ' + number(item.mean28, 2) + ', ' + pct(item.flag_share28, 0) +
      ' flagged days, ' + pct(item.zero_share28, 0) + ' recorded zero-sales days.');
    plot('forecast-chart', { title: 'Daily normalized sales and precomputed point forecasts',
      dates: records.map(row => row[0]), lines, flags: records.map(row => row[2] > 0) });
    table('forecast-table', 'Daily sales, observations and point forecasts',
      ['Date', 'Sales', 'Flagged hours', 'Conventional', seriesName], records.map((row, i) =>
        [row[0], number(row[1]), row[2], number(predicted('conventional', i)), number(predicted(model, i))]));
  }

  function orderMethods(model) {
    const base = [['point', 'Point forecast'], ['buffered', 'Common buffer'], ['residual', 'Grouped residual']];
    if (model === 'conventional') base.push(['pooled', 'Pooled residual'], ['empirical', 'Historical empirical']);
    if (model.startsWith('boost_')) base.push(['direct', 'Direct cumulative quantile']);
    return base;
  }

  function orderSummary(values) {
    get('opt-summary').replaceChildren(...values.map(([label, metric]) => {
      const block = node('div');
      block.append(node('span', label), node('strong', metric));
      return block;
    }));
  }

  function renderOptimizer() {
    const item = activeSeries();
    const origin = value('origin');
    const h = read('protection');
    const overage = read('overage'), shortage = read('shortage'), ratio = shortage / overage;
    const tau = criticalFractile(overage, shortage);
    const model = value('order-model'), method = value('order-method');
    const input = item.cumulative[origin][h];
    const issueIndex = item.observed.findIndex(row => row[0] === origin);
    const later = item.observed.slice(issueIndex, issueIndex + h);
    const observed = later.length === h ? later.reduce((total, row) => total + row[1], 0) : null;
    const options = orderMethods(model);
    const buffer = buffers[h]?.[ratio];
    const quantities = new Map();
    let rejection = '';
    for (const [key] of options) {
      try {
        quantities.set(key, orderTarget(input, model, key, levels, overage, shortage, buffer));
      } catch (error) {
        if (key === method) rejection = error.message;
      }
    }
    say('opt-context', item.label + ' · ' + origin + ' · ' + h + '-day cumulative target · normalized units');
    orderSummary([['Point forecast', number(input.point[model])], ['Critical fractile', pct(tau, 1)],
      ['Recommended quantity', number(quantities.get(method))]]);
    say('opt-note', rejection || ('The order uses the archived forecast and selected penalties. ' +
      (observed == null ? 'A complete realized window is unavailable.' :
        'Recorded total was ' + number(observed) + '. The table shows retrospective loss for that one outcome.')));
    table('opt-table', 'Alternative orders for ' + models[model],
      ['Policy', 'Quantity', 'Excess', 'Shortfall', 'Retrospective loss'], options.map(([key, label]) => {
        const quantity = quantities.get(key);
        const loss = quantity != null && observed != null ? retrospectiveLoss(quantity, observed, overage, shortage) : {};
        return [label, number(quantity), number(loss.excess), number(loss.short), number(loss.loss)];
      }));
    const distributions = options.filter(([key]) => !['point', 'buffered'].includes(key));
    table('quantiles', h + '-day cumulative distributions', ['Method', ...levels.map(q => pct(q, 1)), '80% interval'],
      distributions.map(([key, label]) => {
        const suffix = key === 'direct' ? model.split('_')[1] : model;
        const quantiles = input.q[key + '__' + suffix];
        return [label, ...quantiles.map(v => number(v)), number(quantiles[0]) + ' to ' + number(quantiles.at(-1))];
      }));
  }

  const contrasts = {
    aligned: ['Same-case WAPE and point loss', 'unbuffered__boost_stockout', 'unbuffered__conventional'],
    buffered: ['Common buffer · stockout-aware ridge vs. conventional', 'buffered__ridge_stockout', 'buffered__conventional'],
    practical: ['Grouped LightGBM vs. pooled conventional', 'residual__boost_stockout', 'pooled__conventional'],
    calibrated: ['Grouped residual vs. point · stockout-aware ridge', 'residual__ridge_stockout', 'unbuffered__ridge_stockout'],
    grouping: ['Grouped vs. pooled · conventional', 'residual__conventional', 'pooled__conventional'],
    direct: ['Direct vs. grouped · stockout-aware LightGBM', 'direct__stockout', 'residual__boost_stockout'],
  };

  function renderContrast() {
    const key = value('comparison'), ratio = value('contrast-ratio');
    const [, candidate, reference] = contrasts[key];
    const block = results.isolated['3|u' + ratio];
    const a = block.policies[candidate], b = block.policies[reference];
    const record = block.comparisons[candidate + '|' + reference];
    const rows = [['Mean order loss', number(a.mean_loss), number(b.mean_loss),
      signed(record?.relative_delta ?? (a.mean_loss / b.mean_loss - 1))]];
    if (key === 'aligned') {
      const aligned = results.headlines.aligned;
      rows.unshift(['WAPE · exploratory', pct(aligned.candidate), pct(aligned.reference), signed(aligned.relative_delta)]);
    }
    if (record) {
      const range = record.uncertainty?.absolute_interval;
      say('contrast-note', number(a.cases, 0) + ' matched three-day cases. ' +
        (key === 'practical' ? 'This comparison changes model family, stockout inputs and calibration. ' : '') +
        (key === 'buffered' && ratio === '4' ? 'Prespecified controlled primary contrast. ' : 'Registered comparison. ') +
        (range ? 'Paired 95% absolute loss interval [' + range.map(v => number(v, 4)).join(', ') + '].' : ''));
    } else {
      say('contrast-note', number(a.cases, 0) + ' identical three-day cases. Same-case WAPE is exploratory. ' +
        'Loss comes from the retained unbuffered arms at the selected penalty.');
    }
    rows.push(['Mean overage penalty', number(a.mean_overage_penalty), number(b.mean_overage_penalty), '—'],
      ['Mean shortage penalty', number(a.mean_underage_penalty), number(b.mean_underage_penalty), '—']);
    table('contrast-table', contrasts[key][0], ['Measure', 'Candidate', 'Reference', 'Relative change'], rows);
  }

  function renderReplay() {
    const item = activeSeries();
    const id = value('replay-scenario');
    const arm = value('replay-policy'), reference = value('replay-reference');
    const selected = results.sequential[id];
    const { lead, review, holding, shortage } = selected.scenario;
    const variant = id.split('|')[1];
    const a = simulate(item, selected, variant, arm, levels, buffers);
    const b = simulate(item, selected, variant, reference, levels, buffers);
    const dates = item.observed.map(row => row[0]);
    say('replay-setting', item.label + ' series. Lead ' + lead + ', review every ' + review +
      ' day(s), holding ' + holding + ', shortage ' + shortage + ', direct protection ' + (lead + review) + ' days.');
    plot('replay-chart', { title: 'Illustrative inventory trajectory, quantities on the normalized scale',
      dates, warmup: 7, flags: a.ledger.lost.map(v => v > 0), flagLabel: 'Stock exhausted',
      lines: [
        { label: 'Closing stock', color: violet, values: a.ledger.closing },
        { label: 'Orders', color: green, dash: '6 3', values: a.ledger.orders },
        { label: 'Arrivals', color: '#a66a19', dash: '3 3', values: a.ledger.receipts },
        { label: 'Recorded sales proxy', color: ink, values: item.observed.map(row => row[1]) },
        { label: 'Fulfilled', color: rusty, dash: '6 2', values: a.ledger.fulfilled },
      ] });
    table('replay-summary', 'Selected series only · 35 scored days', ['Policy', 'Mean cost', 'Total cost',
      'Holding', 'Shortage', 'Simulated fill', 'Unfilled proxy'], [[arm, a], [reference, b]].map(([key, run]) => {
      const m = run.score;
      return [policy(key), number(m.mean_cost), number(m.total_cost), number(m.holding_cost),
        number(m.shortage_cost), pct(m.fill), number(m.lost)];
    }));
    const fields = ['opening', 'receipts', 'position', 'orders', 'fulfilled', 'lost', 'closing'];
    table('ledger', 'Daily ledger for ' + policy(arm), ['Date', 'Opening', 'Arrivals', 'Position',
      'Orders', 'Fulfilled', 'Unfilled', 'Closing'], dates.map((day, i) =>
      [day + (i < 7 ? ' · warm-up' : ''), ...fields.map(field => number(a.ledger[field][i]))]));
    say('pipeline', 'Terminal outstanding quantity: ' + number(a.score.terminal_pipeline) +
      '. Terminal closing stock: ' + number(a.score.terminal_stock) + '.' +
      (variant === 'terminal_holding' ? ' Total cost includes the extra terminal charge.' : ''));
  }

  const cost = (block, id) => block.policies[id].terminal_adjusted_total / block.scored_series_days;

  function renderAggregate() {
    const id = value('aggregate-scenario'), reference = value('aggregate-reference');
    const block = results.sequential[id], sort = value('aggregate-sort');
    const benchmark = cost(block, reference), states = block.policies;
    say('aggregate-note', number(block.paths, 0) + ' matched paths · ' +
      number(block.scored_series_days, 0) + ' scored series-days per policy. ' +
      (id.endsWith('terminal_holding') ? 'Costs and ranks include the terminal charge.' :
        'Holding and shortage columns show mean component costs per scored day.'));
    const arms = Object.keys(states).sort((a, b) =>
      sort === 'cost' ? cost(block, a) - cost(block, b) : (states[b].fill ?? -1) - (states[a].fill ?? -1));
    table('aggregate-table', regime(id), ['Policy', 'Mean cost', 'Cost vs. reference', 'Paired 95% relative interval',
      'Simulated fill', 'Holding', 'Shortage'], arms.map(arm => {
      const score = states[arm], delta = cost(block, arm) / benchmark - 1;
      const direct = block.comparisons[arm + '|' + reference]?.uncertainty?.relative_interval;
      return [policy(arm), number(cost(block, arm), 4), signed(delta), direct ? direct.map(v => signed(v)).join(' to ') : '—',
        pct(score.fill), number(score.holding_cost / score.cases), number(score.shortage_cost / score.cases)];
    }));
  }

  function renderMetrics() {
    const key = value('metrics-set');
    get('official-sort').disabled = key !== 'official';
    if (key === 'official') {
      officialTable('metric-table', results.official, value('official-sort'), results.models);
    } else if (key.startsWith('calibration:')) {
      const h = key.split(':')[1];
      probabilityTable('metric-table', results.probability['protection-' + h], h + '-day cumulative calibration');
    } else {
      pointTable('metric-table', 'Historical ' + key.replace('-', ' '), results.historical[key], results.models);
    }
  }

  select('series', series.map((item, i) => option(i, item.label)), 0);
  select('origin', Object.keys(series[0].daily).map(day => option(day)), Object.keys(series[0].daily)[0]);
  select('family', [['boost', 'LightGBM'], ['ridge', 'Ridge']], 'boost');
  select('days', [1, 2, 3, 4, 5, 6, 7].map(i => option(i, i + ' days')), 7);
  select('order-model', Object.entries(models), 'boost_stockout');
  select('order-method', orderMethods('boost_stockout'), 'residual');
  select('protection', [1, 2, 3, 4, 5, 7].map(i => option(i, i + ' days')), 3);
  select('overage', [1, 2, 4, 9].map(i => option(i)), 1);
  select('shortage', [1, 2, 4, 9].map(i => option(i)), 4);
  select('comparison', Object.entries(contrasts).map(([id, choice]) => [id, choice[0]]), 'aligned');
  select('contrast-ratio', ratios, 4);
  select('replay-scenario', scenariosList, results.primary_scenario);
  select('aggregate-scenario', scenariosList, results.primary_scenario);
  const arms = Object.keys(results.sequential[results.primary_scenario].policies).map(id => [id, policy(id)]);
  select('replay-policy', arms, mainArms[1]);
  select('replay-reference', arms, mainArms[0]);
  select('aggregate-reference', arms, mainArms[0]);
  select('metrics-set', [['official', 'Official benchmark'], ...Object.keys(results.historical).map(key =>
    [key, 'Historical · ' + key.replace('-', ' ')]), ...Object.keys(results.probability).map(key =>
    ['calibration:' + key.split('-')[1], 'Calibration · ' + key.split('-')[1] + '-day total'])], 'official');
  const official = results.official.metrics.conventional;
  say('benchmark-note', 'The July 14–20, 2025 official benchmark scored ' + number(official.scored, 0) +
    ' of ' + number(official.required, 0) + ' required forecasts per model. Historical results use the separate June 2–July 13 episode.');
  table('all-scenarios', 'Lowest cost in each setting', ['Scenario', 'Lowest-cost policy', 'Mean cost', 'Simulated fill'],
    scenariosList.map(([id, label]) => {
      const block = results.sequential[id], best = block.minimum_cost_policies;
      return [label, best.map(policy).join(' / '), number(cost(block, best[0]), 4), pct(block.policies[best[0]].fill)];
    }));
  watch(['series'], () => { renderForecast(); renderOptimizer(); renderReplay(); });
  watch(['origin'], () => { renderForecast(); renderOptimizer(); });
  watch(['family', 'features', 'days'], renderForecast);
  watch(['order-model'], () => {
    select('order-method', orderMethods(value('order-model')), value('order-method'));
    renderOptimizer();
  });
  watch(['order-method', 'protection', 'overage', 'shortage'], renderOptimizer);
  watch(['comparison', 'contrast-ratio'], renderContrast);
  watch(['replay-scenario', 'replay-policy', 'replay-reference'], renderReplay);
  watch(['aggregate-scenario', 'aggregate-reference', 'aggregate-sort'], renderAggregate);
  watch(['metrics-set', 'official-sort'], renderMetrics);
  [renderForecast, renderOptimizer, renderContrast, renderReplay, renderAggregate, renderMetrics].forEach(render => render());
  get('loading').hidden = true;
  get('modules').hidden = false;
  if (location.hash && get(location.hash.slice(1))) get(location.hash.slice(1)).scrollIntoView();
}

Promise.all([load('results'), load('examples')]).then(([results, samples]) => session(results, samples)).catch(error => {
  get('loading').hidden = true;
  get('error').hidden = false;
  say('error', 'The lab could not load. Use the documented local HTTP preview. ' + error.message);
});
