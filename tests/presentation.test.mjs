import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { criticalFractile, orderTarget, replay, retrospectiveLoss, simulate } from '../docs/assets/decision.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf-8'));
const folder = 'docs/assets/data/';
const data = read(folder + 'results.json');
const manifest = read(folder + 'manifest.json');
const samples = read(folder + 'examples.json');
const python = read('outputs/verification/browser-parity.json');
const close = (a, b) => assert.ok(Math.abs(a - b) <= 1e-10, a + ' differs from ' + b);

test('frozen aggregate and export integrity', () => {
  for (const [name, spec] of Object.entries(manifest.exports)) {
    const buffer = readFileSync(folder + name);
    assert.equal(buffer.length, spec.bytes);
    assert.equal(createHash('sha256').update(buffer).digest('hex'), spec.sha256);
  }
  assert.equal(Object.keys(data.sequential).length, 17);
  assert.equal(Object.keys(data.official.metrics).length, 6);
  for (const model of Object.values(data.official.metrics)) {
    assert.equal(model.required, 70000);
    assert.equal(model.scored, 35785);
  }
  close(data.official_delta, data.official.metrics.boost_stockout.wape / data.official.metrics.conventional.wape - 1);
  assert.equal(data.headlines.aligned.cases, 121534);
  assert.equal(data.headlines.historical.cases, 443801);
  assert.equal(data.sequential[data.primary_scenario].scored_series_days, 303835);
  assert.ok(data.headlines.sequential.uncertainty.relative_interval[0] < 0);
  assert.ok(data.headlines.sequential.uncertainty.relative_interval[1] > 0);
});

test('archived daily and cumulative support and lead/review mappings', () => {
  assert.equal(samples.series.length, 5);
  for (const sample of samples.series) {
    assert.equal(sample.history.length, 28);
    assert.equal(sample.observed.length, 42);
    assert.equal(Object.keys(sample.daily).length, 6);
    assert.equal(Object.keys(sample.cumulative).length, 42);
    for (const day of sample.observed.map(row => row[0])) {
      assert.deepEqual(Object.keys(sample.cumulative[day]).map(Number), [1, 2, 3, 4, 5, 7]);
      if (sample.daily[day]) {
        assert.equal(Object.keys(sample.daily[day]).length, 7);
        for (const model of data.models) {
          close(sample.daily[day][1][model], sample.cumulative[day][1].point[model]);
        }
      }
    }
  }
});

test('exact issued quantiles, positive penalty contract and no extrapolation', () => {
  const issued = { point: { boost_stockout: 5 }, q: { direct__stockout: [2, 4, 6, 7, 8] } };
  assert.equal(criticalFractile(1, 4), .8);
  close(criticalFractile(2, 4), 2 / 3);
  assert.equal(orderTarget(issued, 'boost_stockout', 'point', data.levels, 1, 4), 5);
  assert.equal(orderTarget(issued, 'boost_stockout', 'buffered', data.levels, 1, 4, 1.5), 6.5);
  assert.equal(orderTarget(issued, 'boost_stockout', 'direct', data.levels, 1, 4), 7);
  assert.equal(orderTarget(issued, 'boost_stockout', 'direct', data.levels, 1, 9), 8);
  assert.throws(() => orderTarget(issued, 'boost_stockout', 'direct', data.levels, 2, 9), /not issued/);
  assert.throws(() => orderTarget(issued, 'boost_stockout', 'buffered', data.levels, 1, 9), /No common buffer/);
  assert.throws(() => criticalFractile(0, 4), RangeError);
  assert.deepEqual(retrospectiveLoss(5, 7, 1, 4), { excess: 0, short: 2, loss: 8 });
});

test('ledger holds total stock and demand conservation', () => {
  const demand = [2, 1, 4];
  const first = replay(demand, [3, 3, 3], 1, { lead: 1, review: 1, holding: 1, shortage: 4 }, { warmup: 0 });
  assert.deepEqual(first.ledger.orders, [2, 1, 1]);
  assert.deepEqual(first.ledger.receipts, [0, 2, 1]);
  assert.deepEqual(first.ledger.terminal_pipeline, [1]);
  assert.equal(first.score.fill, 4 / 7);
  assert.equal(first.score.total_cost, 13);
  for (const [i, d] of demand.entries()) {
    assert.equal(first.ledger.fulfilled[i] + first.ledger.lost[i], d);
    assert.equal(first.ledger.opening[i] + first.ledger.receipts[i], first.ledger.closing[i] + first.ledger.fulfilled[i]);
  }
  assert.equal(replay([0], [0], 0, { lead: 0, review: 1, holding: 1, shortage: 1 }, { warmup: 0 }).score.fill, null);
  assert.throws(() => replay([], [], 0, { lead: 0, review: 1, holding: 1, shortage: 1 }), RangeError);
});

test('JavaScript and frozen Python ledgers agree for two policies in all 17 settings', () => {
  const cases = python.replay;
  assert.equal(cases.length, 34);
  for (const item of cases) {
    const variant = item.scenario.split('|')[1];
    const live = simulate(samples.series[0], data.sequential[item.scenario], variant, item.policy, data.levels, samples.buffers);
    for (const [key, expected] of Object.entries(item.ledger)) {
      assert.equal(live.ledger[key].length, expected.length);
      expected.forEach((value, i) => close(live.ledger[key][i], value));
    }
    for (const key of ['holding_cost', 'shortage_cost', 'total_cost', 'mean_cost', 'fill', 'terminal_pipeline']) {
      close(live.score[key], item.score[key]);
    }
  }
});

test('JavaScript order quantities and retrospective loss match frozen Python policies', () => {
  const cases = python.order;
  assert.equal(cases.length, 198);
  const sample = samples.series[0];
  for (const item of cases) {
    const [rule, name] = item.policy.split('__');
    const method = rule === 'unbuffered' ? 'point' : rule;
    const model = rule === 'direct' ? 'boost_' + name : name;
    const quantity = orderTarget(sample.cumulative[item.origin][item.horizon], model, method, data.levels,
      1, item.ratio, samples.buffers[item.horizon][item.ratio]);
    close(quantity, item.quantity);
    const observed = sample.observed.slice(0, item.horizon).reduce((total, row) => total + row[1], 0);
    close(observed, item.observed);
    const costs = retrospectiveLoss(quantity, observed, 1, item.ratio);
    for (const key of ['loss', 'short', 'excess']) close(costs[key], item[key]);
  }
});
