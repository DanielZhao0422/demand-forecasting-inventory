import { get, load, node, number, officialTable, pct, pointTable, policy, probabilityTable, say, signed, table } from './ui.mjs';

function divergence(wape, loss) {
  const scale = Math.max(Math.abs(wape), Math.abs(loss)) * 1.1;
  const bars = [['Forecast error (WAPE)', wape, 'good'], ['Unbuffered order loss', loss, 'bad']];
  get('divergence').replaceChildren(...bars.map(([label, delta, tone]) => {
    const row = node('div');
    const text = node('div', null, 'diverge-label');
    text.append(node('span', label), node('strong', signed(delta), tone + '-text'));
    const track = node('div', null, 'track');
    track.setAttribute('aria-hidden', 'true');
    const bar = node('span', null, tone);
    const width = Math.abs(delta) / scale * 66;
    bar.style.insetInlineStart = (delta < 0 ? 30 - width : 30) + '%';
    bar.style.width = width + '%';
    track.append(bar);
    row.append(text, track);
    return row;
  }));
}

function metric(value, label, detail) {
  const tile = node('div');
  tile.append(node('strong', value), node('span', label), node('small', detail));
  return tile;
}

function render(data) {
  const { aligned, historical, buffered, grouped, sequential, ridge_features: ridge, boost_features: boost } =
    data.headlines;
  const official = data.official;
  const best = official.metrics.boost_stockout;
  const reference = official.metrics.conventional;
  const base = data.sequential[data.primary_scenario];
  const conventional = base.policies.pooled__conventional;
  const candidate = base.policies.residual__boost_stockout;
  divergence(aligned.relative_delta, data.aligned_loss_delta);
  get('hero-note').prepend(number(aligned.cases, 0) + ' cases. ');
  get('highlights').append(
    metric(pct(-data.official_delta) + ' lower', 'Official forecast error', 'Stockout-aware LightGBM vs. conventional'),
    metric(pct(-grouped.relative_delta) + ' lower', 'Isolated order loss', 'Grouped residual LightGBM vs. pooled conventional'),
    metric(number(base.paths, 0), 'Common inventory paths', '13 operating scenarios and four boundary checks'),
  );
  const wapeInterval = historical.uncertainty.absolute_interval.map(v => number(v * 100));
  say('history-summary', 'Stockout-aware ridge reduced pooled daily WAPE from ' + pct(historical.reference) +
    ' to ' + pct(historical.candidate) + ' on ' + number(historical.cases, 0) + ' matched observations (' +
    number(historical.distinct_series, 0) + ' series). The paired 95% difference interval was [' +
    wapeInterval.join(', ') + '] percentage points on those fixed dates.');
  pointTable('history-table', 'Pooled historical daily forecasts', data.historical['daily-pooled']);
  table('horizon-table', 'WAPE by daily offset',
    ['Offset', 'Conventional', 'Stockout-aware ridge', 'Stockout-aware LightGBM', 'Common cases'],
    Array.from({ length: 7 }, (_, index) => {
      const block = data.historical['day-' + (index + 1)];
      return [index + 1, pct(block.conventional.wape), pct(block.ridge_stockout.wape),
        pct(block.boost_stockout.wape), number(block.conventional.cases, 0)];
    }));
  say('ablation', 'Compared within each architecture on identical daily support, stockout features reduced WAPE by ' +
    pct(-ridge.relative_delta) + ' relative for ridge and ' + pct(-boost.relative_delta) + ' for LightGBM.');
  say('official-summary', 'Stockout-aware LightGBM scored ' + pct(best.wape) + ' WAPE versus ' +
    pct(reference.wape) + ' conventional. Each forecast had ' + number(best.required, 0) + ' required pair-dates. ' +
    number(best.scored, 0) + ' observations across ' + number(official.scored_series, 0) +
    ' series passed the organizer’s prior-sales and zero daytime stockout mask. Full reference parity passed using the original sealed forecasts.');
  officialTable('official-table', official);
  say('buffer-summary', 'In the prespecified 4:1 experiment, stockout-aware ridge with the same additive buffer raised mean loss ' +
    pct(buffered.relative_delta) + ', from ' + number(buffered.reference) + ' to ' + number(buffered.candidate) +
    ' across ' + number(buffered.cases, 0) + ' common three-day cases.');
  say('group-summary', 'Grouped-residual stockout-aware LightGBM reduced mean loss ' + pct(-grouped.relative_delta) +
    ', from ' + number(grouped.reference) + ' to ' + number(grouped.candidate) +
    '. This practical contrast changes model family, stockout inputs and uncertainty method.');
  probabilityTable('probability-table', data.probability['protection-3'], 'Three-day cumulative calibration');
  table('sequential-table', 'Primary operating scenario', ['Policy', 'Mean normalized cost', 'Simulated fill'],
    [['pooled__conventional', conventional], ['residual__boost_stockout', candidate]]
      .map(([label, m]) => [policy(label), number(m.mean_cost, 6), pct(m.fill)]));
  const interval = sequential.uncertainty.relative_interval;
  say('sequential-note', 'The estimated mean cost change was ' + signed(sequential.relative_delta) +
    ' (paired 95% interval ' + signed(interval[0]) + ' to ' + signed(interval[1]) + '). Simulated fill rose by ' +
    number((candidate.fill - conventional.fill) * 100, 2) + ' percentage points across ' + number(base.paths, 0) +
    ' paths. The cost interval includes small decreases and increases.');
}

load('results').then(render).catch(() => {
  get('data-error').hidden = false;
  say('data-error', 'The verified result file could not be loaded. Open this site using the documented local HTTP preview.');
  say('divergence', 'Verified result file unavailable.');
});
