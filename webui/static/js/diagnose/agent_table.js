import { esc, fmtFixed, fmtSigned, isNum, NONE } from "../format.js";
import { Agents } from "../episode/encoding.js";
import { bindTips, IntervalStrip } from "../ui/charts.js";

export class Student {
  static TABLE = [[1, 12.706], [2, 4.303], [3, 3.182], [4, 2.776], [5, 2.571], [6, 2.447], [7, 2.365], [8, 2.306], [9, 2.262], [10, 2.228], [12, 2.179], [15, 2.131], [20, 2.086], [25, 2.06], [30, 2.042], [40, 2.021], [60, 2.0], [120, 1.98]];

  static quantile(df) {
    if (df < 1) return null;
    const table = Student.TABLE;
    if (df >= table[table.length - 1][0]) return 1.96 + (table[table.length - 1][1] - 1.96) * (table[table.length - 1][0] / df);
    const upper = table.findIndex(([at]) => at >= df);
    const [d1, t1] = table[upper];
    if (d1 === df || upper === 0) return t1;
    const [d0, t0] = table[upper - 1];
    return t0 + (t1 - t0) * ((1 / df - 1 / d0) / (1 / d1 - 1 / d0));
  }

  static interval(values) {
    const n = values.length;
    const mean = n ? values.reduce((sum, value) => sum + value, 0) / n : null;
    if (n < 2) return { mean, low: null, high: null, n };
    const sd = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1));
    const half = Student.quantile(n - 1) * (sd / Math.sqrt(n));
    return { mean, low: mean - half, high: mean + half, n };
  }

  static around(mean, sem, n) {
    if (!isNum(sem) || n < 2) return { low: null, high: null };
    const half = Student.quantile(n - 1) * sem;
    return { low: mean - half, high: mean + half };
  }
}

export class AgentTable {
  static BASELINE = "greedy_insertion";

  static MIN = 96;

  static MAX = { brief: 360, full: 300 };

  static present(report) {
    return Agents.NAMES.filter((key) => report.agents[key]);
  }

  static separable(paired) {
    return Boolean(paired) && (paired.low > 0 || paired.high < 0);
  }

  static render(container, report, { set = "full", tail = "" } = {}) {
    container.innerHTML = AgentTable.html(report, { set, tail, width: AgentTable.MIN, compact: false });
    const wrapper = container.querySelector(".atable");
    const table = wrapper.querySelector("table");
    table.style.width = "max-content";
    const spare = wrapper.clientWidth - table.offsetWidth;
    table.style.width = "";
    if (spare < 0) container.innerHTML = AgentTable.html(report, { set, tail, width: 120, compact: true });
    else container.innerHTML = AgentTable.html(report, { set, tail, width: Math.round(Math.min(AgentTable.MAX[set], AgentTable.MIN + spare / 2)), compact: false });
    bindTips(container);
  }

  static rows(report) {
    return AgentTable.present(report).map((key) => {
      const agent = report.agents[key];
      const { low, high } = Student.around(agent.mean_return, agent.sem_return, agent.episodes);
      return { key, label: Agents.label(key), style: Agents.style(key), mean: agent.mean_return, lo: low, hi: high, n: agent.episodes };
    });
  }

  static pairedRows(report) {
    return AgentTable.present(report).filter((key) => report.agents[key].paired).map((key) => {
      const paired = report.agents[key].paired;
      return { key, label: `${Agents.label(key)} minus greedy insertion`, style: Agents.style(key), mean: paired.mean, lo: paired.low, hi: paired.high, n: paired.n };
    });
  }

  static html(report, { set, tail, width, compact }) {
    const returnRows = AgentTable.rows(report);
    const pairedRows = AgentTable.pairedRows(report);
    const returnStrip = IntervalStrip.scale(returnRows, width, false);
    const pairedStrip = pairedRows.length ? IntervalStrip.scale(pairedRows, width, true) : null;
    const full = set === "full";
    const cell = (strip, figures) => (compact ? `<td class="atable__strip">${strip}<div class="atable__under">${figures}</div></td>` : `<td class="atable__strip" style="width:${width + 12}px">${strip}</td><td class="num atable__value">${figures}</td>`);

    const body = returnRows.map((row) => {
      const agent = report.agents[row.key];
      const paired = agent.paired;
      const pairedRow = pairedRows.find((entry) => entry.key === row.key);
      const separable = AgentTable.separable(paired);
      const interval = isNum(row.lo) ? `95% interval ${fmtSigned(row.lo)} to ${fmtSigned(row.hi)}` : "one scenario, no interval";
      const cells = [`<td class="atable__agent">${Agents.chip(row.key)}</td>`];
      cells.push(cell(IntervalStrip.cell(row, returnStrip), `<b data-hint="${interval}" data-hint-title="Mean return">${fmtSigned(row.mean)}</b>`));
      cells.push(paired ? cell(IntervalStrip.cell(pairedRow, pairedStrip), `<b class="${separable ? (paired.mean > 0 ? "gain" : "loss") : "muted"}" data-hint="${separable ? "separable" : "not separable"}: 95% interval ${fmtSigned(paired.low)} to ${fmtSigned(paired.high)}" data-hint-title="${esc(Agents.label(row.key))} minus greedy insertion, paired">${fmtSigned(paired.mean)}</b>`) : cell("", `<span class="faint">baseline</span>`));
      if (full) {
        cells.push(paired ? `<td class="num" data-hint="Scenarios where ${esc(Agents.label(row.key))} is ahead of, level with and behind greedy insertion">${paired.wins} / ${paired.ties} / ${paired.losses}</td>` : `<td class="num faint">${NONE}</td>`);
        cells.push(`<td class="num">${fmtFixed(agent.mean_route_hours, 2)}</td>`);
        cells.push(`<td class="num">${fmtFixed(agent.mean_unassigned, 2)}</td>`);
        cells.push(`<td class="num">${row.key === "vroom_joint" ? `<span class="faint">reference</span>` : fmtSigned(agent.mean_gap_pct, 1)}</td>`);
      }
      if (tail) cells.push(`<td class="atable__tail"></td>`);
      return `<tr data-agent="${esc(row.key)}">${cells.join("")}</tr>`;
    }).join("");

    const strip = (title, hint, axis) => `<th class="atable__strip"${compact ? "" : ' colspan="2"'} data-hint="${hint}"><span>${title}</span><small>pts</small><div class="atable__axis">${axis}</div></th>`;
    const heads = ["<th>Agent</th>"];
    heads.push(strip("Return", "Mean episode return with its 95% interval", IntervalStrip.axis(returnStrip)));
    heads.push(strip("Vs greedy insertion", "Agent minus greedy insertion on the same scenarios, paired, 95% interval", pairedStrip ? IntervalStrip.axis(pairedStrip) : ""));
    if (full) {
      heads.push(`<th class="num" data-hint="Wins / ties / losses against greedy insertion">W / T / L</th>`);
      heads.push(`<th class="num" data-hint="Mean travel time of the final plan">Route<small>h</small></th>`);
      heads.push(`<th class="num" data-hint="Mean jobs left unassigned per scenario">Unassigned<small>jobs</small></th>`);
      heads.push(`<th class="num" data-hint="Route hours over the VROOM joint plan, mean per scenario">Gap<small>%</small></th>`);
    }
    if (tail) heads.push(`<th class="atable__tail">${tail}</th>`);

    return `
      <div class="dtable dtable--static atable atable--${set}${compact ? " atable--compact" : ""}">
        <table>
          <thead><tr>${heads.join("")}</tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>`;
  }

  static info(report) {
    const meta = report.meta;
    return `<p class="atable__foot">One row per agent on the same ${meta.episodes} held-out scenarios, seeds ${meta.seed} to ${meta.seed + meta.episodes - 1}. Return is minus the route hours minus ${fmtFixed(meta.reward.unassigned_penalty, 1)} per unassigned job, in points; higher is better.</p><p class="atable__foot">Return interval: mean plus or minus the Student t quantile times the standard error. Vs greedy insertion: the agent's return minus greedy insertion's on the same scenario, with a 95% Student t interval; it is not separable when the interval contains 0. W / T / L counts the scenarios the agent wins, ties and loses.</p><p class="atable__foot">Gap: route hours over those of the VROOM joint plan, in percent, averaged over scenarios. An agent that leaves jobs unassigned drives less, so read the gap next to unassigned.</p>`;
  }
}
