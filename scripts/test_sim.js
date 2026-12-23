/* 按任意金额重算纸上账户（site/sim.js）的测试，和 Python 记账程序逐日核对。
   运行：python scripts/sim_replay.py /tmp/sim.json && node scripts/test_sim.js /tmp/sim.json */
"use strict";
const assert = require("assert"), fs = require("fs"), path = require("path");
require(path.join(__dirname, "..", "site", "sim.js"));
const Sim = globalThis.Sim, J = JSON.parse(fs.readFileSync(process.argv[2], "utf8")), P = J.plan, T = Sim.join([J.tape]);
const base = { commission: P.commission, stamp_tax: P.stamp_tax, slippage: P.slippage, keep_rank: P.keep_rank, rebalance_months: P.rebalance_months };
const big = { ...base, min_fee: 0, afford: false, boards: { gem: true, star: true } }, small = { ...base, min_fee: P.min_fee, afford: true, boards: { gem: false, star: false } };
let bad = 0, worst = 0;
function same(tag, b, y) {
  const gap = Math.max(...y.nav.map((r, i) => Math.abs(r[1] - (b.nav[i] || [])[1]))), first = y.nav.findIndex((r, i) => !(Math.abs(r[1] - (b.nav[i] || [])[1]) < 1e-9));
  worst = Math.max(worst, gap);
  const e = [];
  if (b.nav.length !== y.nav.length || first >= 0) e.push(`净值从 ${(y.nav[first] || [])[0]} 起不同，最大差 ${gap}`);
  if (Math.abs(b.cash - y.cash) > 0.01) e.push(`现金 ${b.cash} / ${y.cash}`);
  if (Math.abs(b.fees - y.fees) > 0.01) e.push(`手续费 ${b.fees} / ${y.fees}`);
  if (JSON.stringify(b.pos.map((p) => [p.code, p.shares])) !== JSON.stringify(y.pos)) e.push("持仓不同");
  if (b.closed.length !== y.n || Math.abs(b.closed.reduce((t, x) => t + x.pnl, 0) - y.pnl) > 0.5) e.push(`平仓 ${b.closed.length} / ${y.n}`);
  if (b.buys.map((s) => s.code).join() !== y.buys.join() || b.sells.map((s) => s.code).join() !== y.sells.join()) e.push("明天的单子不同");
  if (Math.min(b.skipped.length, 200) !== y.skipped) e.push(`没成交 ${b.skipped.length} / ${y.skipped}`);
  if (e.length) bad++;
  console.log(`${e.length ? "✗" : "✓"} ${tag}：${y.nav.length} 天，平仓 ${y.n} 笔${e.length ? "  " + e.join("；") : ""}`);
}
const day0 = T.days[0].d;
for (const k of ["JS", "DL", "AN", "SP", "A", "B", "C"]) {
  same(`100 万 ${k}`, Sim.run(T, J.caps.big, day0, { [k]: Sim.slotsOf(P.rules[k], J.caps.big) }, P.rules, big).parts[k], J.books[k]);
  same(`2 万 ${k}`, Sim.run(T, J.caps.small, day0, { [k]: Sim.slotsOf(P.rules[k], J.caps.small) }, P.rules, small).parts[k], J.books["S." + k]);
}
const two = (s) => ({ DL: s.DL, AN: s.AN });
for (const [ck, cap, slots, o] of [["MX", J.caps.big, P.big_slots, big], ["S.MX", J.caps.small, P.small_slots, small], ["M2", J.caps.big, two(P.big_slots), big], ["S.M2", J.caps.small, two(P.small_slots), small]]) {
  const r = Sim.run(T, cap, day0, slots, P.rules, o), y = J.combos[ck];
  Object.keys(slots).forEach((k) => same(`组合 ${ck} 的 ${k}`, r.parts[k], J.books[`${ck}.${k}`]));
  const gap = Math.max(...y.nav.map((v, i) => Math.abs(v[1] - r.nav[i][1])));
  if (gap > 1e-9 || r.transfers.length !== y.transfers) bad++;
  console.log(`${gap > 1e-9 || r.transfers.length !== y.transfers ? "✗" : "✓"} 组合 ${ck} 净值最大差 ${gap.toExponential(1)}，拉平 ${r.transfers.length} / ${y.transfers} 次`);
}
// 任意金额、任意起始日都不出错：不超支、只数不超、权限对
let seed = 3; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
for (let i = 0; i < 150; i++) {
  const cap = Math.round(3000 * 10 ** (rnd() * 3)), start = T.days[Math.floor(rnd() * T.days.length)].d, o = { ...small, boards: { gem: cap >= 1e5, star: cap >= 5e5 } };
  const z = rnd(), parts = z < 0.4 ? (cap >= P.switch_at ? P.big_slots : P.small_slots) : z < 0.7 ? { SP: Sim.slotsOf(P.rules.SP, cap) } : { A: 5 }, r = Sim.run(T, cap, start, parts, P.rules, o);
  assert.strictEqual(r.start, start);
  Object.entries(r.parts).forEach(([k, b]) => {
    assert(b.cash > -1e-6 && b.pos.length <= parts[k]);
    b.pos.concat(b.closed).forEach((p) => { const bd = Sim.board(p.code); assert((bd !== "gem" || o.boards.gem) && (bd !== "star" || o.boards.star) && p.shares % 100 === 0); });
    const sz = Sim.sizes(b, r.rules[k], o); assert(sz.every((s) => s.shares >= 0 && s.shares % 100 === 0));
  });
}
console.log(bad ? `${bad} 项不一致` : `全部一致，净值最大误差 ${worst.toExponential(1)}；随机 150 种金额和起始日通过`);
process.exit(bad ? 1 : 0);
