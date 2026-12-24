/* 新做法的纸上账户（一半股票一半分散等，site/sim.js）的测试：用随机生成的行情跑两年多，检查记账对不对。运行：node scripts/test_mix.js */
"use strict";
const assert = require("assert"), path = require("path");
require(path.join(__dirname, "..", "site", "sim.js"));
const Sim = globalThis.Sim;
let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, gauss = () => Math.sqrt(-2 * Math.log(rnd() || 1e-9)) * Math.cos(6.283 * rnd());
const STK = Array.from({ length: 40 }, (_, i) => "sh60" + String(1000 + i)), ETF = ["sh518880", "sh513500", "sh511010"];
const px = Object.fromEntries([...STK.map((c) => [c, 5 + 20 * rnd()]), ["sh518880", 7.5], ["sh513500", 2.6], ["sh511010", 140]]), fac = Object.fromEntries([...STK, ...ETF].map((c) => [c, 1]));
const T0 = { names: {}, fac: Object.fromEntries([...STK, ...ETF].map((c) => [c, [["2026-01-01", 1]]])), days: [] };
let d = new Date(Date.UTC(2026, 11, 24));
for (let i = 0; i < 620; i++) {
  const day = d.toISOString().slice(0, 10), q = {};
  for (const c of [...STK, ...ETF]) {
    const vol = c === "sh511010" ? 0.001 : ETF.includes(c) ? 0.012 : 0.02, o = px[c] * (1 + 0.3 * vol * gauss()), cl = o * (1 + vol * gauss() + (c === "sh518880" ? 0.0015 : 0));
    if (i === 150 && c === "sh513500") { fac[c] = 2; T0.fac[c].push([day, 2]); q[c] = [o / 2, cl / 2]; px[c] = cl / 2; continue; }           // 标普 ETF 一拆二
    q[c] = [o, cl]; px[c] = cl;
    if (i === 40 && c === STK[3]) q[c].push(4);
  }
  const shut = i >= 200 && i < 260, list = STK.slice(Math.floor(i / 20) % 25).slice(0, 15);
  T0.days.push({ d: day, i, idx: 4000, sig: { A: i % 9 === 0 ? [STK[(i * 7) % 40], STK[(i * 11) % 40]] : [], FD: shut ? ["清仓"] : list, SP: list, ML: list, ETF }, px: q });
  do d.setUTCDate(d.getUTCDate() + 1); while ([0, 6].includes(d.getUTCDay()));
}
const T = Sim.join([T0]), rules = { A: { name: "A", take_profit: 0.2, max_days: 60 }, FD: { name: "FD", keep_mult: 3 }, SP: { name: "SP", keep_mult: 3 }, ML: { name: "ML", keep_mult: 3 }, ETF: { name: "ETF", fixed: ETF, any_lot: ["sh511010"] }, BD: { name: "BD", fixed: ["sh511010"], any_lot: ["sh511010"] } };
const o = { commission: 0.00025, stamp_tax: 0.0005, slippage: 0.001, keep_rank: 9, rebalance_months: 12, min_fee: 5, afford: true, boards: { gem: false, star: false } }, start = T.days[0].d;
const SPLIT = { A: 0.25, FD: 0.25, ETF: 0.5 }, cap = 50000, upto = (n) => ({ ...T, days: T.days.slice(0, n) }), run = (n, parts = { A: 3, FD: 3, ETF: 3 }, split = SPLIT) => Sim.run(upto(n), cap, start, parts, rules, { ...o, split });

// 第一天：只下单；第二天：三只 ETF 都买到，每只大约六分之一；国债可以买不足 100 份
let r = run(1);
assert.deepStrictEqual(r.parts.ETF.buys.map((x) => x.code), ETF);
assert(Sim.sizes(r.parts.ETF, r.rules.ETF, o).every((x) => x.shares > 0 && Math.abs(x.amt - cap / 6) < 800));
r = run(2);
assert.strictEqual(r.parts.ETF.pos.length, 3);
r.parts.ETF.pos.forEach((p) => { assert(Math.abs(p.cost - cap / 6) < 800, `${p.code} ${p.cost}`); assert(p.shares % (p.code === "sh511010" ? 1 : 100) === 0); });
assert(r.parts.ETF.pos.find((p) => p.code === "sh511010").shares < 100);
// ETF 部分的净值 = 份数 × 价格 + 现金（自己重算一遍，中间有一次一拆二）
r = run(240);
const hand = r.parts.ETF.pos.reduce((t, p) => t + p.shares * T.days[239].px[p.code][1] * (p.code === "sh513500" ? 2 : 1), r.parts.ETF.cash);
assert(Math.abs(hand - r.parts.ETF.nav[239][1] * r.parts.ETF.capital) < 0.01);
assert.strictEqual(r.transfers.length + r.parts.ETF.closed.length, 0, "不到 12 个月不该动");
// 防火门：关了第二天全卖光，关着的时候不买，开了再买回来
for (const n of [202, 230, 259]) assert.strictEqual(run(n).parts.FD.pos.length, 0, `第 ${n} 天应该空仓`);
assert(run(200).parts.FD.pos.length === 3 && run(262).parts.FD.pos.length === 3);
assert(run(202).parts.FD.closed.some((x) => /防火门/.test(x.exit_reason)));
assert(!run(230).parts.FD.skipped.some((x) => x.code === "清仓"));
// 每天：几份加起来等于总数，现金不为负，净值没有凭空跳动
let prev = null;
for (let n = 1; n <= 620; n += 1) {
  const y = run(n), sum = Object.values(y.parts).reduce((t, b) => t + b.nav[b.nav.length - 1][1] * b.capital, 0);
  Object.values(y.parts).forEach((b) => assert(b.cash > -1e-6));
  assert(Math.abs(sum - y.equity) < 0.01, `第 ${n} 天 ${sum} ${y.equity}`);
  if (prev) assert(Math.abs(y.equity / prev - 1) < 0.09);
  prev = y.equity;
}
// 满 12 个月恢复比例：黄金涨得多，ETF 超过一半，卖一点、把钱转给股票那两份
r = run(620);
const due = T.days.findIndex((x) => x.d >= Sim.addMonths(start, 12)), w = (n) => { const y = run(n); return y.parts.ETF.nav[y.parts.ETF.nav.length - 1][1] * y.parts.ETF.capital / y.equity; };
assert(r.transfers.length > 0 && Math.abs(Object.entries(r.transfers[0]).filter(([k]) => k !== "date").reduce((t, [, v]) => t + v, 0)) < 0.01);
assert(r.parts.ETF.closed.every((x) => x.exit === "恢复比例"));
assert(w(due) > 0.53 && Math.abs(w(due + 3) - 0.5) < 0.02, `恢复前 ${w(due).toFixed(3)}，之后 ${w(due + 3).toFixed(3)}`);
// 反过来：只有国债的一半跟不上股票时，等股票那边有现金再转；买国债不看一手
r = run(620, { A: 3, FD: 3, BD: 1 }, { A: 0.25, FD: 0.25, BD: 0.5 });
assert(r.parts.BD.pos.length >= 1 && r.parts.BD.pos.every((p) => p.code === "sh511010"));
// 机器选股、A 加简单做法：和普通账户同一套规则
r = run(100, { ML: 10 }, null); assert(r.parts.ML.pos.length === 10 && !r.combo);
r = run(100, { A: 5, SP: 5 }, null); assert(r.combo && Math.abs(r.parts.A.nav[0][1] - 1) < 1e-12 && r.parts.SP.pos.length === 5);
// 缺 ETF 行情的那天不买，有了再买；名单还没算出来时（没有 ML）不买也不卖
const U = Sim.join([{ ...T0, days: T0.days.slice(0, 5).map((x, i) => (i < 3 ? { ...x, sig: { ...x.sig, ML: undefined }, px: Object.fromEntries(Object.entries(x.px).filter(([c]) => c !== "sh518880")) } : x)) }]);
r = Sim.run(U, cap, start, { A: 3, FD: 3, ETF: 3 }, rules, { ...o, split: SPLIT });
assert.strictEqual(r.parts.ETF.pos.length, 3);
assert.strictEqual(Sim.run(U, cap, start, { ML: 10 }, rules, o).parts.ML.pos.length, 10);
console.log(`新账户测试通过（恢复比例前 ETF 占 ${(100 * w(due)).toFixed(0)}%，之后 ${(100 * w(due + 3)).toFixed(0)}%）`);
