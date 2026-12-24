/* 持仓页计算（site/plan.js）的测试。运行：node scripts/test_plan.js
   加参数 replay.json 时，另外和 Python 记账程序逐日对照（文件由 scripts/plan_replay.py 生成）。 */
"use strict";
const assert = require("assert");
const fs = require("fs");
const path = require("path");
require(path.join(__dirname, "..", "site", "plan.js"));
const P = globalThis.Plan;

const plan = { small_slots: { JS: 3, DL: 3, AN: 2 }, big_slots: { JS: 5, DL: 5, AN: 3 }, switch_at: 100000, min_fee: 5, industry_warn: 0.4, pause_drawdown: 0.25,
  take_profit: 0.25, js_days: 60, dl_days: 10, commission: 0.00025, stamp_tax: 0.0005, slippage: 0.001 };
const dates = [];
for (let t = Date.UTC(2026, 8, 1); dates.length < 90; t += 864e5) { const d = new Date(t); if (d.getUTCDay() % 6) dates.push(d.toISOString().slice(0, 10)); }
const row = (price, industry = "", o = {}) => ({ price, prev_close: price, fac: 1, industry, name: "", ...o });
function mk(over = {}) {
  const px = { sh600016: row(3.48, "银行"), sh601288: row(7.42, "银行"), sz001979: row(7.95, "房地产"), sz001289: row(13.85, "公用事业"), sh601857: row(12.57, "石油石化"),
    sz300750: row(20, "电力设备"), sh688001: row(15, "电子"), sh600519: row(1530, "食品饮料"), sh600001: row(10, "钢铁"), sh600002: row(11, "钢铁"), sh600003: row(12, "钢铁"), sh600004: row(9, "钢铁"), ...(over.px || {}) };
  const day = over.day || dates[40];
  return { plan, mode: "close", date: day, dates, last: { day, JS: ["sh600016", "sh601288", "sz001979"], DL: [], AN: ["sz001289", "sh601857", "sh601288"], ...(over.last || {}) }, get: (c) => px[c], nextRebalance: "2027-01-15", ...(over.D || {}) };
}
const pos = (code, strat, cost, shares, i, o = {}) => ({ code, strat, cost, shares, buy_date: dates[i], fac: 1, fee: 5, ...o });
const tests = {
  "2 万本金：买 8 只的配置，股数按整手和最低佣金算"() {
    const D = mk(), S = P.newState(20000, D.last.day), t = P.todo(S, [], D);
    assert.deepStrictEqual(t.buys.map((b) => [b.strat, b.code, b.shares]), [["AN", "sz001289", 200], ["AN", "sh601857", 200], ["JS", "sh600016", 600], ["JS", "sh601288", 200], ["JS", "sz001979", 200]]);
    assert(Math.abs(t.reserve.DL - 20000 / 3) < 1e-6);
    t.buys.forEach((b) => { assert(b.max * b.shares * 1.001 + 5 <= t.A.parts[b.strat].per + 1e-6); assert(b.max >= b.px); });
  },
  "10 万以上买 13 只；同一只股票只买一份，先给压舱石"() {
    const D = mk(), S = P.newState(150000, D.last.day), t = P.todo(S, [], D);
    assert.deepStrictEqual(t.buys.filter((b) => b.strat === "AN").map((b) => b.code), ["sz001289", "sh601857", "sh601288"]);
    assert.deepStrictEqual(t.buys.filter((b) => b.strat === "JS").map((b) => b.code), ["sh600016", "sz001979"]);
    assert(t.notes.some((x) => x.code === "sh601288" && x.strat === "JS"));
  },
  "买完以后没有事做"() {
    const D = mk(); let H = []; const S = P.newState(20000, dates[39]);
    P.todo(S, H, D).buys.forEach((b) => { H = P.buy(S, H, D, { code: b.code, strat: b.strat, px: b.px, shares: b.shares, date: dates[41] }); });
    const t = P.todo(S, H, D);
    assert.strictEqual(t.buys.length + t.sells.length, 0);
    assert(Math.abs(t.A.eq - (20000 - 25)) < 1e-6);
  },
  "静水回踩：25% 止盈、60 个交易日到期；刚买的不卖"() {
    const D = mk({ px: { sh600001: row(12.5), sh600002: row(12.49), sh600003: row(10) }, day: dates[70] }), S = P.newState(20000, dates[0]);
    const H = [pos("sh600001", "JS", 10, 200, 60), pos("sh600002", "JS", 10, 200, 60), pos("sh600003", "JS", 10, 200, 11)];
    assert.deepStrictEqual(P.todo(S, H, D).sells.map((x) => x.code), ["sh600001", "sh600003"]);
    assert.strictEqual(P.heldDays(H[2], dates[70], D), 60);
    assert.strictEqual(P.todo(S, [pos("sh600003", "JS", 10, 200, 12)], D).sells.length, 0);
    assert.strictEqual(P.todo(S, [pos("sh600001", "JS", 5, 200, 71)], D).sells.length, 0);
  },
  "停牌：持仓按停牌前的价格算，不按成本；到期了提示复牌后再卖；名单里停牌的不买"() {
    const h = { halt: true }, D = mk({ px: { sh600001: row(8, "钢铁", h), sh601857: row(12.57, "石油石化", h) }, day: dates[70] }), S = P.newState(20000, dates[0]);
    const t = P.todo(S, [pos("sh600001", "JS", 10, 200, 11)], D);
    assert(Math.abs(t.A.parts.JS.un - (-400 - 5)) < 1e-9);
    assert(t.sells.length === 1 && /复牌后再卖/.test(t.sells[0].why));
    assert(!t.buys.some((b) => b.code === "sh601857") && t.notes.some((x) => x.code === "sh601857" && /停牌/.test(x.why)));
  },
  "分红除权后按复权算涨幅"() {
    const D = mk({ px: { sh600001: row(12, "", { fac: 1.05 }) }, day: dates[70] }), S = P.newState(20000, dates[0]), p = pos("sh600001", "JS", 10, 200, 60);
    assert(Math.abs(P.value(p, D).ret - 0.26) < 1e-9);
    assert.strictEqual(P.todo(S, [p], D).sells.length, 1);
  },
  "独立思考：满 10 个交易日卖；没卖完不开新一轮；同一天可以分几次记"() {
    const L = { DL: ["sh600001", "sh600002", "sh600003", "sh600004"], JS: [], AN: [] }, S = P.newState(20000, dates[0]);
    assert.strictEqual(P.todo(S, [pos("sh600519", "DL", 10, 100, 40)], mk({ day: dates[49], last: L })).sells.length, 1);
    assert.strictEqual(P.todo(S, [pos("sh600004", "DL", 10, 100, 41)], mk({ day: dates[49], last: L })).buys.length, 0);
    const t = P.todo(S, [pos("sh600001", "DL", 10, 200, 50)], mk({ day: dates[49], last: L }));
    assert.deepStrictEqual(t.buys.map((b) => b.code), ["sh600002", "sh600003"]);
  },
  "独立思考买不到就换后面的；静水回踩买不到当天就空着"() {
    const D = mk({ last: { DL: ["sh600001", "sh600002", "sh600003", "sh600004"], AN: [], JS: ["sh600016", "sh601288", "sz001979", "sh600519"] } }), S = P.newState(20000, dates[0]);
    S.skip = { day: D.last.day, items: [{ side: "buy", code: "sh600002", strat: "DL" }, { side: "buy", code: "sh600016", strat: "JS" }] };
    const b = P.todo(S, [], D).buys;
    assert.deepStrictEqual(b.filter((x) => x.strat === "DL").map((x) => x.code), ["sh600001", "sh600003", "sh600004"]);
    assert.deepStrictEqual(b.filter((x) => x.strat === "JS").map((x) => x.code), ["sh601288", "sz001979"]);
  },
  "压舱石没买到：当天空着，不换成名单里的下一只"() {
    const D = mk({ last: { JS: [] } }), S = P.newState(20000, dates[0]);
    S.skip = { day: D.last.day, items: [{ side: "buy", code: "sz001289", strat: "AN" }] };
    assert.deepStrictEqual(P.todo(S, [], D).buys.map((x) => x.code), ["sh601857"]);
    D.last.day = D.date = dates[41];
    assert.deepStrictEqual(P.todo(S, [], D).buys.map((x) => x.code), ["sz001289", "sh601857"]);
  },
  "压舱石：调仓后不在名单里就卖，并买进新的"() {
    const D = mk({ last: { JS: [], AN: ["sh600001", "sh601857", "sh601288"] } }), S = P.newState(20000, dates[0]);
    const t = P.todo(S, [pos("sz001289", "AN", 13, 200, 10), pos("sh601857", "AN", 12, 200, 10)], D);
    assert.deepStrictEqual(t.sells.map((x) => x.code), ["sz001289"]);
    assert.deepStrictEqual(t.buys.map((x) => x.code), ["sh600001"]);
  },
  "没权限的板块、一手太贵的不买；开了权限就能买；科创板 200 股起"() {
    const D = mk({ last: { JS: ["sz300750", "sh688001", "sh600519", "sh600001"], AN: [] } }), S = P.newState(20000, dates[0]);
    let t = P.todo(S, [], D);
    assert.deepStrictEqual(t.buys.map((b) => b.code), ["sh600001"]);
    assert.strictEqual(t.notes.length, 3);
    S.gem = S.star = true;
    t = P.todo(S, [], D);
    assert.deepStrictEqual(t.buys.map((b) => b.code), ["sz300750", "sh600001"]);            // 科创板一手 200 股 3000 元，超过每只 2222 元
  },
  "已有的规则外股票不重复买，也不给卖出建议"() {
    const D = mk(), S = P.newState(20000, dates[0]), H = [pos("sh600016", null, 9, 100, 1)];
    const t = P.todo(S, H, D);
    assert(!t.buys.some((b) => b.code === "sh600016"));
    assert.strictEqual(t.sells.length, 0);
    assert.strictEqual(t.A.eq, 20000);
  },
  "数据过期或回撤超过 25%：不列买入，卖出照常"() {
    const D = mk({ day: dates[70], px: { sh600001: row(13) } }), S = P.newState(20000, dates[0]), H = [pos("sh600001", "JS", 10, 200, 60)];
    let t = P.todo(S, H, D, { stale: true });
    assert.strictEqual(t.buys.length, 0); assert.strictEqual(t.blocked, "stale"); assert.strictEqual(t.sells.length, 1);
    S.hist = [[dates[60], 20000, 20000, 1], [dates[70], 14900, 20000, 0.745]];
    t = P.todo(S, H, D);
    assert.strictEqual(t.blocked, "drawdown"); assert(t.held_back.length > 0);
    S.ack = dates[70];
    assert.strictEqual(P.todo(S, H, D).blocked, null);
  },
  "盘中看的是昨收，不是实时价"() {
    const D = mk({ day: dates[70], px: { sh600001: { price: 13, prev_close: 12, fac: 1, industry: "" } }, D: { mode: "intraday", date: dates[71] } }), S = P.newState(20000, dates[0]);
    assert.strictEqual(P.todo(S, [pos("sh600001", "JS", 10, 200, 60)], D).sells.length, 0);
    assert.strictEqual(P.record(S, [], D), false);
  },
  "净值记录：加钱不算赚钱"() {
    const S = P.newState(20000, dates[0]);
    P.record(S, [], mk({ day: dates[40] }));
    P.setCap(S, 30000);
    P.record(S, [], mk({ day: dates[41] }));
    assert.deepStrictEqual(S.hist.map((x) => x[3]), [1, 1]);
    assert(Math.abs(S.share.JS - 10000) < 1e-9);
    assert.strictEqual(P.record(S, [], mk({ day: dates[41] })), false);
    assert.strictEqual(P.record(S, [], mk({ day: dates[40] })), false);
  },
  "记卖出：部分卖出、盈亏扣手续费，总资产对得上"() {
    const D = mk({ px: { sh600001: row(12) } }), S = P.newState(20000, dates[0]);
    let H = P.buy(S, [], D, { code: "sh600001", strat: "JS", px: 10, shares: 400, date: dates[20] });
    H = P.sell(S, H, D, { code: "sh600001", px: 12, shares: 100, date: dates[40] });
    assert.strictEqual(H[0].shares, 300);
    assert(Math.abs(P.accounts(S, H, D).eq - (20000 + 800 - 5 - 5 - 0.6)) < 0.02);
    H = P.sell(S, H, D, { code: "sh600001", px: 12, shares: 300, date: dates[40] });
    assert.strictEqual(H.length, 0);
    assert(Math.abs(P.accounts(S, H, D).cash - P.accounts(S, H, D).eq) < 1e-9);
  },
  "满一年提醒重新平分，平分后三份相等、总额不变"() {
    const D = mk({ px: { sh600001: row(20) } }), S = P.newState(30000, "2025-01-02");
    const H = [pos("sh600001", "JS", 10, 900, 10)], a = P.accounts(S, H, D).eq;
    assert.strictEqual(P.todo(S, H, D).rebalance, true);
    P.rebalance(S, H, D);
    const b = P.accounts(S, H, D);
    assert(Math.abs(b.eq - a) < 1e-6); P.KEYS.forEach((k) => assert(Math.abs(b.parts[k].eq - a / 3) < 1e-6));
    assert.strictEqual(P.todo(S, H, D).rebalance, false);
  },
  "照规则做的对照"() {
    const D = mk({ day: dates[45] }), S = P.newState(20000, dates[40]);
    const rp = (code, from, i, o = {}) => ({ code, from, buy_date: dates[i], buy_px: 10, ret: 0.1, ...o });
    const book = { positions: [rp("sh600001", "静水回踩", 41), rp("sh600002", "静水回踩", 41), rp("sh688001", "独立思考", 42)], closed: [rp("sh600003", "静水回踩", 41, { sell_date: dates[44] })] };
    const H = [pos("sh600001", "JS", 9.9, 100, 42), pos("sh600003", "JS", 10, 100, 41), pos("sh600004", "JS", 10, 100, 43)], c = P.compare(S, H, D, book);
    const st = Object.fromEntries(c.rows.map((r) => [r.code, r.st]));
    assert.deepStrictEqual(st, { sh600001: "照做", sh600002: "漏了", sh688001: "买不了", sh600003: "该卖没卖", sh600004: "规则外" });
    assert.deepStrictEqual([c.did, c.miss, c.extra, c.late], [2, 1, 1, 1]);
  },
  "随机一万次：不超支、不超只数、不重复买"() {
    let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647), codes = Array.from({ length: 40 }, (_, i) => (i % 7 ? "sh600" : i % 2 ? "sz300" : "sh688") + String(100 + i));
    for (let k = 0; k < 10000; k++) {
      const px = {}; codes.forEach((c) => { px[c] = row(+(1 + rnd() * 80).toFixed(2), "行业" + Math.floor(rnd() * 5)); });
      const pick = (n) => codes.slice().sort(() => rnd() - 0.5).slice(0, n), D = mk({ px, last: { JS: pick(6), DL: rnd() < 0.3 ? pick(20) : [], AN: pick(3) } }), S = P.newState(3000 + rnd() * 300000, dates[0]);
      S.gem = rnd() < 0.5; S.star = rnd() < 0.5;
      let H = [];
      P.todo(S, H, D).buys.forEach((b) => { if (rnd() < 0.7) H = P.buy(S, H, D, { code: b.code, strat: b.strat, px: b.px, shares: b.shares, date: dates[20 + Math.floor(rnd() * 20)] }); });
      const t = P.todo(S, H, D), A = t.A;
      assert(t.buys.reduce((x, b) => x + b.amt + b.fee, 0) <= A.cash + t.sells.reduce((x, s) => x + s.amt, 0) + 1e-6);
      P.KEYS.forEach((q) => { const sold = t.sells.filter((s) => s.strat === q).length; assert(A.parts[q].n - sold + t.buys.filter((b) => b.strat === q).length <= A.parts[q].slots); });
      const all = t.buys.map((b) => b.code).concat(H.map((p) => p.code)); assert.strictEqual(new Set(all).size, all.length);
      t.buys.forEach((b) => assert(b.shares % 100 === 0 && b.shares >= b.lot && (S.gem || P.board(b.code) !== "创业板") && (S.star || P.board(b.code) !== "科创板")));
    }
  },
};
let bad = 0;
for (const [k, f] of Object.entries(tests)) { try { f(); console.log("✓ " + k); } catch (e) { bad++; console.log("✗ " + k + "\n  " + (e.stack || e).split("\n").slice(0, 4).join("\n  ")); } }

if (process.argv[2]) {                       // 和 Python 记账程序逐日对照
  const J = JSON.parse(fs.readFileSync(process.argv[2], "utf8")), S = P.newState(J.capital, J.days[0].day);
  let diff = 0, nb = 0, ns = 0;
  J.days.forEach((x) => {                    // 每天把网页的持仓和现金设成和 Python 一样，比较当天的决定
    const get = (c) => { const r = x.px[c]; return r && { price: r[1], prev_close: r[2], fac: r[3], industry: "" }; };
    const D = { plan: J.plan, mode: "close", date: x.day, dates: J.dates, last: { day: x.day, ...x.last }, get };
    const H = []; S.closed = []; S.cap = 0;
    P.KEYS.forEach((k) => {
      const b = x.books[k]; let cost = 0;
      b.pos.forEach((p) => { H.push({ code: p[0], strat: k, cost: p[1], shares: p[2], buy_date: p[3], fac: p[4], fee: p[5] }); cost += p[1] * p[2] + p[5]; });
      S.share[k] = b.cash + cost; S.cap += S.share[k];
    });
    const t = P.todo(S, H, D);
    P.KEYS.forEach((k) => {
      const f = (l) => l.filter((y) => y.strat === k).map((y) => y.code).sort().join(), b = x.books[k];
      nb += b.buy.length; ns += b.sell.length;
      const ps = b.sell.slice().sort().join(), pb = b.buy.slice().sort().join();
      if (f(t.sells) !== ps || f(t.buys) !== pb) { diff++; if (diff <= 8) console.log("  不一致", x.day, k, "卖", f(t.sells), "|", ps, " 买", f(t.buys), "|", pb, JSON.stringify(t.notes.filter((y) => y.strat === k).map((y) => y.code + y.why))); }
    });
  });
  console.log(`逐日对照 ${J.days.length} 天、买 ${nb} 笔、卖 ${ns} 笔，决定不一致 ${diff} 处`);
}
process.exit(bad ? 1 : 0);
