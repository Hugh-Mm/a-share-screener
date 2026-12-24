/* “今天”页的计算：按本金、持仓和当天收盘定下的信号，算出该卖什么、该买什么、买多少股。
   只算不画，也不联网；网页（app.js）和测试（scripts/test_plan.js）共用。
   规则和纸上账户（screener/paper.py）一致：收盘决定、第二天开盘成交；卖法见 config.yaml 的 paper.books。

   S 本金和设置：{cap, start, share:{JS,DL,AN}, gem, star, closed:[], skip:{day,items:[]}, rebal, hist:[[day,eq,cap,idx]], ack}
   H 持仓：[{code, strat:"JS"|"DL"|"AN"|null, cost, shares, buy_date, fac, fee}]，strat 为空 = 规则外的股票，只看不管
   D 网页数据：plan（参数）、last（收盘定下的信号）、dates（交易日）、mode、get(code) -> 当天那一行 */
(function (root) {
  "use strict";
  const KEYS = ["AN", "JS", "DL"];                 // 同一只股票被几个策略选中时，排前面的先买
  const NAME = { AN: "压舱石", JS: "静水回踩", DL: "独立思考" };
  const ok = (x) => typeof x === "number" && isFinite(x);
  const board = (c) => (/^sz30[012]/.test(c) ? "创业板" : /^sh68[89]/.test(c) ? "科创板" : "主板");
  const lot = (c) => (board(c) === "科创板" ? 200 : 100);
  const limit = (c) => (board(c) === "主板" ? 0.1 : 0.2);

  /** 手续费：佣金（有最低）+ 卖出时的印花税 */
  function fee(amt, sell, P) { return Math.max(P.min_fee, amt * P.commission) + (sell ? amt * P.stamp_tax : 0); }

  /** 信号那天的收盘价：盘中更新的数据里 price 是实时价，昨收才是 */
  function closePx(r, D) { return !r ? null : D.mode === "close" ? r.price : r.prev_close; }

  function newState(cap, day) { return { v: 1, cap, start: day, share: { JS: cap / 3, DL: cap / 3, AN: cap / 3 }, gem: false, star: false, closed: [], skip: { day: null, items: [] }, rebal: day, hist: [], ack: null }; }

  /** 本金改成 cap（累计投入的总数），差额平均加到三份里 */
  function setCap(S, cap) { const d = (cap - S.cap) / 3; KEYS.forEach((k) => { S.share[k] += d; }); S.cap = cap; }

  /** 一只持仓现在值多少、赚多少（分红按再投入算） */
  function value(p, D, live) {
    const r = D.get(p.code), px = live ? (r && r.price) : closePx(r, D);
    if (!ok(px) || !ok(p.shares) || !ok(p.cost)) return { px: null, mv: ok(p.cost) && ok(p.shares) ? p.cost * p.shares : 0, un: 0, ret: null };
    const adj = ok(p.fac) && p.fac > 0 && ok(r.fac) ? r.fac / p.fac : 1;
    const mv = p.shares * px * adj;
    return { px, mv, un: mv - p.cost * p.shares - (p.fee || 0), ret: px * adj / p.cost - 1, adj };
  }

  /** 从买入那天到 day（含两端）有几个交易日 */
  function heldDays(p, day, D) { return !p.buy_date || p.buy_date > day ? 0 : D.dates.filter((d) => d >= p.buy_date && d <= day).length; }

  function slotsOf(eq, P) { return eq >= P.switch_at ? P.big_slots : P.small_slots; }

  /** 三份资金各自的情况 */
  function accounts(S, H, D, live) {
    const mine = H.filter((p) => p.strat), out = { parts: {}, rows: [] };
    KEYS.forEach((k) => { out.parts[k] = { key: k, name: NAME[k], mv: 0, un: 0, real: 0, n: 0 }; });
    mine.forEach((p) => { const v = value(p, D, live), a = out.parts[p.strat]; a.mv += v.mv; a.un += v.un; a.n++; out.rows.push({ ...p, ...v }); });
    S.closed.forEach((c) => { if (out.parts[c.strat]) out.parts[c.strat].real += c.pnl; });
    let eq = 0, cash = 0;
    KEYS.forEach((k) => { const a = out.parts[k]; a.eq = S.share[k] + a.real + a.un; a.cash = a.eq - a.mv; eq += a.eq; cash += a.cash; });
    const slots = slotsOf(eq, D.plan);
    KEYS.forEach((k) => { out.parts[k].slots = slots[k]; out.parts[k].per = out.parts[k].eq / slots[k]; });
    return { ...out, eq, cash, real: KEYS.reduce((t, k) => t + out.parts[k].real, 0), un: KEYS.reduce((t, k) => t + out.parts[k].un, 0), slots: KEYS.reduce((t, k) => t + slots[k], 0) };
  }

  /** 该不该卖；不该卖时说明什么时候卖 */
  function exitOf(p, D) {
    const day = D.last.day, P = D.plan, v = value(p, D), n = heldDays(p, day, D);
    if (p.strat === "JS") {
      const tgt = p.cost * (1 + P.take_profit) / (v.adj || 1), left = P.js_days - n;
      if (p.buy_date > day) return { sell: false, when: `收盘涨到 ${tgt.toFixed(2)} 元，或拿满 ${P.js_days} 个交易日`, n };
      if (ok(v.ret) && v.ret >= P.take_profit) return { sell: true, why: `收盘涨幅 ${(v.ret * 100).toFixed(1)}%，到了 ${P.take_profit * 100}% 的卖出线`, n };
      if (left <= 0) return { sell: true, why: `已经拿了 ${n} 个交易日，满 ${P.js_days} 天就卖`, n };
      return { sell: false, when: `收盘涨到 ${tgt.toFixed(2)} 元，或再过 ${left} 个交易日`, n };
    }
    if (p.strat === "DL") {
      const left = P.dl_days - n;
      if (p.buy_date <= day && left <= 0) return { sell: true, why: `已经拿了 ${n} 个交易日，满 ${P.dl_days} 天就卖`, n };
      return { sell: false, when: `再过 ${left} 个交易日`, n };
    }
    if (p.strat === "AN") {
      if (p.buy_date <= day && D.last.AN.length && !D.last.AN.includes(p.code)) return { sell: true, why: "调仓时已经不在压舱石名单里", n };
      return { sell: false, when: D.nextRebalance ? `${D.nextRebalance} 调仓时再看` : "调仓时再看", n };
    }
    return { sell: false, when: "", n };
  }

  /** 从最高点回撤（按每天收盘记的净值，扣掉加钱取钱的影响） */
  function drawdown(S) {
    const h = S.hist.filter((x) => !S.ack || x[0] >= S.ack);
    if (!h.length) return 0;
    return h[h.length - 1][3] / Math.max(...h.map((x) => x[3])) - 1;
  }

  /** 收盘数据出来后记一笔净值。返回 true = 有变化，需要保存 */
  function record(S, H, D) {
    const day = D.last.day;
    if (D.mode !== "close" || D.date !== day || H.some((p) => p.strat && p.buy_date > day)) return false;
    const eq = accounts(S, H, D).eq, i = S.hist.findIndex((x) => x[0] === day), prev = i >= 0 ? S.hist[i - 1] : S.hist[S.hist.length - 1];
    if ((i < 0 && prev && prev[0] > day) || (i >= 0 && i < S.hist.length - 1)) return false;        // 读到旧数据时不改写历史
    const idx = prev ? prev[3] * (eq - (S.cap - prev[2])) / prev[1] : eq / S.cap, row = [day, +eq.toFixed(2), S.cap, +idx.toFixed(6)];
    if (i >= 0) { if (JSON.stringify(S.hist[i]) === JSON.stringify(row)) return false; S.hist[i] = row; } else S.hist.push(row);
    return true;
  }

  function plusYear(d) { return `${+d.slice(0, 4) + 1}${d.slice(4)}`; }

  /** 今天要做什么。opts.stale：数据过期（不列买入） */
  function todo(S, H, D, opts = {}) {
    const day = D.last.day, P = D.plan, A = accounts(S, H, D), sells = [], buys = [], notes = [], later = [];
    const skip = S.skip && S.skip.day === day ? S.skip.items : [], skipped = (side, code) => skip.some((x) => x.side === side && x.code === code);
    const selling = new Set();
    A.rows.forEach((p) => {
      const e = exitOf(p, D);
      if (!e.sell || p.buy_date > day) return;
      if (skipped("sell", p.code)) { later.push(p.code); return; }
      selling.add(p.code);
      sells.push({ side: "sell", code: p.code, strat: p.strat, shares: p.shares, px: p.px, why: e.why + ((D.get(p.code) || {}).halt ? "；现在停牌，复牌后再卖" : ""), ret: p.ret, amt: (p.px || p.cost) * p.shares });
    });
    const dd = drawdown(S), paused = dd <= -P.pause_drawdown, blocked = opts.stale ? "stale" : paused ? "drawdown" : null;
    const have = new Set(H.map((p) => p.code)), reserve = {};
    KEYS.forEach((k) => {
      const a = A.parts[k], held = A.rows.filter((p) => p.strat === k), stay = held.filter((p) => !selling.has(p.code));
      let free = a.slots - stay.length - (k === "DL" ? 0 : skip.filter((x) => x.side === "buy" && x.strat === k).length);        // 没买到：当天空着；只有独立思考有替补
      let cash = Math.min(a.cash, Math.max(A.cash, 0)) + sells.filter((x) => x.strat === k).reduce((t, x) => t + x.amt - fee(x.amt, true, P), 0);
      const list = D.last[k] || [];
      if (k === "DL" && stay.some((p) => p.buy_date <= day)) { reserve[k] = cash; return; }        // 一轮卖完才开下一轮
      for (const c of list) {
        if (free <= 0) break;
        if (have.has(c)) {
          const h = H.find((p) => p.code === c);
          if (h.strat !== k && !selling.has(c)) notes.push({ code: c, strat: k, why: h.strat ? `${NAME[h.strat]}已经有了，只买一份` : "你已经持有，不重复买" });
          continue;
        }
        if (buys.some((b) => b.code === c)) { notes.push({ code: c, strat: k, why: `${NAME[buys.find((b) => b.code === c).strat]}也选中了，只买一份` }); continue; }
        if (skipped("buy", c)) continue;
        const r = D.get(c), px = closePx(r, D), b = board(c);
        if (!ok(px) || px <= 0) { notes.push({ code: c, strat: k, why: "没有价格" }); continue; }
        if (r.halt) { notes.push({ code: c, strat: k, why: "停牌，买不了" }); continue; }
        if ((b === "创业板" && !S.gem) || (b === "科创板" && !S.star)) { notes.push({ code: c, strat: k, why: `没有${b}权限` }); continue; }
        const per = Math.min(a.per, cash), room = per - Math.max(P.min_fee, per * P.commission), sh = Math.floor(room / (px * (1 + P.slippage)) / 100) * 100;
        if (sh < lot(c)) { notes.push({ code: c, strat: k, why: `一手要 ${Math.round(px * lot(c))} 元，超过每只的额度 ${Math.max(0, Math.round(per))} 元` }); continue; }
        const amt = sh * px;
        buys.push({ side: "buy", code: c, strat: k, shares: sh, px, amt, fee: fee(amt, false, P), max: room / sh / (1 + P.slippage), up: px * (1 + limit(c)), lot: lot(c), industry: r.industry || "" });
        cash -= amt + fee(amt, false, P);
        free--;
      }
      reserve[k] = cash;
    });
    // 行业集中度：现有的（要卖的除外）+ 准备买的
    const ind = {};
    A.rows.filter((p) => !selling.has(p.code)).forEach((p) => { const n = (D.get(p.code) || {}).industry; if (n) ind[n] = (ind[n] || 0) + p.mv; });
    buys.forEach((b) => { if (b.industry) ind[b.industry] = (ind[b.industry] || 0) + b.amt; });
    const heavy = Object.entries(ind).filter(([, v]) => v / A.eq > P.industry_warn).map(([name, v]) => ({ name, w: v / A.eq }));
    const rebalance = day >= plusYear(S.rebal);
    return { day, A, sells, buys: blocked ? [] : buys, held_back: blocked ? buys : [], blocked, dd, notes, later, reserve, heavy, rebalance };
  }

  /** 记一笔买入。同一只股票只能有一条 */
  function buy(S, H, D, t) {
    const r = D.get(t.code) || {}, amt = t.px * t.shares;
    return H.filter((p) => p.code !== t.code).concat({ code: t.code, strat: t.strat || null, cost: t.px, shares: t.shares, buy_date: t.date, fac: ok(r.fac) ? r.fac : null, fee: +fee(amt, false, D.plan).toFixed(2) });
  }

  /** 记一笔卖出（可以只卖一部分）。返回新的持仓 */
  function sell(S, H, D, t) {
    const p = H.find((x) => x.code === t.code);
    if (!p) return H;
    const n = Math.min(t.shares, p.shares), part = n / p.shares, r = D.get(p.code) || {}, amt = t.px * n, f = fee(amt, true, D.plan);
    const adj = ok(p.fac) && p.fac > 0 && ok(r.fac) ? r.fac / p.fac : 1, bf = (p.fee || 0) * part, pnl = amt * adj - f - p.cost * n - bf;
    if (p.strat) S.closed.push({ code: p.code, name: r.name || "", strat: p.strat, buy_date: p.buy_date, cost: p.cost, shares: n, sell_date: t.date, px: t.px, fee: +(f + bf).toFixed(2), pnl: +pnl.toFixed(2), ret: pnl / (p.cost * n + bf), why: t.why || "" });
    return n >= p.shares ? H.filter((x) => x.code !== t.code) : H.map((x) => (x.code === t.code ? { ...x, shares: p.shares - n, fee: +((p.fee || 0) - bf).toFixed(2) } : x));
  }

  /** 三份资金重新平分：只改记账，不买卖 */
  function rebalance(S, H, D) {
    const A = accounts(S, H, D);
    KEYS.forEach((k) => { S.share[k] = A.eq / 3 - A.parts[k].real - A.parts[k].un; });
    S.rebal = D.last.day;
  }

  /** 有没有照规则做：和同样规模的三策略组合纸上账户逐笔对照。book = 那个账户的汇总 */
  function compare(S, H, D, book) {
    if (!book) return null;
    const P = D.plan, back = Object.fromEntries(Object.entries(NAME).map(([k, v]) => [v, k])), day = D.last.day;
    const rule = book.positions.map((p) => ({ ...p, open: true })).concat(book.closed).map((p) => ({ code: p.code, name: p.name, strat: back[p.from], date: p.buy_date, px: p.buy_px, ret: p.ret, open: !!p.open, sell_date: p.sell_date || null }))
      .filter((x) => x.strat && (x.date > S.start || (x.strat === "AN" && x.open)));      // 压舱石是固定名单，中途开始也要补买
    const mine = H.filter((p) => p.strat).map((p) => ({ ...p, open: true, ret: value(p, D, true).ret })).concat(S.closed.map((c) => ({ ...c, open: false })));
    const at = (d) => { const i = D.dates.findIndex((x) => x >= d); return i < 0 ? D.dates.length : i; };
    const used = new Set(), A = accounts(S, H, D), rows = [];
    rule.sort((a, b) => (a.date < b.date ? 1 : -1)).forEach((x) => {
      const near = (m) => m.code === x.code && (m.strat === "AN" && x.strat === "AN" ? true : Math.abs(at(m.buy_date) - at(x.date)) <= 1);
      const m = mine.find((y) => !used.has(y) && near(y));
      let st = "漏了";
      if (m) { used.add(m); st = !x.open && m.open && x.sell_date <= day ? "该卖没卖" : "照做"; }
      else if (board(x.code) === "创业板" && !S.gem || board(x.code) === "科创板" && !S.star || x.px * lot(x.code) > A.parts[x.strat].per) st = "买不了";
      else if (x.date >= day) st = "等你记录";
      rows.push({ ...x, st, mine: m || null, gap: m ? x.px / m.cost - 1 : null });
    });
    const extra = mine.filter((m) => !used.has(m) && m.buy_date > S.start && m.buy_date <= day).map((m) => ({ code: m.code, strat: m.strat, date: m.buy_date, st: "规则外", mine: m, ret: null, gap: null }));
    const did = rows.filter((r) => r.st === "照做" || r.st === "该卖没卖").length, miss = rows.filter((r) => r.st === "漏了").length, g = rows.filter((r) => ok(r.gap));
    return { rows: rows.concat(extra), did, miss, extra: extra.length, late: rows.filter((r) => r.st === "该卖没卖").length, gap: g.length ? g.reduce((t, r) => t + r.gap, 0) / g.length : null };
  }

  root.Plan = { KEYS, NAME, board, lot, limit, fee, closePx, newState, setCap, value, heldDays, accounts, exitOf, drawdown, record, todo, buy, sell, rebalance, compare, slotsOf };
})(typeof window === "undefined" ? globalThis : window);
