/* 按任意金额重算纸上账户。规则逐条照 screener/paper.py（结算、下单、小资金限制、组合拉平），数据来自 data/tape/*.json。
   只算不画；网页（app.js）和测试（scripts/test_sim.js）共用。改了 paper.py 的规则要同步改这里，并跑测试。 */
(function (root) {
  "use strict";
  const ok = (x) => typeof x === "number" && isFinite(x);
  const board = (c) => (/^sz30[012]/.test(c) ? "gem" : /^sh68[89]/.test(c) ? "star" : "main");
  const BOARD = { gem: "创业板", star: "科创板" }, SHUT = "清仓";       // SHUT：名单是这个词，表示防火门关着，全部卖掉、先不买
  const lotOf = (r, c) => ((r.any_lot || []).includes(c) ? 1 : 100);

  /** 合并各月文件。返回 {days, names, fac(code, 日期)} */
  function join(months) {
    const T = { days: [], names: {}, hist: {} };
    months.forEach((m) => { T.days.push(...m.days); Object.assign(T.names, m.names); Object.entries(m.fac).forEach(([c, h]) => { (T.hist[c] = T.hist[c] || []).push(...h); }); });
    T.fac = (c, d) => { const h = T.hist[c]; let v = null; if (h) for (const [x, f] of h) { if (x > d) break; v = f; } return v; };
    return T;
  }

  function newBook(name, cap, day) { return { name, cap0: cap, capital: cap, cash: cap, pos: [], buys: [], sells: [], closed: [], skipped: [], nav: [[day, 1, 0]], fees: 0 }; }
  const val = (p, px, f) => { if (!ok(px) || px <= 0 || !ok(f)) { px = p.last_px; f = p.last_fac; } return (p.shares * px * f) / p.buy_fac; };

  /** o：{min_fee, afford, boards:{gem,star}, commission, stamp_tax, slippage}；rules：{JS:{slots,take_profit,max_days,round}, SP:{slots,keep_mult}, ...}；有 keep_mult 的是按排名换的（简单做法） */
  function engine(T, rules, o) {
    const { commission: comm, stamp_tax: stamp, slippage: slip } = o, mf = o.min_fee || 0;
    const equity = (b, x) => b.cash + b.pos.reduce((t, p) => t + val(p, (x.px[p.code] || [])[1], T.fac(p.code, x.d)), 0);

    /** 一直拿着的几只 ETF（r.fixed）：一开始各买一样多，以后不动。一年一次恢复比例时，多了各卖一点（b.trim = 要腾出多少钱），少了等别的几份转来现金再各买一点（b.top） */
    function settleHold(b, r, x) {
      const bad = (q) => !q || (q[2] || 0) & 4;
      for (const s of b.sells) {
        const q = x.px[s.code], L = lotOf(r, s.code);
        if (bad(q)) { b.skipped.push({ date: x.d, code: s.code, what: "卖出", why: "没有成交，放弃" }); continue; }
        b.pos.filter((p) => p.code === s.code).forEach((p) => {
          const n = Math.floor((p.shares * s.part) / L) * L, f = T.fac(s.code, x.d);
          if (n <= 0) return;
          const gross = (n * q[0] * (1 - slip) * (ok(f) ? f : p.last_fac)) / p.buy_fac, fee = Math.max(gross * comm, mf), cost = (p.cost * n) / p.shares;        // ETF 没有印花税
          b.cash += gross - fee; b.fees += fee; p.cost -= cost; p.shares -= n;
          b.closed.push({ code: s.code, buy_date: p.buy_date, buy_px: p.buy_px, sell_date: x.d, sell_px: q[0], shares: n, days: x.i - p.buy_i + 1, pnl: gross - fee - cost, ret: (gross - fee) / cost - 1, exit: s.kind, exit_reason: s.reason });
        });
        b.pos = b.pos.filter((p) => p.shares > 0);
      }
      for (const s of b.buys) {
        const q = x.px[s.code], L = lotOf(r, s.code);
        if (bad(q)) { b.skipped.push({ date: x.d, code: s.code, what: "买入", why: "没有成交，明天再买" }); continue; }
        const px = q[0] * (1 + slip), per = Math.min(s.amt, b.cash), sh = Math.floor((per - Math.max(mf, per * comm)) / px / L) * L;
        if (sh <= 0) { b.skipped.push({ date: x.d, code: s.code, what: "买入", why: "钱不够买一手，放弃" }); continue; }
        const amt = sh * px, fee = Math.max(amt * comm, mf), f = T.fac(s.code, x.d);
        b.cash -= amt + fee; b.fees += fee;
        b.pos.push({ code: s.code, buy_date: x.d, buy_i: x.i, buy_open: q[0], buy_px: px, shares: sh, cost: amt + fee, buy_fac: ok(f) ? f : 1, last_px: q[0], last_fac: ok(f) ? f : 1 });
      }
      b.sells = []; b.buys = []; b.trim = 0; b.top = false;
      b.pos.forEach((p) => { const c = (x.px[p.code] || [])[1], f = T.fac(p.code, x.d); if (ok(c) && c > 0 && ok(f)) { p.last_px = c; p.last_fac = f; } });
      const eq = equity(b, x);
      b.nav.push([x.d, eq / b.capital, eq > 0 ? 1 - b.cash / eq : 0]);
    }
    function decideHold(b, r, x) {
      const eq = equity(b, x), none = r.fixed.filter((c) => !b.pos.some((p) => p.code === c)), want = none.length ? none : b.top ? r.fixed : [];
      if (b.trim > b.cash) b.sells = r.fixed.map((c) => ({ code: c, part: Math.min(1, (b.trim - b.cash) / (eq - b.cash)), kind: "恢复比例", reason: "一年一次恢复比例，各卖一点" }));
      else b.buys = want.map((c) => ({ code: c, amt: Math.min(b.cash / want.length, eq / r.fixed.length), px: (x.px[c] || [])[1] }));
    }

    function settle(b, r, x) {
      if (r.fixed) return settleHold(b, r, x);
      const prev = b.nav[b.nav.length - 1][1] * b.capital, keep = [];
      for (const s of b.sells) {
        const p = b.pos.find((y) => y.code === s.code), q = x.px[s.code];
        if (!p) continue;
        const why = !q || (q[2] || 0) & 4 ? "停牌，顺延" : (q[2] || 0) & 2 ? "一字跌停卖不出，顺延" : null;
        if (why) { keep.push(s); b.skipped.push({ date: x.d, code: s.code, what: "卖出", why }); continue; }
        const f = T.fac(s.code, x.d), gross = (p.shares * q[0] * (1 - slip) * (ok(f) ? f : p.last_fac)) / p.buy_fac;
        const got = gross * comm >= mf ? gross * (1 - comm - stamp) : gross * (1 - stamp) - mf;
        b.cash += got; b.fees += gross - got;
        b.pos = b.pos.filter((y) => y !== p);
        b.closed.push({ code: s.code, buy_date: p.buy_date, buy_px: p.buy_px, sell_date: x.d, sell_px: q[0], shares: p.shares, days: x.i - p.buy_i + 1, pnl: got - p.cost, ret: got / p.cost - 1, exit: s.kind, exit_reason: s.reason });
      }
      b.sells = keep;
      for (const s of b.buys) {
        if (b.pos.length >= r.slots || b.pos.some((p) => p.code === s.code)) continue;
        const q = x.px[s.code];
        let why = !q || (q[2] || 0) & 4 ? "停牌，放弃" : (q[2] || 0) & 1 ? "开盘涨停买不进，放弃" : null, px, sh;
        if (!why) {
          px = q[0] * (1 + slip);
          let per = Math.min(prev / r.slots, b.cash / (1 + comm));
          if (mf) per = Math.min(prev / r.slots, b.cash) - Math.max(mf, per * comm);
          sh = Math.floor(per / px / 100) * 100;
          if (sh <= 0) why = "资金不足 100 股，放弃";
        }
        if (why) { b.skipped.push({ date: x.d, code: s.code, what: "买入", why }); continue; }
        const amt = sh * px, cost = amt * comm >= mf ? amt * (1 + comm) : amt + mf, f = T.fac(s.code, x.d);
        b.cash -= cost; b.fees += cost - amt;
        b.pos.push({ code: s.code, buy_date: x.d, buy_i: x.i, buy_open: q[0], buy_px: px, shares: sh, cost, buy_fac: ok(f) ? f : 1, last_px: q[0], last_fac: ok(f) ? f : 1 });
      }
      b.buys = [];
      b.pos.forEach((p) => { const c = (x.px[p.code] || [])[1], f = T.fac(p.code, x.d); if (ok(c) && c > 0 && ok(f)) { p.last_px = c; p.last_fac = f; } });
      const eq = equity(b, x);
      b.nav.push([x.d, eq / b.capital, eq > 0 ? 1 - b.cash / eq : 0]);
    }

    /** 小资金：没权限的、一手买不起的去掉，后面的往前补 */
    function fit(list, b, r, free, x, anchor) {
      if (!list.length || (!o.afford && o.boards.gem && o.boards.star)) return list;
      const per = equity(b, x) / r.slots, then = anchor ? "先空着" : "换下一只", seen = new Set(b.skipped.slice(-10).map((y) => y.code)), out = [];
      for (const c of list) {
        const px = (x.px[c] || [])[1], lot = 100 * px * (1 + slip + 0.01) + mf, bd = board(c);
        const why = bd !== "main" && !o.boards[bd] ? `没有${BOARD[bd]}权限，${then}` : o.afford && ok(lot) && lot > per ? `一手约 ${(100 * px).toFixed(0)} 元，超过每只的额度 ${per.toFixed(0)} 元，${then}` : null;
        if (!why) out.push(c);
        else if (out.length < free && !seen.has(c)) b.skipped.push({ date: x.d, code: c, what: "买入", why });
      }
      return out;
    }

    function decide(b, k, r, x) {
      if (r.fixed) return decideHold(b, r, x);
      const held = new Map(b.pos.map((p) => [p.code, p])), out = new Set(b.sells.map((s) => s.code)), list = x.sig[k] || [];
      let cand;
      if (k === "AN") {
        const target = [...new Set(list)];
        if (target.length) held.forEach((p, c) => { if (!target.includes(c) && !out.has(c)) b.sells.push({ code: c, reason: `调仓：换手率排名跌出前 ${o.keep_rank} 名`, kind: "调仓" }); });
        cand = target.filter((c) => !held.has(c));
      } else if (r.keep_mult) {          // 简单做法：跌出前"只数 × 3"名才卖，空位按排名补；名单是空的就不买也不卖
        const shut = list[0] === SHUT, keep = r.slots * r.keep_mult, zone = shut ? [] : list.slice(0, keep);
        if (shut || zone.length) held.forEach((p, c) => { if (!zone.includes(c) && !out.has(c)) b.sells.push({ code: c, reason: shut ? "防火门关了：市场偏贵又跌破均线，清仓" : `调仓：排名跌出前 ${keep} 名`, kind: "调仓" }); });
        cand = zone.filter((c) => !held.has(c));
      } else {
        held.forEach((p, c) => {
          if (out.has(c)) return;
          let px = (x.px[c] || [])[1], f = T.fac(c, x.d);
          if (!(ok(px) && px > 0 && ok(f))) { px = p.last_px; f = p.last_fac; }
          const ret = (px * f) / (p.buy_open * p.buy_fac) - 1, n = x.i - p.buy_i + 1, s = (ret >= 0 ? "+" : "") + (ret * 100).toFixed(1) + "%";
          if (r.take_profit != null && ret >= r.take_profit) b.sells.push({ code: c, kind: "止盈", reason: `止盈：收盘涨幅 ${s} ≥ +${(r.take_profit * 100).toFixed(0)}%` });
          else if (n >= r.max_days) b.sells.push({ code: c, kind: "到期", reason: `到期：已持有 ${n} 个交易日（上限 ${r.max_days} 天），收盘涨幅 ${s}` });
        });
        cand = list.filter((c) => !held.has(c));
      }
      const selling = new Set(b.sells.map((s) => s.code)), stay = [...held.keys()].filter((c) => !selling.has(c)).length;
      let free = r.slots - stay;
      if (r.round && stay) cand = [];
      cand = fit(cand, b, r, free, x, k === "AN");
      let spare = r.round ? Math.max(cand.length - free, 0) : 0;
      b.buys = [];
      for (const c of cand) {
        if (free + spare <= 0) break;
        if (selling.has(c)) continue;
        const bk = free <= 0;
        b.buys.push({ code: c, backup: bk, px: (x.px[c] || [])[1] });
        if (bk) spare--; else free--;
      }
    }
    return { settle, decide, equity };
  }

  const addMonths = (d, n) => { const y = +d.slice(0, 4), m = +d.slice(5, 7) - 1 + n, t = new Date(Date.UTC(y, m, 1)), last = new Date(Date.UTC(y, m + 1, 0)).getUTCDate(); t.setUTCDate(Math.min(+d.slice(8), last)); return t.toISOString().slice(0, 10); };
  const days = (a, b) => (Date.parse(b) - Date.parse(a)) / 864e5;

  /** 从 start 那天收盘开始，用 cap 元按 rule 做。parts：{JS: 只数, ...}，一个 = 单策略，多个 = 组合（资金平分，或按 o.split 的比例分） */
  function run(T, cap, start, parts, rules, o) {
    const from = T.days.findIndex((x) => x.d >= start), E = engine(T, rules, o), ks = Object.keys(parts);
    if (from < 0) return null;
    const d0 = T.days[from].d, bs = {}, combo = ks.length > 1, R = {};
    const W = o.split, part = (tot, k) => (W ? tot * W[k] : tot / ks.length);
    ks.forEach((k) => { R[k] = { ...rules[k], slots: parts[k] }; bs[k] = newBook(k, part(cap, k), d0); });
    const nav = [[d0, 1, 0]], transfers = [];
    let reb = d0;
    T.days.slice(from).forEach((x, n) => {
      if (n) {
        ks.forEach((k) => E.settle(bs[k], R[k], x));
        if (combo) {
          const eq = Object.fromEntries(ks.map((k) => [k, E.equity(bs[k], x)])), tot = ks.reduce((t, k) => t + eq[k], 0);
          nav.push([x.d, tot / cap, 1 - ks.reduce((t, k) => t + bs[k].cash, 0) / tot]);
          const due = addMonths(reb, o.rebalance_months || 12);
          if (x.d >= due) {
            const gap = Object.fromEntries(ks.map((k) => [k, eq[k] - part(tot, k)])), big = () => Math.max(...ks.map((k) => Math.abs(gap[k])));
            if (big() > 0.02 * tot) {
              ks.forEach((k) => { if (R[k].fixed && gap[k] > bs[k].cash + 0.005 * tot) bs[k].trim = gap[k]; });          // ETF 多了：先卖出，明天有了现金再转
              const give = ks.filter((k) => gap[k] > 0).map((k) => [k, Math.min(gap[k], bs[k].cash)]), need = ks.filter((k) => gap[k] < 0).map((k) => [k, -gap[k]]);
              const sg = give.reduce((t, y) => t + y[1], 0), sn = need.reduce((t, y) => t + y[1], 0), amt = Math.min(sg, sn);
              if (amt > 0.001 * tot) {
                const mv = give.map(([k, g]) => [k, (-amt * g) / sg]).concat(need.map(([k, g]) => [k, (amt * g) / sn]));
                mv.forEach(([k, m]) => { bs[k].cash += m; bs[k].capital *= (eq[k] + m) / eq[k]; gap[k] += m; if (R[k].fixed && m > 0) bs[k].top = true; });
                transfers.push({ date: x.d, ...Object.fromEntries(mv) });
              }
            }
            if (big() <= 0.02 * tot || days(due, x.d) >= 90) reb = x.d;
          }
        }
      }
      ks.forEach((k) => E.decide(bs[k], k, R[k], x));
    });
    const end = T.days[T.days.length - 1];
    return { cap, start: d0, end: end.d, combo, parts: bs, rules: R, nav: combo ? nav : bs[ks[0]].nav, transfers, equity: ks.reduce((t, k) => t + E.equity(bs[k], end), 0) };
  }

  /** 明天要买的单子大约多少股（按收盘价估，实际按开盘价算） */
  function sizes(b, r, o) {
    const eq = b.nav[b.nav.length - 1][1] * b.capital, mf = o.min_fee || 0, out = [];
    if (r.fixed) return b.buys.map((s) => { const per = Math.min(s.amt, b.cash), L = lotOf(r, s.code), sh = ok(s.px) && s.px > 0 ? Math.max(0, Math.floor((per - Math.max(mf, per * o.commission)) / (s.px * (1 + o.slippage)) / L) * L) : 0; return { ...s, shares: sh, amt: sh * (s.px || 0) }; });
    let cash = b.cash + b.sells.reduce((t, s) => { const p = b.pos.find((y) => y.code === s.code); return t + (p ? val(p) * 0.998 : 0); }, 0);
    b.buys.filter((s) => !s.backup).forEach((s) => {
      if (!ok(s.px) || s.px <= 0) { out.push({ ...s, shares: 0, amt: 0 }); return; }
      const px = s.px * (1 + o.slippage), base = Math.min(eq / r.slots, cash), per = base - Math.max(mf, base * o.commission), sh = Math.max(0, Math.floor(per / px / 100) * 100);
      out.push({ ...s, shares: sh, amt: sh * s.px });
      cash -= sh ? sh * px + Math.max(mf, sh * px * o.commission) : 0;
    });
    return out;
  }

  /** 只数按金额定的规则（简单做法）：这个金额拿几只 */
  const slotsOf = (r, cap) => (r.by_cap ? r.by_cap.filter(([c]) => cap >= c).pop()[1] : r.slots);

  root.Sim = { slotsOf, join, run, sizes, board, val, addMonths };
})(typeof window === "undefined" ? globalThis : window);
