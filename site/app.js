/* 守拙号（A股选股仪表盘）—— 纯前端，数据来自 data/latest.json 与 data/backtest.json；
   个股K线在浏览器里直接从腾讯行情接口（JSONP）读取；持仓只存在 localStorage。 */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const root = $(".viz-root");
  const css = (v) => getComputedStyle(root).getPropertyValue(v).trim();
  const LWC = window.LightweightCharts;

  let D = null;          // latest.json
  let BT = null;         // backtest.json：原规则、A、B、C
  let BM = null;         // backtest_main.json：三个主策略和组合
  let RK = null;         // risk.json：5 万元账户 20 年连起来的风险
  let ID = null;         // ideas.json：把一半钱放到别处
  let MR = null;         // machine_rules.json：机器选股的规则逐条测试
  let OR = null;         // other_rules.json：同样的三条改法用到其他做法上
  let CR = null;         // capital_rows.json：本金 5 万到 50 万，每种做法的表现
  let S = [];            // 全部股票（对象）
  const byCode = new Map();

  // ---------------------------------------------------------------- 格式化
  const isNum = (x) => typeof x === "number" && isFinite(x);
  const num = (x, nd = 2) => (isNum(x) ? x.toFixed(nd) : "-");
  const pct = (x, nd = 2, sign = true) => {
    if (!isNum(x)) return "-";
    const t = (x * 100).toFixed(nd);
    return +t === 0 ? (0).toFixed(nd) + "%" : (sign && x > 0 ? "+" : "") + t + "%";      // 不显示 -0.0%
  };
  const updn = (x) => (isNum(x) && Math.abs(x) >= 5e-5 ? (x > 0 ? "up" : "down") : "");
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const yes = (b) => (b ? "是" : "");

  // ---------------------------------------------------------------- 表格
  function table(el, cols, rows, opt = {}) {
    const st = (el._sort = el._sort || { key: opt.sortKey, asc: !!opt.asc });
    const sorted = st.key ? [...rows].sort((a, b) => cmp(val(a, st.key, cols), val(b, st.key, cols), st.asc)) : rows;
    const shown = opt.page != null ? sorted.slice(opt.page * opt.size, (opt.page + 1) * opt.size) : sorted;
    const head = "<thead><tr>" + cols.map((c) =>
      `<th data-k="${c.k}" class="${c.left ? "l" : ""} ${st.key === c.k ? "sorted" + (st.asc ? " asc" : "") : ""}"` +
      ` title="${esc(c.tip || "")}">${c.t}</th>`).join("") + "</tr></thead>";
    const body = shown.length
      ? shown.map((r) => `<tr data-code="${r.code || ""}">` + cols.map((c) => {
          const v = c.f ? c.f(r) : r[c.k];
          return `<td data-c="${c.k}" class="${c.left ? "l" : ""} ${c.cls ? c.cls(r) : ""}">${v ?? "-"}</td>`;
        }).join("") + "</tr>").join("")
      : `<tr><td class="empty" colspan="${cols.length}">${opt.empty || "（无）"}</td></tr>`;
    el.innerHTML = head + "<tbody>" + body + "</tbody>";
    $$("th", el).forEach((th) => th.onclick = () => {
      const k = th.dataset.k;
      if (st.key === k) st.asc = !st.asc; else { st.key = k; st.asc = false; }
      (opt.rerender || (() => table(el, cols, rows, opt)))();
    });
    $$("tbody tr[data-code]", el).forEach((tr) => tr.onclick = (e) => tr.dataset.code && !e.target.closest("button") && openStock(tr.dataset.code));
    return sorted;
  }
  function val(r, k, cols) {
    const c = cols.find((x) => x.k === k);
    return c && c.sv ? c.sv(r) : r[k];
  }
  function cmp(a, b, asc) {
    const na = a == null || (typeof a === "number" && !isFinite(a));
    const nb = b == null || (typeof b === "number" && !isFinite(b));
    if (na && nb) return 0;
    if (na) return 1;
    if (nb) return -1;
    const r = typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b), "zh");
    return asc ? r : -r;
  }

  // 总分的 5 项，顺序和 screener/score.py 的 PARTS 一致
  const PARTS = [["低换手", "20 日平均换手率越低越好"], ["成交额小", "20 日平均成交额越小越好"], ["跌得多", "收盘离 20 日均线越低越好"], ["扣非改善", "单季扣非比去年同期多出来的钱 ÷ 总市值"], ["营收增长", "单季营收同比"]];
  const scoreText = (r) => (r.parts || []).map((x, i) => `${PARTS[i][0]} ${x}`).join(" · ");
  // 列定义
  const C = {
    code: { k: "code", t: "代码", left: true, f: (r) => esc(String(r.code || "").slice(2)) },
    name: { k: "name", t: "名称", left: true, f: (r) => esc(r.name) },
    ind: { k: "industry", t: "行业", left: true, f: (r) => esc(r.industry || "-") },
    price: { k: "price", t: "现价", f: (r) => num(r.price) },
    chg: { k: "chg", t: "涨跌", f: (r) => pct(r.chg), cls: (r) => updn(r.chg) },
    amt: { k: "amt20", t: "成交额(亿)", tip: "20日平均成交额", f: (r) => num(r.amt20, 1) },
    rsi: { k: "rsi", t: "RSI", tip: "日线 RSI(14)", f: (r) => num(r.rsi, 0) },
    rsi5: { k: "rsi5", t: "5日最低RSI", f: (r) => num(r.rsi5, 0) },
    wrsi: { k: "wrsi", t: "周RSI", f: (r) => num(r.wrsi, 0) },
    macd: { k: "macd", t: "MACD", f: (r) => r.macd, cls: (r) => (r.macd === "金叉" ? "up" : r.macd === "死叉" ? "down" : "muted") },
    trend: { k: "trend", t: "周线", tip: "收盘在20周均线上方且均线向上", f: (r) => (r.trend ? "向上" : "—"), sv: (r) => +r.trend },
    dist: { k: "ma_dist", t: "距20周线", f: (r) => pct(r.ma_dist, 1), cls: (r) => updn(r.ma_dist) },
    div: { k: "div", t: "底背离", f: (r) => yes(r.div), sv: (r) => +r.div },
    vr: { k: "vol_ratio", t: "量比", tip: "今天成交量 / 前5日均量", f: (r) => num(r.vol_ratio) },
    ret20: { k: "ret20", t: "20日涨幅", f: (r) => pct(r.ret20, 1), cls: (r) => updn(r.ret20) },
    indr: { k: "ind_rank", t: "行业排名", tip: "所在行业 20 日涨幅的百分位，越高越强", f: (r) => pct(r.ind_rank, 0, false) },
    rs: { k: "rs", t: "跑赢大盘", f: (r) => yes(r.rs), sv: (r) => +r.rs },
    margin: { k: "margin5", t: "融资5日", f: (r) => pct(r.margin5, 1), cls: (r) => updn(r.margin5) },
    flow: { k: "flow", t: "主力净流入(万)", tip: "东方财富估算，仅参考", f: (r) => (isNum(r.flow) ? r.flow.toFixed(0) : "-"), cls: (r) => updn(r.flow) },
    score: { k: "score", t: "总分", tip: "0~100，5 项各 20 分；用来避开低分股，不是买入信号", f: (r) => (isNum(r.score) ? `<span class="sc ${r.score >= 60 ? "hi" : r.score < 40 ? "lo" : ""}" title="${esc(scoreText(r))}">${r.score}</span>` : "-") },
    stop: { k: "stop", t: "止损价", tip: "现价 - 2×ATR", f: (r) => num(r.price - D.atr_mult * r.atr), sv: (r) => r.price - D.atr_mult * r.atr },
    rsr: { k: "rs_rank", t: "强度排名", tip: "过去120日涨幅的全市场百分位", f: (r) => pct(r.rs_rank, 0, false) },
    loss: { k: "loss_streak", t: "连亏季数", tip: "单季扣非净利润连续为负的季数", f: (r) => (isNum(r.loss_streak) ? (r.loss_streak >= 5 ? `<span class="warn">⚠ ${r.loss_streak}</span>` : r.loss_streak) : "-") },
    dedt: { k: "last_dedt", t: "单季扣非(亿)", tip: "最新已公布季度", f: (r) => num(r.last_dedt), cls: (r) => updn(r.last_dedt) },
    fmv: { k: "float_mv", t: "流通市值(亿)", f: (r) => num(r.float_mv, 0) },
    excl: { k: "excl", t: "风险", left: true, tip: "基本面排雷：连续亏损、商誉高、市值小、将解禁、高质押", f: (r) => (r.excl ? `<span class="warn">⚠ ${esc(r.excl)}</span>` : "") },
    sig: { k: "sig", t: "信号", left: true, f: (r) => [r.buy && '<span class="tag up">原</span>', ...["A", "B", "C"].map((k) => r["s" + k] === "buy" ? `<span class="tag up">${k}</span>` : r["s" + k] === "watch" ? `<span class="tag">${k}观察</span>` : ""), r.turn && '<span class="tag">扭亏</span>'].filter(Boolean).join(" "),
      sv: (r) => (r.buy ? 8 : 0) + ["A", "B", "C"].reduce((a, k) => a + (r["s" + k] === "buy" ? 2 : r["s" + k] === "watch" ? 1 : 0), 0) + (r.turn ? 0.5 : 0) },
  };

  // ---------------------------------------------------------------- 加载
  async function load() {
    try {
      D = await (await fetch("data/latest.json", { cache: "no-cache" })).json();
    } catch (e) {
      $("#meta").textContent = "数据加载失败：" + e;
      return;
    }
    [BT, BM, RK, ID, MR, OR, CR] = await Promise.all(["backtest", "backtest_main", "risk", "ideas", "machine_rules", "other_rules", "capital_rows"].map((f) => fetch(`data/${f}.json`, { cache: "no-cache" }).then((x) => (x.ok ? x.json() : null)).catch(() => null)));
    S = D.rows.map((r) => Object.fromEntries(D.cols.map((c, i) => [c, r[i]])));
    (D.halt || []).concat(S).forEach((s) => byCode.set(s.code, s));       // 停牌的也要能查到名字和停牌前的价格
    ((D.new || {}).etf || []).forEach((s) => byCode.set(s.code, { ...s, etf: true, industry: "ETF" }));
    renderHeader();
    renderSignals();
    initAll();
    renderHold();
    $$("[data-perf]").forEach((x) => { x.innerHTML = perfText(x.dataset.perf); });
    renderAnchor();
    renderJS();
    renderDuli();
    renderCards();
    checkDays();
  }

  // ---------------------------------------------------------------- 选股策略：卡片 + 待执行的单子
  const STRAT = {
    js: { book: "JS", name: "静水回踩", idea: "冷清、便宜的股票，缩量回调后放量站稳时买" },
    duli: { book: "DL", name: "独立思考", idea: "平时空仓，大盘恐慌时买业绩改善、跌得多的" },
    anchor: { book: "AN", name: "压舱石", idea: "长期持有换手率最低的 3 只，每 4 周检查一次" },
  };
  /** 一种做法在几段时间里的回测。数字都从 backtest_main.json 读，不在网页里手写，重算以后不会对不上 */
  const SPANS = [["pre", "2007–2010"], ["old", "2011–2016"], ["now", "2017 至今"]];
  function perf(name) {
    const r = BM && BM.oos && BM.oos.rows.find((x) => x.name === name);
    return r ? SPANS.map(([k, t]) => ({ k, t, ...(k === "old" ? { cagr: r.cagr, mdd: r.mdd } : r[k] || {}) })).filter((x) => isNum(x.cagr)) : [];
  }
  const perfText = (name) => { const p = perf(name); return p.length ? "回测（扣了成本，算上后来退市的股票）：" + p.map((x) => `${x.t} 年化 <b>${pct(x.cagr, 1)}</b>，最大回撤 ${pct(x.mdd, 0)}`).join("；") + "。" : ""; };
  const bookOf = (k) => ((D.paper && D.paper.books) || []).find((b) => b.key === k);
  function stateOf(k) {            // [大字, 小字, 是否需要操作]
    if (k === "js") {
      const J = D.jingshui;
      return !J ? ["暂无数据", "", false] : J.buy.length ? [`${J.buy.length} 只买入信号`, `另有 ${J.watch.length} 只观察`, true] : ["今天没有信号", `${J.watch.length} 只在观察`, false];
    }
    if (k === "duli") {
      const J = D.duli;
      if (!J) return ["暂无数据", "", false];
      const b = bookOf("DL"), n = b ? b.positions.length : 0;
      const gap = `跌停 ${J.ndt} / ${J.need} 家，5 日 ${pct(J.m5, 1)} / ${pct(J.drop5, 0)}`;
      return n ? [`持有 ${n} 只`, gap, false] : J.signal ? [`出信号，买 ${J.buy_n} 只`, gap, true] : ["没有信号，空仓", gap, false];
    }
    const a = D.anchor;
    return !a ? ["暂无数据", "", false] : [`持有 ${a.holdings.length} 只`, `下次调仓 ${a.next_rebalance}`, false];
  }
  /** day 收盘定的单子在哪天开盘执行：网页已有后一天的数据就写日期，否则只能写“下一个交易日” */
  const openDay = (day) => (day && D.date > day ? `${md(D.date)}开盘` : "下一个交易日开盘");
  function renderCards() {
    $("#st-cards").innerHTML = Object.entries(STRAT).map(([k, m]) => {
      const [big, small, act] = stateOf(k), b = bookOf(m.book);
      return `<button role="tab" class="card" data-tab="${k}">
        <span class="card-name"><span class="sq ${m.book}"></span>${m.name}</span>
        <span class="card-idea">${m.idea}</span>
        <span class="card-state${act ? " act" : ""}">${big}</span>
        <span class="card-sub">${small}</span>
        <span class="card-nums">${perf(m.name).map((x) => `<span title="${x.k === "now" ? "年化。规则就是用这段数据挑的" : "年化。规则没见过的年份"}">${x.t} <b>${pct(x.cagr, 1)}</b></span>`).join("")}<span title="几段里最大的一次">最大回撤 <b>${pct(Math.min(...perf(m.name).map((x) => x.mdd)), 0)}</b></span>` +
        `<span>纸上收益 <b class="${b ? updn(b.ret) : ""}">${b ? pct(b.ret, 2) : "-"}</b></span></span></button>`;
    }).join("");
    $$("#st-cards .card").forEach((c) => { c.onclick = () => switchTab(c.dataset.tab); });
    markTabs();
  }

  // ---------------------------------------------------------------- 静水回踩
  function renderJS() {
    const J = D.jingshui;
    if (!J) { $("#js-count").textContent = "暂无数据。"; return; }
    const pr = new Map(J.pool.map((x) => [x.code, x]));
    const mk = (c) => ({ ...(byCode.get(c) || { code: c }), ...(pr.get(c) || {}) });
    const buy = J.buy.map(mk), watch = J.watch.map(mk);
    const bset = new Set(J.buy), wset = new Set(J.watch);
    $("#js-count").textContent = `从 ${J.universe} 只股票里选出 ${J.pool_size} 只进因子池，今天 ${J.buy.length} 只出现买点。第二天开盘买，涨 25% 或满 60 个交易日卖。`;
    const cols = [C.name, C.code, C.ind, C.price, C.chg,
      { k: "rank", t: "池内排名", tip: "三因子综合排名，越小越“静”" },
      { k: "vol20", t: "20日波动", tip: "每日涨跌幅的标准差", f: (r) => pct(r.vol20, 2, false) },
      { k: "turn20", t: "日均换手", f: (r) => pct(r.turn20, 2, false) },
      { k: "pb", t: "PB", f: (r) => num(r.pb, 2) }, C.rsi5, C.vr, C.trend, C.excl];
    table($("#js-buy"), cols, buy, { sortKey: "rank", asc: true, empty: "今天没有信号（这个策略信号很少，平均每天不到 1 只）" });
    table($("#js-watch"), cols, watch, { sortKey: "rank", asc: true, empty: "无" });
    table($("#js-pool"), [...cols, { k: "sig", t: "状态", f: (r) => (bset.has(r.code) ? '<span class="tag up">买入</span>' : wset.has(r.code) ? '<span class="tag">观察</span>' : ""),
      sv: (r) => (bset.has(r.code) ? 2 : wset.has(r.code) ? 1 : 0) }], J.pool.map((x) => mk(x.code)), { sortKey: "rank", asc: true });
  }

  // ---------------------------------------------------------------- 独立思考
  function renderDuli() {
    const J = D.duli;
    if (!J) { $("#dl-state").textContent = "暂无数据。"; return; }
    const bk = D.paper && D.paper.books && D.paper.books.find((b) => b.key === "DL");
    const active = !!bk && bk.positions.some((p) => !p.selling);
    const live = D.mode === "intraday" ? "（盘中，以收盘为准）" : "";
    $("#dl-state").innerHTML = J.signal
      ? (active ? `<b>今天达到信号线</b>（跌停 ${J.ndt} 家，5 日累计 ${pct(J.m5, 1)}）${live}，但上一轮还没卖完，不加仓。`
        : `<b>出信号：跌停 ${J.ndt} 家，全市场 5 日累计 ${pct(J.m5, 1)}</b>${live}。规则是下一个交易日开盘买下面标"买入"的 ${J.buy_n} 只，持有 ${J.hold_days} 个交易日。`)
      : `<b>今天没有信号，不买</b>${live}。跌停 ${J.ndt} 家，需要 ${J.need} 家；全市场 5 日累计 ${pct(J.m5, 1)}，需要跌到 ${pct(J.drop5, 0)}。`;
    const lastR = J.rounds.length ? J.rounds[J.rounds.length - 1].date : "-";
    $("#dl-state").innerHTML += ` 最近一次信号是 ${lastR}。`;
    const go = J.signal && !active;
    $("#dl-list-title").textContent = go ? "买入名单" : "预备名单（现在不买）";
    $("#dl-list-hint").textContent = go ? `前 ${J.buy_n} 只开盘买不进时，按顺序由后面的替补。`
      : `按今天的数据，如果现在出信号会买前 ${J.buy_n} 只。名单每天会变，只供提前研究。`;
    table($("#dl-cand"), [{ k: "order", t: "顺序", tip: "打分名次" },
      { k: "pick", t: "状态", left: true, sv: (r) => +r.pick, f: (r) => (r.pick ? `<span class="tag ${go ? "up" : ""}">${go ? "买入" : "正选"}</span>` : '<span class="muted">替补</span>') },
      C.name, C.code, C.ind, C.price, C.chg,
      { k: "yoy", t: "扣非同比增量(亿)", tip: "最新单季扣非净利润比去年同期多多少", f: (r) => num(r.yoy), cls: (r) => updn(r.yoy) },
      { k: "dedt", t: "单季扣非(亿)", f: (r) => num(r.dedt), cls: (r) => updn(r.dedt) }, { k: "period", t: "财报期" },
      { k: "d20", t: "20日涨幅", f: (r) => pct(r.d20, 1), cls: (r) => updn(r.d20) },
      { k: "d60", t: "60日涨幅", f: (r) => pct(r.d60, 1), cls: (r) => updn(r.d60) },
      { k: "fmv", t: "流通市值(亿)", f: (r) => num(r.fmv, 0) },
      { k: "pe", t: "市盈率", tip: "总市值 ÷ 近 4 季净利润", f: (r) => num(r.pe, 1) }, C.excl],
      J.cand.map((x) => ({ ...(byCode.get(x.code) || {}), ...x })), { sortKey: "order", asc: true });
    table($("#dl-rounds"), [{ k: "date", t: "信号日", left: true }, { k: "ndt", t: "跌停家数" }], J.rounds, { sortKey: "date", empty: "无" });
    $("#dl-need").textContent = J.need;
  }
  let duliDone = false;
  function drawDuli() {          // 图表要等标签页显示后再画，否则宽度是 0
    const J = D && D.duli;
    if (duliDone || !J) return;
    duliDone = true;
    const ch = mkChart($("#dl-chart"));
    const s = ch.addHistogramSeries({ color: css("--series-1"), priceLineVisible: false, lastValueVisible: false, priceFormat: { type: "price", precision: 0, minMove: 1 } });
    s.setData(J.series.map(([t, v]) => ({ time: t, value: v })));
    s.createPriceLine({ price: J.need, color: css("--text-secondary"), lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "信号线" });
    legend($("#dl-legend"), [{ name: "跌停家数", s, color: css("--series-1") }], ch, (v) => v);
    ch.timeScale().fitContent();
  }

  // ---------------------------------------------------------------- 纸上交易
  let paperDone = false;
  const money = (x) => (isNum(x) ? Math.round(x).toLocaleString("zh-CN") : "-");
  const PCOL = { JS: "--series-1", AN: "--series-2", A: "--series-3", B: "--series-4", C: "--series-5", MX: "--series-6", M2: "--series-6", DL: "--series-7", SP: "--series-8" };   // 颜色跟着账户走
  Object.assign(PCOL, { HF: "--series-8", HB: "--series-2", AS: "--series-3", ML: "--series-1" });
  const PDOT = { M2: true, HF: true, HB: true, AS: true, ML: true };       // 用点线的账户：两策略组合和三策略组合同色，靠点线区分；新做法也用点线
  const COMBO = { MX: ["三策略组合", ["JS", "DL", "AN"]], M2: ["两策略组合", ["DL", "AN"]] };       // 和 config 的 paper.combos 一致
  const isTop = (b) => b.source === "combo" || b.source === "simple";       // 默认就列出来的：两个组合 + 简单做法；其余勾选后才显示
  const COMBO_BT = {            // [数字前面的话, 回测里的名字, 数字后面的话]
    SP: ["用来对照：不挑买点、不挑参数，只买波动小、换手低、市净率低的。", "简单做法", "几段差不多，涨得慢，2015 年之后有过约 8 年没创新高；而且常有一半左右是银行股。"],
    MX: ["", "三策略组合", "规则就是用 2017 年以后的数据挑的，没见过的年份才是真成绩。只用亏一半也不影响生活的钱。详见“研究”里的“读书”。"],
    M2: ["三策略组合去掉静水回踩，2026-12-23 加进来并排比较，2027-06-22 冻结期结束时再决定用哪个。", "两策略组合", ""],
  };
  function renderPaper() {
    if (paperDone) return;
    paperDone = true;
    const P = D.paper;
    if (!P || !P.books || !P.books.length) { $("#pp-sum").innerHTML = '<tr><td class="empty">还没有纸上交易数据。</td></tr>'; return; }
    $("#pp-cap").textContent = money(P.capital);
    const ord = ["MX", "M2", "SP", "JS", "DL", "AN"];     // 组合、对照和主策略排前面
    P.books.sort((x, y) => (ord.indexOf(base(x.key)) + 1 || 9) - (ord.indexOf(base(y.key)) + 1 || 9));
    $$("#pp-group button").forEach((b) => { b.onclick = () => paperGroup(b.dataset.g); });
    $("#pp-all").onchange = () => paperGroup(curGroup);
    $("#pp-freeze").innerHTML = freezeText();
    const fx = P.plan && P.plan.fixed;
    $('#pp-group [data-g="fixed"]').hidden = !fx;
    paperGroup(fx ? "fixed" : "mine");
  }
  const base = (k) => k.replace(/^[SUF]\./, "");        // S. = 2 万元账户，U. = 自己填金额的账户，F. = 每个 5 万元的账户
  const ALLKEYS = ["MX", "M2", "SP", "JS", "DL", "AN", "A", "B", "C"];
  /** 每种做法各给一样多的钱，从固定的一天开始一直记（config 的 paper.plan.fixed）。按每日记录算，和"自己填金额"同一套程序；不看个人的权限设置，谁打开都一样 */
  async function fixedBooks() {
    const X = D.paper.plan.fixed, T = await loadTape(), bs = ALLKEYS.map((k) => mineBook(T, k, X.capital, X.start, { ...mineOpt(X.capital), boards: { gem: false, star: false } }, "F", "fixed")).filter(Boolean);
    if (!bs.length) throw new Error("空");
    const E = D.paper.plan.extra, on = E && T.days.find((d) => d.d >= E.start && d.sig.ETF);                 // 新做法：从有数据的第一天开始
    if (on) Object.entries(E.books).forEach(([k, s]) => { const b = mineBook(T, k, X.capital, on.d, { ...mineOpt(X.capital), boards: { gem: false, star: false }, split: s.split }, "F", "fixed", s); if (b) bs.push(b); });
    $("#pp-fixed-msg").innerHTML = `每种做法各给 <b>${yuan(X.capital)}</b>，从 ${md(X.start)}收盘开始，一直记下去，看谁赚得多。每天收盘后（约 15:20）更新一次。${on ? `${Object.values(E.books).map((s) => esc(s.name)).join("、")}是新加的，从 ${md(on.d)}收盘开始；起点不同，要和各自的“同期沪深300”比。` : ""}` +
      (T.days[T.days.length - 1].d === X.start ? `第一批单子按 ${openDay(X.start)}价买，<b>收盘后结算，那时才有第一天的收益</b>，现在都是 0。` : "");
    return bs;
  }
  /** 规则有没有被改过：每次更新都和冻结时存的指纹比（screener/freeze.py） */
  function freezeText() {
    const f = D.freeze, u = ((D.paper && D.paper.plan && D.paper.plan.freeze) || {}).until;
    if (!f) return u ? `规则冻结到 ${u}。` : "";
    return f.ok ? `规则冻结到 ${f.until}，每次更新都自动核对，现在<b>和冻结时一致</b>。` : `<b class="up">⚠ 规则和冻结时不一样</b>：${f.changed.slice(0, 5).map(esc).join("；")}。`;
  }
  /** 一句话说清这个账户现在在干什么，免得 0% 看起来像坏了 */
  function stateLine(b) {
    const n = b.pending_buys.filter((x) => x.shares).length, k = base(b.key), out = [];
    if (b.positions.length) out.push(`持有 ${b.positions.length} 只`);
    if (n) out.push(`${openDay(b.tape_end)}买 ${n} 只`);
    if (b.pending_sells.length) out.push(`${openDay(b.tape_end)}卖 ${b.pending_sells.length} 只`);
    return out.join("，") || (k === "DL" ? "空仓，等大盘恐慌" : k === "ML" && ((D.new || {}).machine || {}).shut ? "空仓，防火门关着" : "ABC".includes(k) && !D.market.ok ? "空仓，大盘弱势不买" : "空仓，等信号");
  }

  // ---- 自己填金额：用每天收盘的公开记录（data/tape），在浏览器里按这个金额重算每种规则（sim.js）
  const MK = "a-share-mine";
  let tapeP = null;
  function loadTape() {
    if (!tapeP) {
      tapeP = Promise.all((D.tape || []).map((m) => fetch(`data/tape/${m}.json?v=${D.date}`, { cache: "no-cache" }).then((x) => { if (!x.ok) throw new Error(x.status); return x.json(); })))
        .then((ms) => { const T = Sim.join(ms); if (!T.days.length) throw new Error("空"); return T; });
      tapeP.catch(() => { tapeP = null; });
    }
    return tapeP;
  }
  const mineOpt = (cap) => {
    const Q = D.paper.plan, h = getP() || {};
    return { commission: Q.commission, stamp_tax: Q.stamp_tax, slippage: Q.slippage, keep_rank: Q.keep_rank, rebalance_months: Q.rebalance_months, min_fee: Q.min_fee, afford: true, boards: { gem: cap >= 1e5 || !!h.gem, star: cap >= 5e5 || !!h.star } };
  };
  /** 用 cap 元、从 start 那天收盘开始按规则 k 做，整理成和其他纸上账户一样的格式 */
  function mineBook(T, k, cap, start, o, tag = "U", group = "mine", spec = null) {              // spec：新做法（config 的 paper.plan.extra），写明每份几只、占多少
    const Q = D.paper.plan, rules = Q.rules, cb = spec ? (Object.keys(spec.parts).length > 1 ? [spec.name] : null) : COMBO[k], sl = cap >= Q.switch_at ? Q.big_slots : Q.small_slots, parts = spec ? spec.parts : cb ? Object.fromEntries(cb[1].map((p) => [p, sl[p]])) : { [k]: Sim.slotsOf(rules[k], cap) };
    const x = Sim.run(T, cap, start, parts, rules, o);
    if (!x) return null;
    const live = D.date >= x.end, i0 = T.days.findIndex((d) => d.d === x.start), end = T.days[T.days.length - 1], idx0 = T.days[i0].idx, idxAt = Object.fromEntries(T.days.map((d) => [d.d, d.idx]));
    const idxNow = live && D.date > x.end ? D.market.close : end.idx, name = (c) => nameOf(c) === c ? T.names[c] || c : nameOf(c), since = (a, b) => `同期沪深300 ${pct(b / a - 1, 1)}`;
    const out = { key: tag + "." + k, name: cb ? cb[0] : rules[k].name, spec, group, source: cb ? "combo" : { JS: "jingshui", DL: "duli", AN: "anchor", SP: "simple" }[k] || k, start: x.start, capital: cap, cash: 0, fees: 0,
      slots: Object.values(parts).reduce((a, b) => a + b, 0), take_profit: cb ? null : rules[k].take_profit, max_days: cb ? null : rules[k].max_days, positions: [], closed: [], pending_buys: [], pending_sells: [], skipped: [], loss_causes: {}, parts: [], tape_end: x.end };
    let eq = 0;
    Object.entries(x.parts).forEach(([q, b]) => {
      const from = rules[q].name, selling = new Set(b.sells.map((z) => z.code));
      let pe = b.cash;
      b.pos.forEach((p) => {
        const w = byCode.get(p.code) || {}, v = Sim.val(p, live ? w.price : null, live ? w.fac : null), before = Object.entries(idxAt).filter(([d]) => d < p.buy_date).pop();
        pe += v;
        out.positions.push({ from, code: p.code, name: name(p.code), industry: w.industry || "", buy_date: p.buy_date, buy_px: p.buy_px, price: w.price, chg: w.chg, shares: p.shares, value: v, pnl: v - p.cost, ret: v / p.cost - 1,
          days: end.i - p.buy_i + 1, selling: selling.has(p.code), cause: "-", why: before ? since(before[1], idxNow) : "" });
      });
      b.closed.forEach((c) => { const a = Object.entries(idxAt).filter(([d]) => d < c.buy_date).pop(); out.closed.push({ ...c, from, name: name(c.code), industry: (byCode.get(c.code) || {}).industry || "", cause: "-", why: a ? since(a[1], idxAt[c.sell_date]) : "" }); });
      Sim.sizes(b, x.rules[q], o).forEach((z) => out.pending_buys.push({ from, code: z.code, name: name(z.code), shares: z.shares, amt: z.amt, px: z.px, note: z.shares ? `约 ${z.shares} 股，${yuan(z.amt)}` : "钱不够买一手，会放弃" }));
      b.sells.forEach((z) => out.pending_sells.push({ from, code: z.code, reason: z.reason }));
      b.skipped.forEach((z) => out.skipped.push({ ...z, from, name: name(z.code) }));
      const w = b.closed.filter((c) => c.pnl > 0).length;
      out.parts.push({ name: from, equity: pe, ret: pe / b.capital - 1, cash: b.cash, n: b.pos.length, slots: x.rules[q].slots, n_closed: b.closed.length, win_rate: b.closed.length ? w / b.closed.length : null });
      out.cash += b.cash; out.fees += b.fees; eq += pe;
    });
    out.positions.forEach((p) => { p.weight = p.value / eq; });
    out.parts.forEach((p) => { p.weight = p.equity / eq; });
    out.closed.sort((a, b) => (a.sell_date < b.sell_date ? 1 : -1));
    out.skipped.sort((a, b) => (a.date < b.date ? 1 : -1));
    const win = out.closed.filter((c) => c.pnl > 0), los = out.closed.filter((c) => c.pnl <= 0), avg = (l) => (l.length ? l.reduce((t, c) => t + c.ret, 0) / l.length : null), by = (f) => out.closed.reduce((t, c) => (!t || f(c, t) ? c : t), null);
    out.nav = x.nav.map(([d, v]) => [d, v]).concat(live && D.date > x.end ? [[D.date, eq / cap]] : []);
    out.idx = T.days.slice(i0).map((d) => [d.d, d.idx / idx0]);
    let top = 0;
    out.mdd = Math.min(0, ...out.nav.map(([, v]) => { top = Math.max(top, v); return v / top - 1; }));
    return Object.assign(out, { equity: eq, ret: eq / cap - 1, idx_ret: idxNow / idx0 - 1, realized: out.closed.reduce((t, c) => t + c.pnl, 0), unrealized: out.positions.reduce((t, p) => t + p.pnl, 0), n_closed: out.closed.length, n_win: win.length, n_loss: los.length,
      win_rate: out.closed.length ? win.length / out.closed.length : null, avg_win: avg(win), avg_loss: avg(los), best: by((a, b) => a.ret > b.ret), worst: by((a, b) => a.ret < b.ret) });
  }
  const mineSet = () => { const m = readLS(MK) || {}, h = getP(); return { cap: m.cap || (h && h.cap) || 20000, start: m.start || "" }; };
  let mineBooks = [];

  /** 金额变了：重算 9 种规则，再画推荐、历史表现和账户 */
  async function drawMinePaper() {
    const m = mineSet();
    $("#pp-cap-in").value = m.cap;
    let T;
    try { T = await loadTape(); } catch (e) { $("#pp-mine-msg").textContent = "每日记录还没有生成，等下一次收盘更新后再看。"; mineBooks = []; return false; }
    const ds = T.days.map((d) => d.d), start = ds.includes(m.start) ? m.start : ds[0], last = ds[ds.length - 1], o = mineOpt(m.cap);
    $("#pp-start").innerHTML = ds.slice().reverse().map((d) => `<option value="${d}"${d === start ? " selected" : ""}>${d}${d === last ? "（最新，等于现在开始）" : d === ds[0] ? "（最早）" : ""}</option>`).join("");
    mineBooks = ALLKEYS.map((k) => mineBook(T, k, m.cap, start, o)).filter(Boolean);
    const Q = D.paper.plan, no = [!o.boards.gem && "创业板（开通要日均资产 10 万）", !o.boards.star && "科创板（要 50 万）"].filter(Boolean);
    $("#pp-mine-msg").innerHTML = `${no.length ? `这个金额默认不买${no.join("、")}；` : ""}三策略组合最多 ${m.cap >= Q.switch_at ? 13 : 8} 只，两策略组合最多 ${m.cap >= Q.switch_at ? 8 : 5} 只，简单做法 ${Sim.slotsOf(Q.rules.SP, m.cap)} 只（钱越少只数越少，免得手续费太高）；佣金每笔最低 ${Q.min_fee} 元；一手超过每只的额度就换下一只。在你的浏览器里算，金额不会上传。` + (m.cap < 10000 ? ' <span class="up">不到 1 万时手续费占比很高，看下面的历史表现。</span>' : "");
    $("#pp-empty").hidden = start !== last || ds.length < 2;                     // 从最新一天开始：还没到买入那天，看起来像"账户没了"
    $("#pp-empty").innerHTML = `你选的是从 ${md(last)}（最新一天）收盘开始，要到下一个交易日开盘才买，所以现在都是空仓、0%。 <button type="button" class="ghost sm">看从 ${md(ds[0])}跑到现在的</button>`;
    $("#pp-empty button").onclick = () => { $("#pp-start").value = ds[0]; $("#pp-form").requestSubmit(); };
    const pick = $("#pp-rec-pick"), was = pick.value;
    pick.innerHTML = mineBooks.filter((b) => $("#pp-all").checked || isTop(b)).map((b) => `<option value="${b.key}">${esc(b.name)}</option>`).join("");
    if (mineBooks.some((b) => b.key === was)) pick.value = was;
    pick.onchange = drawRec;
    drawRec();
    drawTiers(m.cap);
    return true;
  }
  /** 推荐买什么：这个金额的账户现在该卖、该买、该拿的 */
  function drawRec() {
    const b = mineBooks.find((x) => x.key === $("#pp-rec-pick").value) || mineBooks[0];
    if (!b) return;
    const rows = b.pending_sells.map((x) => { const p = b.positions.find((y) => y.code === x.code && y.from === x.from) || {}; return { ...p, ...x, act: "卖出", o: 0, amt: p.value, say: x.reason }; })
      .concat(b.pending_buys.map((x) => ({ ...(byCode.get(x.code) || {}), ...x, act: x.shares ? "买入" : "买不起", o: 1, say: x.shares ? `${openDay(b.tape_end)}买，涨停就放弃` : x.note })))
      .concat(b.positions.filter((p) => !p.selling).map((p) => ({ ...p, act: "继续拿", o: 2, amt: p.value, say: `${p.buy_date} 买入，${pct(p.ret, 1)}` })));
    const buy = rows.filter((x) => x.act === "买入"), cost = buy.reduce((t, x) => t + x.amt, 0), weak = "ABC".includes(base(b.key)) && !D.market.ok, day = md(b.tape_end);
    const dup = buy.filter((x, i) => buy.findIndex((y) => y.code === x.code) < i);
    $("#pp-rec-t").textContent = `${yuan(b.capital)}按${b.name}做，现在的持仓和单子`;
    $("#pp-rec-s").innerHTML = `从 ${md(b.start)}收盘开始、每一单都照做的模拟账户。按 ${day}收盘的信号：` + (buy.length ? `下一个交易日要买 <b>${buy.length} 只，约 ${yuan(cost)}</b>，买完剩现金约 ${yuan(b.cash - cost + b.pending_sells.reduce((t, x) => t + ((b.positions.find((y) => y.code === x.code) || {}).value || 0), 0))}。` : weak ? "大盘弱势，这个规则现在不开仓。" : "现在没有要买的。") +
      (dup.length ? ` ${dup.map((x) => esc(x.name)).join("、")}被两个策略同时选中，这里各买一份；“今天”页只会让你买一份。` : "");
    $("#pp-rec")._sort = null;
    table($("#pp-rec"), [{ k: "act", t: "操作", left: true, f: (r) => `<span class="tag ${r.act === "买入" ? "up" : r.act === "卖出" ? "down" : ""}">${r.act}</span>` }, C.name,
      { k: "shares", t: "股数" }, { k: "amt", t: "金额", f: (r) => money(r.amt) }, C.price, ...(b.source === "combo" ? [{ k: "from", t: "策略", left: true }] : []), C.code, C.ind, { k: "w", t: "占比", f: (r) => pct(r.amt / b.equity, 0, false), sv: (r) => r.amt }, { k: "say", t: "说明", left: true, f: (r) => esc(r.say || "") }], rows, { empty: weak ? "大盘弱势，不开仓" : "没有信号，空仓等待" });
    const no = b.skipped.filter((x) => x.date === b.tape_end);
    $("#pp-rec-no").hidden = !no.length;
    $("#pp-rec-no").innerHTML = `<summary>信号里跳过的 ${no.length} 只</summary><ul class="plain">${no.map((x) => `<li>${esc(x.name)}（${esc(x.from)}）：${esc(x.why)}</li>`).join("")}</ul>`;
  }
  /** 这个金额的历史表现：在预先算好的几档之间估算 */
  async function drawTiers(cap) {
    if (!TI) { try { TI = await (await fetch("data/capital_tiers.json", { cache: "no-cache" })).json(); } catch (e) { TI = null; } }
    $("#pp-tier-box").hidden = !TI;
    if (!TI) return;
    const cs = TI.caps, x = Math.min(Math.max(cap, cs[0]), cs[cs.length - 1]), i = Math.max(0, Math.min(cs.length - 2, cs.findIndex((c) => c >= x) - 1)), w = (Math.log(x) - Math.log(cs[i])) / (Math.log(cs[i + 1]) - Math.log(cs[i]));
    const at = (k, j) => TI.rules[k][i][j] * (1 - w) + TI.rules[k][i + 1][j] * w;
    $("#pp-tier-t").textContent = `${yuan(cap)}的历史表现`;
    $("#pp-bt")._sort = null;
    const ago = (Z, k, j) => (Z && Z[k] ? Z[k][i][j] * (1 - w) + Z[k][i + 1][j] * w : null);
    table($("#pp-bt"), [{ k: "name", t: "规则", left: true },
      ...(TI.pre ? [{ k: "x", t: "2007–2010", tip: "年化，规则没见过的年份，含 2008 年大跌", f: (r) => pct(r.x, 1), cls: (r) => updn(r.x) }, { k: "y", t: "最大回撤", f: (r) => pct(r.y, 0) }] : []),
      { k: "o", t: "2011–2016", tip: "年化，规则没见过的年份", f: (r) => pct(r.o, 1), cls: (r) => updn(r.o) }, { k: "p", t: "最大回撤", f: (r) => pct(r.p, 0) },
      { k: "a", t: "2017 至今", tip: "年化，规则就是用这段数据挑的", f: (r) => pct(r.a, 1), cls: (r) => updn(r.a) }, { k: "b", t: "最大回撤", f: (r) => pct(r.b, 0) },
      { k: "f", t: "手续费占资产", tip: "平均每年", f: (r) => pct(r.f, 1, false) }, { k: "h", t: "平均仓位", f: (r) => pct(r.h, 0, false) }],
    mineBooks.filter((m) => $("#pp-all").checked || isTop(m)).map((m) => { const k = base(m.key); return { name: m.name, x: ago(TI.pre, k, 0), y: ago(TI.pre, k, 1), o: ago(TI.old, k, 0), p: ago(TI.old, k, 1), a: at(k, 0), b: at(k, 1), f: at(k, 2), h: at(k, 3) }; }));
  }
  let TI = null;                  // capital_tiers.json

  async function paperGroup(g) {
    const P = D.paper, sm = g === "mine", fx = g === "fixed";
    let five = [];
    if (fx) { try { five = await fixedBooks(); } catch (e) { return paperGroup("mine"); } }
    if (sm && !(await drawMinePaper())) { if (!$("#pp-pick").options.length) return paperGroup("big"); return; }
    const all = $("#pp-all").checked, books = fx ? five : (sm ? mineBooks : P.books.filter((b) => (b.group || "big") === g)).filter((b) => all || isTop(b));
    curGroup = g;
    $$("#pp-group button").forEach((b) => {
      const on = b.dataset.g === g;
      b.classList.toggle("on", on);
      b.setAttribute("aria-selected", on);
      b.tabIndex = on ? 0 : -1;
    });
    $("#pp-mine").hidden = $("#pp-mine2").hidden = !sm;
    $("#pp-causes-box").hidden = sm || fx;
    $("#pp-fixed-msg").hidden = !fx;
    $("#pp-all-box").hidden = fx;                       // 每个 5 万元：全部列出来，不用勾选
    curBooks = books;
    $("#pp-sum")._sort = null;
    const t0 = (P.books.find((b) => b.key === "MX") || {}).start, twin = (r) => (r.start === t0 ? (P.books.find((b) => b.key === base(r.key)) || {}).ret : null);       // 起始日不同就不比
    const topCause = (b) => { const e = Object.entries(b.loss_causes || {}).sort((a, c) => c[1] - a[1]); return e.length ? `${e[0][0]}（${e[0][1]} 笔）` : "-"; };
    if (fx) table($("#pp-sum"), [
      { k: "name", t: "做法", left: true, f: (r) => esc(r.name) + (r.spec || "ABC".includes(base(r.key)) ? '<span class="sub">（测试）</span>' : "") },
      { k: "equity", t: "总资产", f: (r) => money(r.equity) },
      { k: "gain", t: "赚了（元）", f: (r) => { const v = Math.round(r.equity - r.capital); return `${v > 0 ? "+" : ""}${money(v)}`; }, cls: (r) => updn(Math.round(r.equity - r.capital)), sv: (r) => r.equity - r.capital },
      { k: "ret", t: "收益", f: (r) => pct(r.ret), cls: (r) => updn(r.ret) },
      { k: "idx_ret", t: "同期沪深300", f: (r) => pct(r.idx_ret), cls: (r) => updn(r.idx_ret) },
      { k: "now", t: "现在", left: true, f: stateLine, sv: stateLine },
      { k: "mdd", t: "最大回撤", f: (r) => pct(r.mdd, 1) },
      { k: "np", t: "持仓", tip: "现在几只 / 最多几只", f: (r) => `${r.positions.length}/${r.slots}`, sv: (r) => r.positions.length },
      { k: "n_closed", t: "已平仓", f: (r) => `${r.n_closed}（赚 ${r.n_win} / 亏 ${r.n_loss}）` },
      { k: "win_rate", t: "胜率", f: (r) => pct(r.win_rate, 0, false) },
      { k: "fees", t: "已付手续费", tip: "佣金（每笔最低 5 元）+ 印花税", f: (r) => money(r.fees) },
    ], books, books.some((b) => Math.abs(b.ret) > 1e-9) ? { sortKey: "ret" } : {});
    else table($("#pp-sum"), [
      { k: "name", t: "账户", left: true }, { k: "start", t: "开始" },
      { k: "equity", t: "总资产", f: (r) => money(r.equity) },
      { k: "ret", t: "总收益", f: (r) => pct(r.ret), cls: (r) => updn(r.ret) },
      ...(sm ? [{ k: "twin", t: "100 万账户收益", tip: "同一种规则，100 万元账户的总收益", f: (r) => pct(twin(r)), cls: (r) => updn(twin(r)), sv: twin },
        { k: "fees", t: "已付手续费", tip: "佣金（每笔最低 5 元）+ 印花税", f: (r) => money(r.fees) }] : []),
      { k: "idx_ret", t: "同期沪深300", f: (r) => pct(r.idx_ret), cls: (r) => updn(r.idx_ret) },
      { k: "ex", t: "超额", f: (r) => pct(r.ret - r.idx_ret), cls: (r) => updn(r.ret - r.idx_ret), sv: (r) => r.ret - r.idx_ret },
      { k: "mdd", t: "最大回撤", f: (r) => pct(r.mdd, 1) },
      { k: "realized", t: "已实现盈亏", f: (r) => money(r.realized), cls: (r) => updn(r.realized) },
      { k: "unrealized", t: "浮动盈亏", f: (r) => money(r.unrealized), cls: (r) => updn(r.unrealized) },
      { k: "np", t: "持仓", f: (r) => `${r.positions.length}/${r.slots}`, sv: (r) => r.positions.length },
      { k: "n_closed", t: "已平仓", f: (r) => `${r.n_closed}（赚 ${r.n_win} / 亏 ${r.n_loss}）` },
      { k: "win_rate", t: "胜率", f: (r) => pct(r.win_rate, 0, false) },
      { k: "avg_win", t: "平均盈利", f: (r) => pct(r.avg_win, 1), cls: (r) => updn(r.avg_win) },
      { k: "avg_loss", t: "平均亏损", f: (r) => pct(r.avg_loss, 1), cls: (r) => updn(r.avg_loss) },
      ...(sm ? [] : [{ k: "cause", t: "最常见亏损原因", left: true, f: topCause }]),
    ], books);
    const ch = mkChart($("#pp-chart"));
    const items = books.map((b) => {
      const sr = line(ch, css(PCOL[base(b.key)] || "--text-secondary"), PDOT[base(b.key)] ? { lineStyle: 1 } : {});
      sr.setData(b.nav.map(([t, v]) => ({ time: t, value: v })));
      return { name: b.name, s: sr, color: css(PCOL[base(b.key)] || "--text-secondary"), dot: PDOT[base(b.key)] };
    });
    const ib = books.find((b) => b.idx && b.idx.length) || books[0];
    if (ib.idx && ib.idx.length) {
      const sr = line(ch, css("--text-secondary"), { lineStyle: 2 });
      sr.setData(ib.idx.map(([t, v]) => ({ time: t, value: v })));
      items.push({ name: "沪深300", s: sr, color: css("--text-secondary") });
    }
    legend($("#pp-legend"), items, ch, (v) => num(v, 4));
    ch.timeScale().fitContent();
    $("#pp-pick").innerHTML = books.map((b) => `<option value="${b.key}">${esc(b.name)}</option>`).join("");
    $("#pp-pick").onchange = () => paperBook($("#pp-pick").value);
    paperBook(books[0].key);
  }
  let curBooks = [], curGroup = "fixed";
  function paperBook(key) {
    const b = curBooks.find((x) => x.key === key);
    if (!b) return;
    const combo = b.source === "combo";
    const sq = b.source === "simple", nx = (D.paper.simple || {}).next;
    const mc = (D.new || {}).machine || {}, rule = base(b.key) === "ML" ? `机器打分最高的 ${b.slots} 只，每只一样多；每 4 周收盘看一次，跌出前 ${b.slots * 3} 名才换${mc.next ? `，下次 ${md(mc.next)}` : ""}；市场偏贵又跌破均线时清仓；不设止损` : b.spec && b.spec.about ? b.spec.about : sq ? `按波动小、换手低、市净率低排名，买最靠前的 ${b.slots} 只，每只一样多；每 4 周收盘看一次，跌出前 ${b.slots * 3} 名才换${nx ? `，下次 ${md(nx)}` : ""}；不设止损` : combo ? `资金平分成 ${b.parts.length} 份，各按自己的规则买卖；每 12 个月重新平分一次` : b.source === "anchor" ? `跟随压舱石调仓（每 4 周），等权 ${b.slots} 只` : b.source === "anchor_small" ? "跟随压舱石小资金版每周调仓，等权 5 只" : b.source === "duli" ? `恐慌时才买，${b.slots} 只，持有 ${b.max_days} 个交易日` : `最多 ${b.slots} 只；收盘涨到 +${(b.take_profit * 100).toFixed(0)}% 或满 ${b.max_days} 个交易日卖出`;
    $("#pp-tiles").innerHTML = [["总资产", money(b.equity)], ["总收益", pct(b.ret)], ["现金", money(b.cash)],
      ["已实现 / 浮动盈亏", `${money(b.realized)} / ${money(b.unrealized)}`],
      ["最好一笔", b.best ? `${esc(b.best.name)} ${pct(b.best.ret, 1)}` : "-"], ["最差一笔", b.worst ? `${esc(b.worst.name)} ${pct(b.worst.ret, 1)}` : "-"],
    ].map(([l, v]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
    ["pos", "closed", "causes", "orders", "skip", "parts"].forEach((id) => { $("#pp-" + id)._sort = null; });
    $("#pp-rule").textContent = "规则：" + rule + "。";
    $("#pp-combo").hidden = !combo && !sq;
    $("#pp-combo-bt").hidden = b.group !== "big";
    $("#pp-combo-t").hidden = $("#pp-parts-box").hidden = !combo;
    const cb = COMBO_BT[base(b.key)];
    $("#pp-combo-bt").innerHTML = cb ? `${cb[0]}${perfText(cb[1])}${cb[2]}` : "";
    if (combo) { $("#pp-combo-t").textContent = b.parts.length === 2 ? "两份资金" : "三份资金"; }
    if (combo) table($("#pp-parts"), [{ k: "name", t: "策略", left: true }, { k: "equity", t: "资金", f: (r) => money(r.equity) },
      { k: "weight", t: "占比", f: (r) => pct(r.weight, 1, false) }, { k: "ret", t: "收益", f: (r) => pct(r.ret), cls: (r) => updn(r.ret) },
      { k: "cash", t: "其中现金", f: (r) => money(r.cash) }, { k: "n", t: "持仓", f: (r) => `${r.n}/${r.slots}` },
      { k: "n_closed", t: "已平仓" }, { k: "win_rate", t: "胜率", f: (r) => pct(r.win_rate, 0, false) }], b.parts);
    const from = combo ? [{ k: "from", t: "策略", left: true }] : [];
    const why = { k: "why", t: "盈亏原因", left: true, f: (r) => (r.cause && r.cause !== "-" ? `<b>${esc(r.cause)}</b>：` : "") + esc(r.why || "") };
    table($("#pp-pos"), [...from, C.name, C.code, C.ind, { k: "buy_date", t: "买入日" }, { k: "buy_px", t: "买入价", f: (r) => num(r.buy_px) },
      C.price, C.chg, { k: "shares", t: "股数" }, { k: "value", t: "市值", f: (r) => money(r.value) },
      { k: "weight", t: "仓位", f: (r) => pct(r.weight, 0, false) },
      { k: "pnl", t: "浮动盈亏", f: (r) => money(r.pnl), cls: (r) => updn(r.pnl) },
      { k: "ret", t: "收益率", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) },
      { k: "days", t: "持有天数" },
      { k: "selling", t: "", f: (r) => (r.selling ? '<span class="warn">等开盘卖出</span>' : ""), sv: (r) => +r.selling }, why],
      b.positions, { sortKey: "ret", empty: "空仓" });
    table($("#pp-closed"), [{ k: "sell_date", t: "卖出日", left: true }, ...from, C.name, C.code, C.ind,
      { k: "buy_date", t: "买入日" }, { k: "buy_px", t: "买入价", f: (r) => num(r.buy_px) }, { k: "sell_px", t: "卖出价", f: (r) => num(r.sell_px) },
      { k: "days", t: "持有天数" }, { k: "pnl", t: "盈亏(元)", f: (r) => money(r.pnl), cls: (r) => updn(r.pnl) },
      { k: "ret", t: "收益率", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) },
      { k: "exit_reason", t: "卖出原因", left: true, f: (r) => esc(r.exit_reason) }, why],
      b.closed, { sortKey: "sell_date", empty: "还没有平仓的交易" });
    const cs = Object.entries(b.loss_causes || {}).map(([k, n]) => ({ k, n }));
    table($("#pp-causes"), [{ k: "k", t: "原因", left: true }, { k: "n", t: "笔数" }], cs, { sortKey: "n", empty: "还没有亏损的交易" });
    const od = b.pending_sells.map((o) => ({ from: o.from, code: o.code, act: "卖出", name: (b.positions.find((p) => p.code === o.code) || {}).name, why: o.reason }))
      .concat(b.pending_buys.map((o) => ({ from: o.from, code: o.code, act: "买入", name: o.name, why: o.note })));
    table($("#pp-orders"), [{ k: "act", t: "操作", cls: (r) => (r.act === "买入" ? "up" : "down") }, ...from, C.name, C.code,
      { k: "why", t: "原因", left: true, f: (r) => esc(r.why || "") }], od, { empty: "无" });
    table($("#pp-skip"), [{ k: "date", t: "日期", left: true }, { k: "what", t: "操作" }, ...from, C.name, C.code,
      { k: "why", t: "原因", left: true, f: (r) => esc(r.why) }], b.skipped, { empty: "无" });
  }

  // ---------------------------------------------------------------- 压舱石
  function renderAnchor() {
    const a = D.anchor;
    if (!a) { $("#an-state").textContent = "暂无数据。"; return; }
    const warn = a.holdings.filter((h) => h.warn).length;
    $("#an-state").textContent = `上次调仓 ${a.last_rebalance || "-"}，下次 ${a.next_rebalance} 收盘。` +
      (warn ? `有 ${warn} 只已跌出前 ${a.keep_rank} 名，下次可能卖出。` : `持仓都还在前 ${a.keep_rank} 名以内。`);
    const capEl = $("#an-cap");
    capEl.value = localStorage.getItem("anchor-cap") || "";
    const draw = () => {
      const cap = parseFloat(capEl.value) || 0;
      const per = cap / Math.max(1, a.hold);
      const cols = [C.name, C.code, C.ind, C.price, C.chg,
        { k: "since", t: "买入日" }, { k: "entry", t: "买入参考价", f: (r) => num(r.entry) },
        { k: "ret", t: "持有以来", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) },
        { k: "rank", t: "当前排名", f: (r) => r.rank ?? "池外" },
        { k: "turnover", t: "日均换手(120日)", f: (r) => pct(r.turnover, 2, false) },
        { k: "warn", t: "提示", left: true, f: (r) => (r.warn ? `<span class="warn">⚠ 已跌出前${a.keep_rank}，下次调仓可能卖出</span>` : ""), sv: (r) => +r.warn }];
      if (cap > 0) cols.push({ k: "sh", t: "建议股数", f: (r) => (r.price > 0 ? Math.floor(per / r.price / 100) * 100 : "-"),
        sv: (r) => (r.price > 0 ? per / r.price : 0) });
      table($("#an-hold"), cols, a.holdings, { sortKey: "rank", asc: true });
    };
    capEl.oninput = () => { localStorage.setItem("anchor-cap", capEl.value); draw(); };
    draw();
    $("#an-chg-title").textContent = `本次调仓（${a.last_rebalance || "-"} 收盘决定，下一交易日开盘执行）`;
    table($("#an-buy"), [C.name, C.code, C.price], a.buys, { empty: "无" });
    table($("#an-sell"), [C.name, C.code, C.price, { k: "since", t: "买入日" },
      { k: "ret", t: "持有收益", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) }], a.sells, { empty: "无" });
    const held = new Set(a.holdings.map((h) => h.code));
    table($("#an-top"), [{ k: "rank", t: "排名" }, C.name, C.code,
      { k: "turnover", t: "日均换手(120日)", f: (r) => pct(r.turnover, 2, false) },
      { k: "h", t: "", f: (r) => (held.has(r.code) ? "持有中" : ""), sv: (r) => +held.has(r.code) }], a.top, { sortKey: "rank", asc: true });
    table($("#an-hist"), [{ k: "date", t: "日期", left: true }, { k: "action", t: "操作", cls: (r) => (r.action === "买入" ? "up" : "down") },
      C.name, C.code, { k: "price", t: "价格", f: (r) => num(r.price) }], (a.history || []).slice().reverse(), { empty: "暂无" });
  }

  function renderHeader() {
    const m = D.market;
    $("#meta").textContent = `更新于 ${D.time}（${D.mode === "close" ? "收盘" : "盘中"}）· 数据日期 ${D.date} · 全市场 ${S.length} 只`;
    const idxs = m.indices && m.indices.length ? m.indices : [{ name: "沪深300", close: m.close, ma_w: m.ma_w, ok: m.ok }];
    $("#badges").innerHTML = idxs.map((x) =>
      `<span class="badge" title="20周均线 ${num(x.ma_w)}；只做参考"><small>${esc(x.name)} · ${x.ok ? "在" : "低于"}20周线</small><b>${num(x.close)}` +
      (isNum(x.chg) ? `<span class="${updn(x.chg)}">${pct(x.chg)}</span>` : "") + "</b></span>").join("");
    $("#intraday-note").hidden = D.mode !== "intraday";
  }

  // ---------------------------------------------------------------- 选股信号
  function renderSignals() {
    const buy = S.filter((s) => s.buy);
    const watch = S.filter((s) => s.watch);
    const filt = S.filter((s) => s.filt).length;
    const trend = S.filter((s) => s.filt && s.trend).length;
    $("#tiles").innerHTML = [
      ...Object.entries(D.strategies || {}).map(([k, v]) => [`${k} ${v.name} 买入`, S.filter((s) => s["s" + k] === "buy").length]),
      ["原规则 买入", buy.length], ["扭亏股", (D.turns || []).length], ["通过过滤", filt],
    ].map(([l, v]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
    table($("#buy-table"), [C.name, C.code, C.ind, C.price, C.chg, C.rsi5, C.div, C.vr, C.dist, C.indr, C.rs,
      C.margin, C.flow, C.score, C.stop], buy, { sortKey: "score", empty: "今天没有买入信号" });
    table($("#watch-table"), [C.name, C.code, C.ind, C.price, C.chg, C.rsi, C.rsi5, C.div, C.macd, C.dist, C.ret20,
      C.rs, C.score], watch, { sortKey: "score", empty: "观察名单为空" });
    const setupTxt = { rsi: `近5日 RSI&lt;${D.cfg.oversold} 或底背离`, pullback: "回踩20/60日均线且缩量",
      either: `近5日 RSI&lt;${D.cfg.oversold}、底背离或回踩均线缩量` }[D.setup || "rsi"];
    const fc = D.fund_cfg || {};
    const ex = [fc.loss_filter && `连续${fc.loss_quarters}季扣非亏损`, fc.goodwill_filter && "1–4月商誉/净资产过高",
      fc.mcap_filter && `流通市值&lt;${(fc.min_float_mv / 1e8).toFixed(0)}亿`, fc.unlock_filter && "30天内大额解禁",
      fc.pledge_filter && `大股东质押&gt;${(fc.pledge_max * 100).toFixed(0)}%`].filter(Boolean);
    $("#buy-hint").innerHTML = `周线向上 + ${setupTxt} + 今天 MACD 金叉 + 放量` +
      (D.rs_rank_min > 0 ? ` + 120日强度前 ${((1 - D.rs_rank_min) * 100).toFixed(0)}%` : "") +
      (ex.length ? `；已排除：${ex.join("、")}` : "") + "。点一行看K线。";
    const turns = (D.turns || []).map((t) => ({ ...(byCode.get(t.code) || {}), ...t }));
    table($("#turn-table"), [C.name, C.code, C.ind, C.price, C.chg,
      { k: "src", t: "来源", left: true },
      { k: "period", t: "扭亏季度", f: (r) => r.period || "-" },
      { k: "dedt", t: "单季扣非(亿)", f: (r) => num(r.dedt), cls: (r) => updn(r.dedt) },
      { k: "prior", t: "此前连亏季数", f: (r) => r.prior ?? "-" },
      { k: "rev_yoy", t: "营收同比", f: (r) => pct(r.rev_yoy, 1), cls: (r) => updn(r.rev_yoy) },
      { k: "fc", t: "预告净利润(亿)", f: (r) => (r.fc_low != null ? `${num(r.fc_low)}~${num(r.fc_high)}（${r.fc_period}）` : "-"), sv: (r) => r.fc_low },
      C.trend, C.rsi, C.macd, C.rsr, C.excl], turns, { sortKey: "dedt", empty: "当前没有扭亏股" });
    renderStrats();
    const notes = [...(D.notes || [])];
    if (D.margin_label && D.margin_label !== "-") notes.push("融资余额对比：" + D.margin_label);
    $("#notes").innerHTML = notes.map((n) => "· " + esc(n)).join("<br>");
  }

  // 标准 A/B/C：形态 → 开仓条件 → 再筛 → 优先顺序。全部按 config 里的参数写，和选股程序一致
  const RULES = {
    A: (p) => [`周线向上`, `近 5 日最低价碰到 ${p.touch_ma} 日均线，RSI 最低值在 ${p.rsi_low}~${p.rsi_high}，前 5 日缩量`, `今天收盘高于昨日最高价并站上 5 日线，量比 &gt; ${p.vol_ratio}`],
    B: (p) => [`${p.ma_long} 日均线没有下降`, has(p, "oversold") && `近 5 日 RSI &lt; ${p.oversold} 或底背离`, `MACD 柱在零轴下${has(p, "macd_turn") ? "并且拐头" : "（短线还在调整）"}`, "今天收阳且收涨"],
    C: (p) => [`周线向上`, `前 ${p.box_days} 日箱体振幅 ≤ ${(p.box_max_range * 100).toFixed(0)}%`, `今天放量（量比 &gt; ${p.vol_ratio}）${has(p, "breakout") ? "突破箱体最高价" : ""}，RSI ${p.rsi_min}~${p.rsi_max}`],
  };
  const has = (p, k) => !(p.skip || []).includes(k);
  const ORDER = { vol: "20 日波动率最小", turnover: "20 日换手率最低", small_cap: "流通市值最小" };
  const P0 = (x) => `${Math.round(x * 100)}%`;
  function envText(p) {
    const e = p.env || {};
    return [e.market_ma && `沪深300 在 ${e.market_ma} 周均线上方`, e.sector_top && `所在行业 20 日涨幅排在前 ${P0(1 - e.sector_top)}`].filter(Boolean).join("；");
  }
  function pickText(p) {
    const k = p.pick || {};
    return [k.turnover_max && `换手率在最低的 ${P0(k.turnover_max)} 里`, k.pb_max && `市净率在最低的 ${P0(k.pb_max)} 里`, k.order && `按${ORDER[k.order]}排，只取前 ${k.top} 只`].filter(Boolean).join("；");
  }
  function btLine(k) {
    const x = btOf(k);
    if (!x) return "还没有回测数据";
    const b = x.summary, old = (x.steps || [])[0];
    return `年化 <b class="${updn(b.cagr)}">${pct(b.cagr, 1)}</b>（2017–2022 年 ${pct(b.train, 1)}，2023 年以后 ${pct(b.valid, 1)}），最大回撤 ${pct(b.mdd, 0)}` +
      (old ? `；最早的规则（${esc(old.name.replace(/^旧规则（|）$/g, ""))}）是 ${pct(old.cagr, 1)}` : "");
  }
  /** 新做法：机器选股现在的名单 */
  function drawMachine() {
    const N = D.new || {}, m = N.machine, g = N.gate;
    $("#ml-box").hidden = !m;
    if (!m) return;
    $("#ml-hint").innerHTML = `每只股票看 40 个量价和财报指标，由机器用过去 20 年的数据学出来的办法打分。每 4 周收盘打一次，买前 10 名，跌出前 30 名才换。` +
      (m.last ? `这份名单是 <b>${md(m.last)}</b>排的，下次 ${md(m.next)}。` : "第一份名单在今天收盘后生成。") +
      (g ? `防火门现在<b>${g.shut ? "关着，不买" : "开着"}</b>：上个月底市净率中位数 ${num(g.pb)}，历史中位数 ${num(g.mid)}（${g.rich ? "偏贵" : "偏便宜"}），沪深300 ${g.weak ? "低于" : "高于"} 20 周均线；又贵又低于均线才关。` : "") +
      " 名单里有不少小公司和刚大跌过的股票，只供观察。";
    const cols = [{ k: "rank", t: "名次" }, C.name, C.code, C.ind, C.price, C.chg, C.ret20, { k: "float_mv", t: "流通市值(亿)", f: (r) => num(r.float_mv, 0) }, C.dedt, C.excl], rows = m.shut ? [] : m.list.slice(0, 30).map((c, i) => ({ ...(byCode.get(c) || { code: c }), rank: i + 1 })), empty = m.shut ? "防火门关着，先不买" : "收盘后才有";
    table($("#ml"), cols, rows.slice(0, 10), { sortKey: "rank", asc: true, empty });
    table($("#ml2"), cols, rows.slice(10), { sortKey: "rank", asc: true, empty });
  }
  /** 试过的新方向 */
  function drawTests() {
    const X = ID && ID.tests;
    $("#tests-box").hidden = !X;
    if (X) table($("#tests"), [{ k: "name", t: "做法", left: true }, { k: "a", t: "2007–2010" }, { k: "b", t: "2011–2016" }, { k: "c", t: "2017 至今" }, { k: "say", t: "结论", left: true }], X);
  }
  /** 机器选股的规则：删一条、加一条有没有更好 */
  function drawRules() {
    $("#mr-box").hidden = !MR;
    if (!MR) return;
    $("#mr-hint").textContent = MR.intro;
    const p = (k) => (r) => pct(r[k], 1), cols = [{ k: "name", t: "改法", left: true }, { k: "a1", t: "2008–2016 年化差", f: p("a1") }, { k: "d1", t: "回撤差", f: p("d1") }, { k: "a2", t: "2017–2026 年化差", f: p("a2") }, { k: "d2", t: "回撤差", f: p("d2") }, { k: "say", t: "结论", left: true }];
    table($("#mr"), cols, MR.top);
    table($("#mr2"), cols, MR.rows);
    $("#mr-sum").textContent = `全部 ${MR.rows.length} 种单项`;
    $("#mr-grid").textContent = MR.grid;
    const two = (a, d) => (r) => `${pct(r[a], 1)} / ${pct(r[d], 0)}`;
    table($("#mr-w"), [{ k: "name", t: "做法", left: true }, { k: "all", t: "2008–2026 年化", f: p("all") }, { k: "dd", t: "最大回撤", f: (r) => pct(r.dd, 0) }, { k: "a1", t: "2008–2016 年化 / 回撤", f: two("a1", "d1") }, { k: "a2", t: "2017–2026 年化 / 回撤", f: two("a2", "d2") },
      { k: "y", t: "2026 年", f: p("y") }, { k: "lose3", t: "拿 3 年亏钱", f: (r) => pct(r.lose3, 0, false) }], MR.whole || []);
  }
  /** 同样的三条改法用到其他做法上 */
  function drawOtherRules() {
    $("#or-box").hidden = !OR;
    if (!OR) return;
    const two = (k, a, d) => (r) => `${pct(r[k][a], 1)} / ${pct(r[k][d], 0)}`, key = (k, a) => `${k}.${a}`;
    const b = Object.values(OR.bench)[0], rows = OR.rows.map((r) => ({ ...r, ...Object.fromEntries(["now", "new"].flatMap((k) => ["all", "a1", "a2", "y"].map((a) => [key(k, a), r[k][a]]))) }));
    $("#or-hint").textContent = `每格是年化 / 最大回撤，5 万元，按三条都改以后的年化从高到低排。机器选股是 10 只、全部买股票；新方案是上面那种，机器 3 只占三分之二，标普500 和黄金各六分之一。同期全市场每只都买一点：2008–2026 年 ${pct(b[0], 1)}，2017–2026 年 ${pct(b[2], 1)}。`;
    table($("#or"), [{ k: "name", t: "做法", left: true }, { k: key("now", "all"), t: "2008–2026 现在", f: two("now", "all", "dd") }, { k: key("new", "all"), t: "三条都改", f: two("new", "all", "dd") }, { k: key("now", "a2"), t: "2017–2026 现在", f: two("now", "a2", "d2") },
      { k: key("new", "a2"), t: "三条都改", f: two("new", "a2", "d2") }, { k: key("new", "y"), t: "2026 年（改后）", f: (r) => pct(r.new.y, 1) }, { k: "say", t: "三条有没有用", left: true }], rows);
  }
  /** 本金从 5 万到 50 万 */
  function drawCapRows() {
    $("#cr-box").hidden = !CR;
    if (!CR) return;
    const flat = (x) => x.map((r) => ({ name: r.name, ...Object.fromEntries(r.by.flatMap((q, i) => [[`all${i}`, q.all], [`a2${i}`, q.a2]])), by: r.by })), rows = flat(CR.rows);
    const cols = (k, d) => [{ k: "name", t: "做法", left: true }, ...CR.caps.map((c, i) => ({ k: k + i, t: `${c / 10000} 万`, f: (r) => `${pct(r.by[i][k], 1)} / ${pct(r.by[i][d], 0)}` }))];
    table($("#cr"), cols("all", "dd"), rows);
    table($("#cr2"), cols("a2", "d2"), rows);
    table($("#cr3"), cols("all", "dd"), flat(CR.main));
  }
  function renderStrats() {
    drawMix();
    drawMachine();
    drawRules();
    drawOtherRules();
    drawCapRows();
    drawTests();
    const st = D.strategies || {}, A = D.abc || {};
    const ks = Object.keys(st);
    $("#bt-warn").innerHTML = D.market.ok
      ? "今天大盘强势（沪深300 在 20 周均线上方），A、B、C 可以出买入信号。"
      : "今天大盘弱势（沪深300 低于 20 周均线），<b>A、B、C 不开仓</b>。观察名单是大盘转强时会优先买的股票。";
    const cnt = (k, t) => S.filter((x) => x["s" + k] === t).length;
    $("#strats").innerHTML = ks.map((k) => `<h2>标准 ${k} ${esc(st[k].name)}：买入信号 ${cnt(k, "buy")} 只 · 观察 ${cnt(k, "watch")} 只</h2>
        <dl class="rule"><dt>形态</dt><dd>${RULES[k] ? RULES[k](st[k]).filter(Boolean).join("；") : ""}</dd>
        <dt>开仓条件</dt><dd>${envText(st[k])}</dd><dt>挑哪几只</dt><dd>${pickText(st[k])}</dd>
        <dt>卖出</dt><dd>收盘涨 ${P0(st[k].exit.take_profit)} 或持有满 ${st[k].exit.max_hold} 个交易日，第二天开盘卖；不设止损</dd>
        <dt>回测</dt><dd>${btLine(k)}</dd></dl>
        <div class="tbl-wrap"><table id="sb-${k}"></table></div>
        <details class="watch"><summary>观察名单（${cnt(k, "watch")} 只，按优先顺序）${A[k] ? `；形态符合 ${A[k].n_form} 只，筛完剩 ${A[k].n_cand} 只` : ""}</summary><div class="tbl-wrap"><table id="sw-${k}"></table></div></details>`).join("");
    const cols = [{ k: "rank", t: "优先" }, C.name, C.code, C.ind, C.price, C.chg,
      { k: "vol", t: "20日波动", f: (r) => pct(r.vol, 2, false) }, { k: "turnover", t: "日均换手", f: (r) => pct(r.turnover, 2, false) },
      { k: "pb", t: "市净率", f: (r) => num(r.pb) }, { k: "fmv2", t: "流通市值(亿)", f: (r) => num(r.fmv2, 0) }, C.rsi, C.vr, C.excl];
    ks.forEach((k) => {
      const rows = ((A[k] || {}).rows || []).map((x) => ({ ...(byCode.get(x.code) || {}), ...x, fmv2: x.float_mv }));
      table($("#sb-" + k), cols, rows.filter((x) => x["s" + k] === "buy"), { sortKey: "rank", asc: true, empty: A[k] && !A[k].market_ok ? "大盘弱势，今天不开仓" : "今天没有信号" });
      table($("#sw-" + k), cols, rows.filter((x) => x["s" + k] === "watch"), { sortKey: "rank", asc: true, empty: "（无）" });
    });
  }

  // ---------------------------------------------------------------- 全市场
  const AC = [C.name, C.code, C.score, C.ind, C.price, C.chg, C.amt, C.fmv, C.rsi, C.wrsi, C.macd, C.trend, C.dist, C.vr,
    C.ret20, C.rsr, C.indr, C.dedt, C.loss, C.excl, C.sig];
  let page = 0;
  const SIZE = 50;
  function initAll() {
    const inds = [...new Set(S.map((s) => s.industry).filter(Boolean))].sort((a, b) => a.localeCompare(b, "zh"));
    $("#f-ind").innerHTML += inds.map((i) => `<option>${esc(i)}</option>`).join("");
    $$("#tab-all .filters input, #tab-all .filters select").forEach((el) =>
      el.addEventListener("input", () => { page = 0; renderAll(); }));
    $("#f-reset").onclick = () => {
      $$("#tab-all .filters input").forEach((el) => (el.type === "checkbox" ? (el.checked = el.id === "f-filt") : (el.value = "")));
      $("#f-ind").value = "";
      $("#f-sig").value = "";
      page = 0;
      renderAll();
    };
    $("#f-csv").onclick = exportCsv;
    $("#all-table")._sort = { key: "score", asc: false };
    renderAll();
  }
  function filtered() {
    const q = $("#f-q").value.trim().toLowerCase();
    const ind = $("#f-ind").value;
    const sig = $("#f-sig").value;
    const rmin = parseFloat($("#f-rmin").value), rmax = parseFloat($("#f-rmax").value);
    const amt = parseFloat($("#f-amt").value);
    const smin = parseFloat($("#f-smin").value), ck = (id) => $(id).checked;
    return S.filter((s) =>
      (!q || s.code.includes(q) || (s.name || "").toLowerCase().includes(q)) &&
      (!ind || s.industry === ind) &&
      (!ck("#f-filt") || s.filt) && (!ck("#f-trend") || s.trend) && (!ck("#f-os") || (isNum(s.rsi5) && s.rsi5 < D.cfg.oversold)) &&
      (!ck("#f-div") || s.div) && (!ck("#f-gold") || s.macd === "金叉") && (!ck("#f-rs") || s.rs) &&
      (!ck("#f-safe") || !s.excl) && (!ck("#f-turn") || s.turn) &&
      (!sig || (sig === "O" ? s.buy || s.watch : s["s" + sig])) &&
      (isNaN(rmin) || (isNum(s.rsi) && s.rsi >= rmin)) && (isNaN(rmax) || (isNum(s.rsi) && s.rsi <= rmax)) &&
      (isNaN(smin) || (isNum(s.score) && s.score >= smin)) &&
      (isNaN(amt) || (isNum(s.amt20) && s.amt20 >= amt)));
  }
  let lastSorted = [];
  function renderAll() {
    const rows = filtered();
    const pages = Math.max(1, Math.ceil(rows.length / SIZE));
    page = Math.min(page, pages - 1);
    lastSorted = table($("#all-table"), AC, rows, { page, size: SIZE, rerender: renderAll, empty: "没有符合条件的股票" });
    $("#all-count").textContent = `符合条件 ${rows.length} 只`;
    $("#pager").innerHTML = `<button class="ghost" ${page ? "" : "disabled"} data-p="${page - 1}">上一页</button>` +
      `<span class="sub">${page + 1} / ${pages}</span>` +
      `<button class="ghost" ${page < pages - 1 ? "" : "disabled"} data-p="${page + 1}">下一页</button>`;
    $$("#pager button").forEach((b) => b.onclick = () => { page = +b.dataset.p; renderAll(); });
  }
  function exportCsv() {
    const cols = AC.filter((c) => c.k !== "sig");
    const lines = [cols.map((c) => c.t).join(",")].concat(lastSorted.map((r) =>
      cols.map((c) => { const v = r[c.k]; return typeof v === "string" ? `"${v.replace(/"/g, '""')}"` : (v ?? ""); }).join(",")));
    const blob = new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `选股_${D.date}.csv`;
    a.click();
  }

  // ---------------------------------------------------------------- K线（腾讯 JSONP，前复权）
  const kCache = new Map();
  function normCode(c) {
    c = String(c).trim().toLowerCase();
    if (/^(sh|sz|bj)\d{6}$/.test(c)) return c;
    c = c.replace(/\D/g, "").padStart(6, "0");
    return ("569".includes(c[0]) ? "sh" : "03".includes(c[0]) ? "sz" : "bj") + c;
  }
  function loadKline(code, n = 320) {
    if (kCache.has(code)) return kCache.get(code);
    const p = tencentK(code, n).catch(() => thsK(code, n));
    p.catch(() => kCache.delete(code));
    kCache.set(code, p);
    return p;
  }
  // 同花顺前复权全历史（JSONP，回调名固定）
  function thsK(code, n) {
    return new Promise((resolve, reject) => {
      const cb = `quotebridge_v6_line_hs_${code.slice(2)}_01_all`;
      const s = document.createElement("script");
      const timer = setTimeout(() => { done(); reject(new Error("超时")); }, 10000);
      const done = () => { clearTimeout(timer); s.remove(); delete window[cb]; };
      window[cb] = (j) => {
        try {
          const pr = j.price.split(",").map(Number), vol = j.volumn.split(","), md = j.dates.split(",");
          let yrs = [];
          j.sortYear.forEach(([y, c]) => { for (let i = 0; i < c; i++) yrs.push(y); });
          yrs = yrs.slice(0, md.length);
          const pf = +j.priceFactor, out = [];
          for (let i = Math.max(0, md.length - n); i < md.length; i++) {
            const lo = pr[4 * i];
            out.push({ time: `${yrs[i]}-${md[i].slice(0, 2)}-${md[i].slice(2)}`, open: (lo + pr[4 * i + 1]) / pf,
              high: (lo + pr[4 * i + 2]) / pf, low: lo / pf, close: (lo + pr[4 * i + 3]) / pf, volume: +vol[i] / 100 });
          }
          resolve(out);
        } catch (e) { reject(e); }
        done();
      };
      s.onerror = () => { done(); reject(new Error("K线加载失败")); };
      s.src = `https://d.10jqka.com.cn/v6/line/hs_${code.slice(2)}/01/all.js`;
      document.head.appendChild(s);
    });
  }
  function tencentK(code, n) {
    return new Promise((resolve, reject) => {
      const v = "kl_" + code + "_" + Date.now();
      const s = document.createElement("script");
      s.src = `https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?_var=${v}&param=${code},day,,,${n},qfq&r=${Math.random()}`;
      const done = () => { s.remove(); delete window[v]; };
      s.onload = () => {
        try {
          const d = window[v].data[code];
          const arr = d.qfqday || d.day || [];
          if (!arr.length) throw new Error("没有数据");          // 换同花顺再试
          resolve(arr.map((x) => ({ time: x[0], open: +x[1], close: +x[2], high: +x[3], low: +x[4], volume: +x[5] })));
        } catch (e) { reject(e); }
        done();
      };
      s.onerror = () => { done(); reject(new Error("K线加载失败")); };
      document.head.appendChild(s);
    });
  }

  // 指标
  const ema = (a, n) => { const k = 2 / (n + 1); let e; return a.map((x, i) => (e = i ? x * k + e * (1 - k) : x)); };
  const sma = (a, n) => a.map((_, i) => (i < n - 1 ? null : a.slice(i - n + 1, i + 1).reduce((s, x) => s + x, 0) / n));
  function rsiArr(c, n = 14) {
    let up = 0, dn = 0;
    return c.map((x, i) => {
      if (!i) return null;
      const d = x - c[i - 1];
      up = (up * (n - 1) + Math.max(d, 0)) / n;
      dn = (dn * (n - 1) + Math.max(-d, 0)) / n;
      return i < n ? null : dn === 0 ? 100 : 100 - 100 / (1 + up / dn);
    });
  }

  // ---------------------------------------------------------------- 图表工具
  /** 滚轮和触控板留给页面滚动；左右拖动可以看以前的，但拖不出数据的两头（以前能一直推到只剩最早两根 K 线） */
  function mkChart(el, { timeScale = {}, ...extra } = {}) {
    el.innerHTML = "";
    return LWC.createChart(el, Object.assign({
      autoSize: true,
      layout: { background: { type: "solid", color: css("--surface-1") }, textColor: css("--text-secondary"), fontSize: 11 },
      grid: { vertLines: { color: css("--grid") }, horzLines: { color: css("--grid") } },
      rightPriceScale: { borderColor: css("--border") },
      timeScale: { borderColor: css("--border"), fixLeftEdge: true, fixRightEdge: true, ...timeScale },
      handleScroll: { mouseWheel: false, vertTouchDrag: false },
      handleScale: { mouseWheel: false },
      crosshair: { mode: 0 },
      localization: { locale: "zh-CN" },
    }, extra));
  }
  const line = (ch, color, o = {}) => ch.addLineSeries(Object.assign({ color, lineWidth: 2, priceLineVisible: false, lastValueVisible: false }, o));
  function legend(el, items, ch, fmt) {
    const draw = (vals) => {
      el.innerHTML = items.map((it, i) =>
        `<span><i style="background:${it.dot ? `repeating-linear-gradient(90deg, ${it.color} 0 3px, transparent 3px 6px)` : it.color}"></i>${it.name}${vals ? " <b>" + (vals[i] ?? "-") + "</b>" : ""}</span>`).join("");
    };
    draw(null);
    if (ch) ch.subscribeCrosshairMove((p) => {
      if (!p || !p.time) return draw(null);
      draw(items.map((it) => { const d = p.seriesData.get(it.s); return d ? fmt(d.value ?? d.close, it) : null; }));
    });
  }

  // ---------------------------------------------------------------- 个股详情
  let dCharts = [], dBars = 0, dOpen = 0;       // dOpen：第几次打开，K 线回来得晚时用来判断还要不要画
  function dRange(n) {                          // 最近 n 根，0 = 全部
    if (!dCharts.length) return;
    $$("#d-range button").forEach((b) => { const on = +b.dataset.n === n; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    dCharts[0].timeScale().setVisibleLogicalRange({ from: n ? Math.max(0, dBars - n) : 0, to: dBars - 1 });
  }
  $$("#d-range button").forEach((b) => { b.onclick = () => dRange(+b.dataset.n); });
  async function openStock(code) {
    const me = ++dOpen;
    const s = byCode.get(code) || { code };
    $("#drawer").hidden = false;
    $("#d-title").textContent = `${s.name || ""} ${code}`;
    $("#d-sub").textContent = s.industry ? s.industry + (s.halt || s.etf ? "" : ` · 行业排名 ${pct(s.ind_rank, 0, false)}`) : "";
    const kv = s.halt ? [["停牌前收盘", num(s.price)], ["状态", "今天停牌，没有成交"]] : s.etf ? [["现价", `<span class="${updn(s.chg)}">${num(s.price, 3)} (${pct(s.chg)})</span>`], ["是什么", "场内基金，像股票一样买卖"]] : s.price ? [
      ["现价", `<span class="${updn(s.chg)}">${num(s.price)} (${pct(s.chg)})</span>`], ["日RSI", num(s.rsi, 0)],
      ["周RSI", num(s.wrsi, 0)], ["MACD", s.macd], ["周线趋势", s.trend ? "向上" : "否"],
      ["距20周线", pct(s.ma_dist, 1)], ["20周均线", num(s.ma_w)], ["ATR(14)", num(s.atr)],
      ["止损参考", num(s.price - D.atr_mult * s.atr)], ["20日涨幅", pct(s.ret20, 1)], ["量比", num(s.vol_ratio)],
      ["强度排名", pct(s.rs_rank, 0, false)], ["流通市值", isNum(s.float_mv) ? num(s.float_mv, 0) + "亿" : "-"],
      ["单季扣非", isNum(s.last_dedt) ? num(s.last_dedt) + "亿" : "-"], ["连亏季数", s.loss_streak ?? "-"],
      ["商誉/净资产", pct(s.gw_ratio, 0, false)], ["大股东质押", pct(s.pledge, 0, false)],
      ["30天解禁", pct(s.unlock30, 1, false)], ["股东户数变化", pct(s.holders_chg, 1)],
      ["风险", s.excl ? `<span class="warn">⚠ ${esc(s.excl)}</span>` : "无"],
    ] : [];
    $("#d-kv").innerHTML = kv.map(([k, v]) => `<div><span>${k}</span>${v}</div>`).join("");
    $("#d-score").innerHTML = !s.price || s.halt || s.etf ? "" : !isNum(s.score) ? '<p class="sub">总分：没通过基础过滤（ST、成交太少、快要大额解禁、今天涨停等），不打分。</p>'
      : `<div class="sc-t"><b>总分 ${s.score}</b><span class="sub">${s.score >= 60 ? "偏高" : s.score < 40 ? "偏低，历史上这类股票平均跑输" : "中间"} · 不是买入信号；策略选中的股票不用看它</span></div>` +
        s.parts.map((x, i) => `<div class="sc-r" title="${PARTS[i][1]}"><span>${PARTS[i][0]}</span><i><u style="width:${x * 5}%"></u></i><b>${x}</b></div>`).join("");
    dCharts.forEach((c) => c.remove());
    dCharts = [];
    $("#d-status").textContent = "K线加载中…";
    let k;
    try { k = await loadKline(code); } catch (e) { if (me === dOpen) $("#d-status").textContent = "K线加载失败（腾讯、同花顺接口都没取到），稍后再试。"; return; }
    if (me !== dOpen) return;
    if (!k.length) { $("#d-status").textContent = "没有K线数据"; return; }
    $("#d-status").textContent = "K线为前复权日线（腾讯或同花顺行情）。";
    const close = k.map((x) => x.close);
    const t = k.map((x) => x.time);
    const up = css("--up"), dn = css("--down"), s1 = css("--series-1"), s2 = css("--series-2");

    const same = { rightPriceScale: { borderColor: css("--border"), minimumWidth: 64 } };      // 三张图右边一样宽，上下的日期才对得齐
    const ck = mkChart($("#d-k"), same);
    const cs = ck.addCandlestickSeries({ upColor: up, downColor: dn, borderUpColor: up, borderDownColor: dn, wickUpColor: up, wickDownColor: dn });
    cs.setData(k.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })));
    const vol = ck.addHistogramSeries({ priceScaleId: "vol", priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false });
    ck.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    vol.setData(k.map((x) => ({ time: x.time, value: x.volume, color: (x.close >= x.open ? up : dn) + "66" })));
    const ma20 = line(ck, s1), ma60 = line(ck, s2);
    const m20 = sma(close, 20), m60 = sma(close, 60);
    ma20.setData(t.map((time, i) => ({ time, value: m20[i] })).filter((d) => d.value != null));
    ma60.setData(t.map((time, i) => ({ time, value: m60[i] })).filter((d) => d.value != null));
    legend($("#d-legend"), [{ name: "收盘", s: cs, color: up }, { name: "MA20", s: ma20, color: s1 }, { name: "MA60", s: ma60, color: s2 }],
      ck, (v) => num(v));

    const e26 = ema(close, 26);
    const dif = ema(close, 12).map((x, i) => x - e26[i]);
    const dea = ema(dif, 9);
    const cm = mkChart($("#d-macd"), same);
    const hist = cm.addHistogramSeries({ priceLineVisible: false, lastValueVisible: false });
    hist.setData(t.map((time, i) => ({ time, value: 2 * (dif[i] - dea[i]), color: dif[i] >= dea[i] ? up : dn })));
    const sd = line(cm, s1), se = line(cm, s2);
    sd.setData(t.map((time, i) => ({ time, value: dif[i] })));
    se.setData(t.map((time, i) => ({ time, value: dea[i] })));
    legend($("#d-legend2"), [{ name: "DIF", s: sd, color: s1 }, { name: "DEA", s: se, color: s2 }], cm, (v) => num(v, 3));

    const r = rsiArr(close);
    const cr = mkChart($("#d-rsi"), same);
    const sr = line(cr, s1);
    sr.setData(t.map((time, i) => (r[i] == null ? { time } : { time, value: r[i] })));  // 空值用占位点，保证三图对齐
    [30, 70].forEach((p) => sr.createPriceLine({ price: p, color: css("--text-secondary"), lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: String(p) }));
    legend($("#d-legend3"), [{ name: "RSI(14)", s: sr, color: s1 }], cr, (v) => num(v, 1));

    dCharts = [ck, cm, cr];
    // 三个图联动
    let syncing = false;
    dCharts.forEach((c) => c.timeScale().subscribeVisibleLogicalRangeChange((rg) => {
      if (syncing || !rg) return;
      syncing = true;
      dCharts.forEach((o) => o !== c && o.timeScale().setVisibleLogicalRange(rg));
      syncing = false;
    }));
    dBars = k.length;
    dRange(120);
  }
  function closeDrawer() { dOpen++; $("#drawer").hidden = true; dCharts.forEach((c) => c.remove()); dCharts = []; }
  $("#d-close").onclick = closeDrawer;
  $("#drawer").onclick = (e) => { if (e.target.id === "drawer") closeDrawer(); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#drawer").hidden) closeDrawer(); });

  // ---------------------------------------------------------------- 持仓（只存在浏览器里；计算在 plan.js）
  const HK = "a-share-holdings", PK = "a-share-plan", UK = "a-share-undo";
  const readLS = (k) => { try { return JSON.parse(localStorage.getItem(k)); } catch (e) { return null; } };
  const getH = () => (readLS(HK) || []).map((h) => ({ strat: null, ...h }));
  const setH = (h) => localStorage.setItem(HK, JSON.stringify(h));
  const getP = () => { const s = readLS(PK); return s && s.v === 1 ? s : null; };
  const setP = (s) => localStorage.setItem(PK, JSON.stringify(s));
  const nameOf = (c) => (byCode.get(c) || {}).name || c;
  /** 金额可以写 20000、20,000、2万、2w */
  const parseCap = (x) => { const m = String(x).replace(/[,，\s元]/g, "").match(/^(\d+(?:\.\d+)?)(万|w)?$/i); return m ? Math.round(+m[1] * (m[2] ? 1e4 : 1)) : NaN; };
  const yuan = (x) => (isNum(x) ? `${Math.round(x).toLocaleString("zh-CN")} 元` : "-");
  const md = (d) => (d ? `${+d.slice(5, 7)} 月 ${+d.slice(8, 10)} 日` : "-");
  const bj = () => new Date(Date.now() + 8 * 36e5).toISOString();
  let hForm = null;               // 正在填的那一笔：{side, code, strat, px, shares, date, why, from}
  let hMsg = "";
  let idxDays = null;             // 沪深300 最近的交易日（含今天），用来核对数据新不新；null = 还没取，[] = 取不到

  /** 改动前留一份，供"撤销上一步" */
  function commit(fn, msg) {
    localStorage.setItem(UK, JSON.stringify({ h: readLS(HK), p: readLS(PK), msg }));
    fn();
    hForm = null;
    hMsg = msg || "";
    renderHold();
  }
  function planData() {
    const P = D.paper || {};
    if (!P.plan || !P.last) return null;
    const dates = D.market.series.map((x) => x[0]);
    if (dates[dates.length - 1] < P.last.day) dates.push(P.last.day);
    return { plan: P.plan, last: P.last, dates, mode: D.mode, date: D.date, get: (c) => byCode.get(c), nextRebalance: D.anchor && D.anchor.next_rebalance };
  }
  /** 数据新不新：和沪深300 日线比。返回 {stale, text, today}，today = 今天是交易日且清单就是给今天开盘用的 */
  function freshness(day) {
    const now = bj(), today = now.slice(0, 10), t = now.slice(11, 16);
    if (D.mode === "close" && D.date > day) return { stale: true, text: `${md(D.date)}收盘的信号还没算完整，清单还是 ${md(day)}的。先不要买，等下一次更新后再看。` };
    if (!idxDays || !idxDays.length) {
      const old = (Date.parse(today) - Date.parse(day)) / 864e5;
      return old > 4 ? { stale: true, text: `清单还是 ${md(day)}收盘的，已经 ${old} 天没更新，先不要买。` } : { stale: false, text: idxDays ? "没能核对行情日期，下单前请确认清单日期对不对。" : "", today: D.date === today && D.date > day && t < "15:00" };
    }
    const last = idxDays[idxDays.length - 1], open = last === today && t < "15:00", done = open ? idxDays[idxDays.length - 2] : last;
    if (done <= day) return { stale: false, text: "", today: last > day };
    if (done === today && t < "17:00" && idxDays[idxDays.length - 2] <= day) return { stale: true, text: "今天已经收盘，新的清单一般 15:30 前后出来，稍后再看。" };
    return { stale: true, text: `清单还是 ${md(day)}收盘的，少了 ${md(done)}的数据。先不要买，刷新网页或等更新后再看。` };
  }

  function formHtml(f) {
    return `<div class="hform" data-form>
      <label>${f.side === "sell" ? "卖出价" : "买入价"}<input data-f="px" inputmode="decimal" value="${esc(f.px)}"></label>
      <label>股数<input data-f="shares" inputmode="numeric" value="${esc(f.shares)}"></label>
      <label>日期<input data-f="date" type="date" value="${esc(f.date)}"></label>
      <button type="button" data-a="ok">确认</button><button type="button" class="ghost" data-a="no">取消</button>
      ${f.err ? `<p class="warn">${esc(f.err)}</p>` : ""}</div>`;
  }

  function renderHold() {
    if (!D) return;
    const X = planData(), S0 = getP(), H = getH();
    $("#hold-msg").innerHTML = hMsg ? `<div class="note">${esc(hMsg)} <button type="button" class="ghost sm" data-a="undo">撤销</button></div>` : "";
    if (!X) {
      $("#plan-todo").innerHTML = '<p class="hint">今天的信号还没生成，等下一次收盘更新后再看。</p>';
      $("#plan-acct").innerHTML = "";
      drawOthers(H);
      return;
    }
    if (S0 && Plan.record(S0, H, X)) setP(S0);
    const fr = freshness(X.last.day), t = S0 ? Plan.todo(S0, H, X, { stale: fr.stale }) : null;
    drawAcct(S0, H, X, t);
    drawTodo(S0, H, X, t, fr);
    drawMine(S0, H, X, t);
    drawOthers(H);
    drawCompare(S0, H, X);
    $("#hold-freeze").innerHTML = X.plan.freeze ? `${freezeText()}期间只修错，不改选股和买卖规则。账户从最高点回撤 ${Math.round(X.plan.pause_drawdown * 100)}% 时暂停买入，先核对实盘和回测是否一致。` : "";
  }

  function drawAcct(S, H, X, t) {
    const el = $("#plan-acct");
    if (!S || hForm && hForm.side === "cap") {
      el.innerHTML = `<div class="hform" data-form><label>本金（元）<input data-f="cap" inputmode="numeric" placeholder="例如 20000" value="${esc(hForm && hForm.cap || (S ? S.cap : ""))}"></label>
        <button type="button" data-a="cap-ok">${S ? "保存" : "开始"}</button>${S ? '<button type="button" class="ghost" data-a="no">取消</button>' : ""}
        ${hForm && hForm.err ? `<p class="warn">${esc(hForm.err)}</p>` : ""}</div>
        <p class="hint">${S ? "填累计投进去的总数。加钱、取钱以后改这里，不算赚也不算亏。" : "填你打算放进三策略组合的总金额，网页会算出每天该买哪些、各多少股。"}本金和持仓只存在这个浏览器里，不会上传。</p>`;
      return;
    }
    const A = Plan.accounts(S, H, X, true), g = A.eq / S.cap - 1, n = H.filter((p) => p.strat).length;
    el.innerHTML = `<div class="tiles">${[["账户资产", yuan(A.eq)], ["赚了多少", `<span class="${updn(g)}">${yuan(A.eq - S.cap)}（${pct(g, 1)}）</span>`], ["现金", yuan(A.cash)],
      ["持仓", `${n} / ${A.slots} 只`], ["从最高点回撤", pct(t.dd, 1)]].map(([l, v]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("")}</div>
      <div class="filters"><span class="sub">本金 ${yuan(S.cap)}</span><button type="button" class="ghost sm" data-a="cap">修改本金</button>
        <label><input type="checkbox" data-set="gem" ${S.gem ? "checked" : ""}> 有创业板权限</label><label><input type="checkbox" data-set="star" ${S.star ? "checked" : ""}> 有科创板权限</label></div>`;
  }

  /** 上一张清单里没记录、也没说没买的买单，先问清楚再给新清单 */
  function unresolved(S, H, X) {
    if (!S || !S.asked || S.asked.day >= X.last.day) return [];
    const have = new Set(H.map((p) => p.code)), sold = new Set(S.closed.map((c) => c.code + c.buy_date));
    return S.asked.items.filter((b) => !have.has(b.code) && ![...sold].some((k) => k.startsWith(b.code) && k.slice(b.code.length) > S.asked.day));
  }

  /** 还没填本金：提示先填，再给一句模拟账户的情况做参考 */
  function noCap(daySay) {
    const b = bookOf("S.MX"), n = b ? [[b.pending_sells, "卖"], [b.pending_buys.filter((o) => !o.backup), "买"]].filter(([l]) => l.length).map(([l, w]) => `${w} ${l.length} 只`).join("、") : "";
    return '<p class="none"><b>先填本金，这里就会列出你该买哪些、各多少股。</b></p>' + (b ? `<p class="hint">参考：${md(b.start)}开始的 2 万元模拟账户，${daySay}${n || "不用操作"}。你现在才开始的话，清单会不一样。</p>` : "");
  }

  function drawTodo(S, H, X, t, fr) {
    const el = $("#plan-todo"), day = X.last.day, when = fr.today ? "今天开盘" : "下一个交易日开盘";
    const daySay = fr.today ? "今天" : "下一个交易日";
    $("#plan-title").textContent = `${daySay}要做什么`;
    $("#plan-when").textContent = `按 ${md(day)}收盘的数据 · ${when}执行`;
    if (!S) { el.innerHTML = noCap(daySay) + (fr.text ? `<p class="${fr.stale ? "warn" : "hint"}">${esc(fr.text)}</p>` : ""); return; }
    const L = [], btn = (a, txt, main, d = {}) => `<button type="button" class="${main ? "" : "ghost"}" data-a="${a}" ${Object.entries(d).map(([k, v]) => `data-${k}="${esc(v)}"`).join(" ")}>${txt}</button>`;
    const item = (cls, title, sub, bts, key) => L.push(`<li class="${cls}"><div class="ti"><b>${title}</b><small>${sub}</small></div><div class="bts">${bts}</div>${hForm && hForm.key === key ? formHtml(hForm) : ""}</li>`);
    const link = (c) => `<span data-open="${c}" class="lnk">${esc(nameOf(c))}</span> <span class="sub">${c.slice(2)}</span>`;
    t.sells.forEach((x) => item("sell", `卖出 ${link(x.code)} ${x.shares} 股`, `${Plan.NAME[x.strat]} · ${esc(x.why)}。${when}卖，一字跌停卖不掉就第二天再卖。`,
      btn("done", "已卖出，记下来", 1, { side: "sell", code: x.code }) + btn("skip", "没卖掉", 0, { side: "sell", code: x.code, strat: x.strat }), "sell" + x.code));
    const old = unresolved(S, H, X);
    if (old.length) {
      if (old.length > 1) item("ask", `先说一下 ${md(S.asked.day)}的清单买了没有，再给新清单`, "一只都没买，点右边这个就行；买了的，在下面逐只记下来。", btn("dropall", "都没买，给我新清单", 1), "dropall");
      old.forEach((x) => item("ask", `${md(S.asked.day)}清单里的 ${link(x.code)}，买了吗？`, `${Plan.NAME[x.strat]} · 当时建议 ${x.shares} 股。没记的话，后面会算错还能买几只。`,
        btn("done", "买了，记下来", 1, { side: "buy", code: x.code, old: 1 }) + btn("drop", "没买", 0, { code: x.code }), "buy" + x.code));
    } else {
      t.buys.forEach((x) => item("buy", `买入 ${link(x.code)} ${x.shares} 股`, `${Plan.NAME[x.strat]} · 约 ${yuan(x.amt)}（按收盘价 ${num(x.px)}）。${x.max < x.up ? `开盘价高于 ${num(Math.floor(x.max * 100) / 100)} 元就${x.shares > x.lot ? "少买 100 股" : "不买"}；` : ""}开盘涨停（约 ${num(x.up)} 元）放弃。`,
        btn("done", "已买，记下来", 1, { side: "buy", code: x.code }) + btn("skip", "没买到", 0, { side: "buy", code: x.code, strat: x.strat }), "buy" + x.code));
    }
    if (t.rebalance) item("ask", "三份资金重新平分", "离上次平分满一年了。只改记账，不用买卖股票。", btn("rebal", "平分", 1), "rebal");
    const tail = [];
    if (fr.text) tail.push(`<p class="${fr.stale ? "warn" : "hint"}">${esc(fr.text)}</p>`);
    if (old.length) tail.push('<p class="hint">答完上面的，这里会换成新的买入清单。</p>');
    else if (t.blocked === "drawdown") tail.push(`<p class="warn">账户从最高点回撤了 ${pct(-t.dd, 1, false)}，按约定先暂停买入。对照“有没有照规则做”和纸上账户，确认是策略本身在亏，还是没照做。${btn("ack", "核对过了，继续买")}</p>`);
    if (!t.blocked && !old.length) {
      const dl = t.A.parts.DL;
      if (!dl.n && !t.buys.some((b) => b.strat === "DL")) tail.push(`<p class="hint">独立思考没有信号，它的 ${yuan(t.reserve.DL)}先留着，不要拿去买别的。</p>`);
      const seen = new Set(), notes = t.notes.filter((x) => !seen.has(x.code + x.strat) && seen.add(x.code + x.strat));
      if (notes.length) tail.push(`<details class="watch"><summary>信号里跳过的 ${notes.length} 只</summary><ul class="plain">${notes.map((x) => `<li>${esc(nameOf(x.code))}（${Plan.NAME[x.strat]}）：${esc(x.why)}</li>`).join("")}</ul></details>`);
    }
    if (fr.today && t.buys.length && !old.length) tail.push('<p class="hint">规则是按开盘价买。没赶上就点“没买到”，不要追；压舱石的第二天还会列出来。</p>');
    t.heavy.forEach((h) => tail.push(`<p class="warn">${esc(h.name)}占总资金 ${pct(h.w, 0, false)}，偏集中。只是提醒，不用为此卖出。</p>`));
    const none = `<p class="none"><b>${daySay}不用操作。</b>${H.some((p) => p.strat) ? "现有持仓按计划拿着。" : ""}</p><blockquote class="quote">让我赚到大钱的，从来不是我的想法，而是我坐得住。<cite>《股票大作手回忆录》</cite></blockquote>`;
    el.innerHTML = (L.length ? `<ol class="todo-list">${L.join("")}</ol>` : t.blocked ? "" : none) + tail.join("");
    // 记住给过的买单，下次核对有没有漏记
    if (!old.length && !t.blocked) {
      const items = t.buys.map((b) => ({ code: b.code, strat: b.strat, shares: b.shares, px: b.px }));
      const same = S.asked && S.asked.day === day, merged = same ? S.asked.items.concat(items.filter((b) => !S.asked.items.some((o) => o.code === b.code))) : items;
      if (!same || merged.length !== S.asked.items.length) { S.asked = { day, items: merged }; setP(S); }
    }
  }

  function drawMine(S, H, X, t) {
    const hs = H.filter((p) => p.strat), day = X.last.day, eq = S ? Plan.accounts(S, H, X, true).eq : null;
    const rows = hs.map((p) => {
      const v = Plan.value(p, X, true), e = Plan.exitOf(p, X), r = byCode.get(p.code) || {};
      return { ...r, ...p, name: r.name || "（无数据）", sname: Plan.NAME[p.strat], ret: v.ret, mv: v.mv, un: v.un, w: eq ? v.mv / eq : null, n: e.n, plan: e.sell ? "该卖了，见上面的清单" : e.when, due: e.sell && p.buy_date <= day, split: v.adj && Math.abs(v.adj - 1) > 0.003 };
    });
    table($("#hold-table"), [{ k: "sname", t: "策略", left: true }, C.name, C.code, C.ind, { k: "shares", t: "股数" }, { k: "cost", t: "成本", f: (r) => num(r.cost) }, C.price, C.chg,
      { k: "ret", t: "盈亏", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) }, { k: "un", t: "盈亏(元)", f: (r) => money(r.un), cls: (r) => updn(r.un) },
      { k: "mv", t: "市值", f: (r) => money(r.mv) }, { k: "w", t: "占比", f: (r) => pct(r.w, 0, false) }, { k: "buy_date", t: "买入日" }, { k: "n", t: "交易日数" },
      { k: "plan", t: "什么时候卖", left: true, f: (r) => (r.due ? `<span class="warn">${r.plan}</span>` : esc(r.plan)) + (r.split ? '<br><span class="sub">期间除权过，请核对股数</span>' : "") },
      { k: "x", t: "", f: (r) => `<button type="button" class="ghost sm" data-a="msell" data-code="${r.code}">卖出</button> <button type="button" class="ghost sm" data-a="del" data-code="${r.code}">删除</button>` }],
    rows, { sortKey: "sname", empty: S ? "还没有持仓。照上面的清单买入后，点“已买，记下来”。" : "还没有持仓。" });
    $("#hold-sell").innerHTML = hForm && hForm.key === "msell" ? `<div class="note">卖出 ${esc(nameOf(hForm.code))}（不在清单里，会算作规则外的操作）${formHtml(hForm)}</div>` : "";
    const cl = S ? S.closed.slice().reverse() : [];
    $("#hold-closed-box").hidden = !cl.length;
    if (cl.length) {
      const win = cl.filter((c) => c.pnl > 0).length, sum = cl.reduce((a, c) => a + c.pnl, 0);
      $("#hold-closed-sum").textContent = `已卖出 ${cl.length} 笔：赚 ${win} 笔、亏 ${cl.length - win} 笔，合计 ${yuan(sum)}`;
      table($("#hold-closed"), [{ k: "sell_date", t: "卖出日", left: true }, { k: "s", t: "策略", left: true, f: (r) => Plan.NAME[r.strat] }, C.code, { k: "name", t: "名称", left: true }, { k: "shares", t: "股数" },
        { k: "cost", t: "买入价", f: (r) => num(r.cost) }, { k: "px", t: "卖出价", f: (r) => num(r.px) }, { k: "pnl", t: "盈亏(元)", f: (r) => money(r.pnl), cls: (r) => updn(r.pnl) },
        { k: "ret", t: "收益率", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) }, { k: "why", t: "原因", left: true, f: (r) => esc(r.why) }], cl, { sortKey: "sell_date" });
    }
  }

  function drawOthers(H) {
    const rows = H.filter((p) => !p.strat).map((h) => { const r = byCode.get(h.code) || {}; return { ...r, ...h, name: r.name || "（无数据）", ret: isNum(r.price) && isNum(h.cost) ? r.price / h.cost - 1 : null, mv: isNum(r.price) && isNum(h.shares) ? r.price * h.shares : null }; });
    $("#hold-other-box").hidden = !rows.length;
    if (rows.length) table($("#hold-other"), [C.name, C.code, C.ind, { k: "shares", t: "股数", f: (r) => r.shares ?? "-" }, { k: "cost", t: "成本", f: (r) => num(r.cost) }, C.price, C.chg,
      { k: "ret", t: "盈亏", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) }, { k: "mv", t: "市值", f: (r) => money(r.mv) }, C.excl,
      { k: "x", t: "", f: (r) => `<button type="button" class="ghost sm" data-a="del" data-code="${r.code}">删除</button>` }], rows, { sortKey: "mv" });
  }

  async function drawCompare(S, H, X) {
    const el = $("#hold-cmp");
    let book = null;
    if (S) {
      try { const T = await loadTape(), o = { ...mineOpt(S.cap), boards: { gem: S.gem, star: S.star } }; book = mineBook(T, "MX", S.cap, S.start, o); } catch (e) { /* 取不到就用公开的纸上账户 */ }
      if (!book) book = bookOf(Plan.accounts(S, H, X).slots > 8 ? "MX" : "S.MX");
    }
    const c = S ? Plan.compare(S, H, X, book) : null;
    if (!c || !c.rows.length) { el.innerHTML = `<p class="hint">${S ? `从 ${md(S.start)}以后开始对照，还没有可以比的单子。` : "填了本金以后才开始对照。"}</p>`; return; }
    const tot = c.did + c.miss, cls = { 照做: "down", 漏了: "up", 该卖没卖: "up", 规则外: "up" };
    const sum = [tot && `<b>照做 ${c.did} / ${tot} 笔（${Math.round(c.did / tot * 100)}%）</b>`, c.extra && `规则外 ${c.extra} 笔`, c.late && `该卖没卖 ${c.late} 笔`].filter(Boolean).join("，") || "新的单子等你记录";
    el.innerHTML = `<p>${sum}${c.gap != null ? `。你的买入价平均比纸上账户${c.gap >= 0 ? "低" : "高"} ${pct(Math.abs(c.gap), 2, false)}` : ""}。</p><div class="tbl-wrap"><table id="hold-cmp-t"></table></div>`;
    table($("#hold-cmp-t"), [{ k: "date", t: "规则买入日", left: true }, { k: "strat", t: "策略", left: true, f: (r) => Plan.NAME[r.strat] }, { k: "code", t: "股票", left: true, f: (r) => esc(nameOf(r.code)) },
      { k: "st", t: "结果", left: true, f: (r) => `<span class="tag ${r.st === "照做" ? "" : cls[r.st] || ""}">${r.st}</span>` }, { k: "px", t: "纸上买入价", f: (r) => num(r.px) }, { k: "my", t: "你的买入价", f: (r) => (r.mine ? num(r.mine.cost) : "-") },
      { k: "ret", t: "纸上收益", f: (r) => pct(r.ret, 1), cls: (r) => updn(r.ret) }, { k: "mr", t: "你的收益", f: (r) => (r.mine ? pct(r.mine.ret, 1) : "-"), cls: (r) => (r.mine ? updn(r.mine.ret) : "") }], c.rows, { sortKey: "date" });
  }

  // ---- 操作
  function startForm(d, key) {
    const X = planData(), S = getP(), H = getH(), t = Plan.todo(S, H, X), code = d.code, r = byCode.get(code) || {}, side = d.side;
    const after = d.old ? X.dates.find((x) => x > S.asked.day) : null, now = bj().slice(0, 10), today = idxDays && idxDays.length ? idxDays[idxDays.length - 1] : now;
    const src = side === "sell" ? t.sells.find((x) => x.code === code) || { ...H.find((p) => p.code === code), why: "手动卖出" } : d.old ? S.asked.items.find((x) => x.code === code) : t.buys.find((x) => x.code === code);
    if (!src) return;
    hForm = { key, side, code, strat: src.strat, px: num(isNum(r.price) ? r.price : src.px), shares: String(src.shares), date: after || (today > X.last.day ? today : now), why: src.why || "" };
    renderHold();
    const i = $(".hform [data-f=px]", $("#tab-hold"));
    if (i) { i.focus(); i.select(); }
  }
  function submitForm() {
    const v = (x) => Number(String(x).replace(/[,，\s]/g, "")), f = hForm, X = planData(), S = getP(), H = getH(), px = v(f.px), sh = v(f.shares), p = H.find((x) => x.code === f.code), r = byCode.get(f.code) || {};
    const bad = !(px > 0) ? "价格要填大于 0 的数字。" : !(sh > 0 && Number.isInteger(sh)) ? "股数要填正整数。" : !/^\d{4}-\d\d-\d\d$/.test(f.date) ? "请选日期。" : f.date > bj().slice(0, 10) ? "日期不能晚于今天。"
      : f.side === "sell" && sh > p.shares ? `股数不能超过持有的 ${p.shares} 股。` : f.side === "sell" && f.date <= p.buy_date ? "A 股当天买的不能当天卖，请核对日期。"
        : isNum(r.prev_close) && f.date >= X.last.day && (px > r.prev_close * 1.45 || px < r.prev_close * 0.55) ? `价格和昨收 ${num(r.prev_close)} 差太多，请核对。` : "";
    if (bad) { f.err = bad; renderHold(); return; }
    const t = { code: f.code, strat: f.strat, px, shares: sh, date: f.date, why: f.why };
    commit(() => {
      if (f.side === "sell") setH(Plan.sell(S, H, X, t)); else setH(Plan.buy(S, H, X, t));
      setP(S);
    }, `已记下：${f.side === "sell" ? "卖出" : "买入"} ${nameOf(f.code)} ${sh} 股，${num(px)} 元。`);
  }
  $("#tab-hold").addEventListener("input", (e) => {
    const k = e.target.dataset.f;
    if (!k) return;
    if (k === "cap" && !hForm) hForm = { side: "cap" };
    if (hForm) hForm[k] = e.target.value;
  });
  // ---- 纸上账户页：自己填金额
  $("#pp-form").onsubmit = (e) => {
    e.preventDefault();
    const v = parseCap($("#pp-cap-in").value);
    if (!(v >= 3000 && v <= 1e9)) { $("#pp-mine-msg").innerHTML = '<span class="up">请填 3000 以上的金额，比如 30000 或 3万。再少连一手都买不起几只。</span>'; return; }
    localStorage.setItem(MK, JSON.stringify({ cap: v, start: $("#pp-start").value }));
    paperGroup("mine");
  };
  $("#pp-start").onchange = () => $("#pp-form").requestSubmit();
  $("#pp-to-hold").onclick = () => {
    const cap = mineSet().cap, S = getP(), X = planData();
    if (!X) return;
    if (S && S.cap === cap) { switchTab("hold"); return; }
    if (S && !confirm(`“今天”页现在的本金是 ${yuan(S.cap)}，改成 ${yuan(cap)} 吗？已经记下的持仓不会丢。`)) return;
    commit(() => { if (S) { Plan.setCap(S, cap); setP(S); } else setP(Plan.newState(cap, X.last.day)); }, `本金设为 ${yuan(cap)}。`);
    switchTab("hold");
  };
  $("#tab-hold").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || !e.target.dataset.f) return;
    e.preventDefault();
    const b = $("[data-a=ok], [data-a=cap-ok]", e.target.closest("[data-form]"));
    if (b) b.click();
  });
  $("#tab-hold").addEventListener("change", (e) => {
    const k = e.target.dataset.set, S = getP();
    if (!k || !S) return;
    S[k] = e.target.checked;
    setP(S);
    renderHold();
  });
  $("#tab-hold").addEventListener("click", (e) => {
    const o = e.target.closest("[data-open]"), b = e.target.closest("[data-a]");
    if (o) { openStock(o.dataset.open); return; }
    if (!b) return;
    const a = b.dataset.a, code = b.dataset.code, S = getP(), H = getH(), X = planData();
    if (a === "no") { hForm = null; renderHold(); }
    else if (a === "cap") { hForm = { side: "cap", cap: String(S.cap) }; renderHold(); }
    else if (a === "cap-ok") {
      const v = parseCap((hForm && hForm.cap) || "");
      if (!(v >= 3000)) { hForm = { side: "cap", cap: (hForm && hForm.cap) || "", err: "请填 3000 以上的数字，再少连一手都买不起几只。" }; renderHold(); return; }
      commit(() => { if (S) { Plan.setCap(S, v); setP(S); } else setP(Plan.newState(v, X.last.day)); }, S ? `本金改成 ${yuan(v)}。` : `本金 ${yuan(v)}，已经开始。`);
    }
    else if (a === "done") startForm(b.dataset, b.dataset.side + code);
    else if (a === "msell") startForm({ side: "sell", code }, "msell");
    else if (a === "ok") submitForm();
    else if (a === "skip") commit(() => {
      if (S.skip.day !== X.last.day) S.skip = { day: X.last.day, items: [] };
      S.skip.items.push({ side: b.dataset.side, code, strat: b.dataset.strat });
      if (b.dataset.side === "buy" && S.asked) S.asked.items = S.asked.items.filter((x) => x.code !== code);       // 说了没买，第二天不再问
      setP(S);
    }, `${nameOf(code)}：${b.dataset.side === "sell" ? "没卖掉，下次收盘后再提醒。" : "没买到，今天不再列出。"}`);
    else if (a === "dropall") commit(() => { const old = unresolved(S, H, X).map((x) => x.code); S.asked.items = S.asked.items.filter((x) => !old.includes(x.code)); setP(S); }, "上次的清单记为都没买。");
    else if (a === "drop") commit(() => { S.asked.items = S.asked.items.filter((x) => x.code !== code); setP(S); }, `${nameOf(code)}：记为没买。`);
    else if (a === "rebal") commit(() => { Plan.rebalance(S, H, X); setP(S); }, "三份资金已重新平分。");
    else if (a === "ack") commit(() => { S.ack = X.last.day; setP(S); }, "已恢复买入，回撤从今天重新算。");
    else if (a === "del") { if (confirm(`删除 ${nameOf(code)} 的记录？如果是卖掉了，请用“卖出”，这样盈亏才会算进去。`)) commit(() => setH(H.filter((x) => x.code !== code)), `已删除 ${nameOf(code)} 的记录。`); }
    else if (a === "undo") {
      const u = readLS(UK);
      if (!u) return;
      [[HK, u.h], [PK, u.p]].forEach(([k, v]) => (v == null ? localStorage.removeItem(k) : localStorage.setItem(k, JSON.stringify(v))));
      localStorage.removeItem(UK);
      hForm = null;
      hMsg = "";
      renderHold();
    }
    else if (a === "export") { const x = $("#hold-bk"); x.value = JSON.stringify({ v: 1, holdings: readLS(HK) || [], plan: readLS(PK) }); x.select(); $("#hold-bk-msg").textContent = "已生成，请复制上面的文字保存好。"; }
    else if (a === "import") {
      let j = null;
      try { j = JSON.parse($("#hold-bk").value); } catch (err) { /* 下面统一提示 */ }
      const hs = Array.isArray(j) ? j : j && Array.isArray(j.holdings) ? j.holdings : null;
      if (!hs || !hs.every((x) => x && /^(sh|sz|bj)\d{6}$/.test(normCode(x.code)))) { $("#hold-bk-msg").textContent = "这段文字读不出来，请粘贴完整的备份。"; return; }
      if ((H.length || S) && !confirm("恢复会覆盖这台设备上现有的本金和持仓，确定吗？")) return;
      commit(() => { setH(hs.map((x) => ({ ...x, code: normCode(x.code) }))); if (j.plan && j.plan.v === 1) setP(j.plan); }, `已恢复 ${hs.length} 只持仓。`);
    }
  });
  $("#hold-form").onsubmit = (e) => {
    e.preventDefault();
    const f = new FormData(e.target), code = normCode(f.get("code")), strat = f.get("strat") || null, cost = parseFloat(f.get("cost")) || null, shares = parseInt(f.get("shares"), 10) || null, date = f.get("buy_date") || null;
    const err = !byCode.has(code) ? "没有这个代码。" : strat && !(cost && shares && date) ? "选了策略就要填成本价、股数和买入日期。" : strat && !getP() ? "先在最上面填本金。" : "";
    $("#hold-form-msg").textContent = err;
    if (err) return;
    const X = planData(), rest = getH().filter((x) => x.code !== code);
    commit(() => setH(strat ? Plan.buy(getP(), rest, X, { code, strat, px: cost, shares, date }) : rest.concat({ code, strat: null, cost, shares, buy_date: date })), `已保存 ${nameOf(code)}。`);
    e.target.reset();
  };
  /** 取沪深300 日线，核对清单是不是最近一个交易日的 */
  async function checkDays() {
    try { idxDays = (await loadKline("sh000300", 10)).map((x) => x.time).slice(-10); } catch (e) { idxDays = []; }
    if (!hForm) renderHold();
  }

  // ---------------------------------------------------------------- 大盘与行业
  let mktDone = false;
  function renderMarket() {
    if (mktDone || !D) return;
    mktDone = true;
    const m = D.market;
    const idxs = m.indices && m.indices.length ? m.indices : [{ name: "沪深300", close: m.close, ma_w: m.ma_w, ok: m.ok, series: m.series }];
    $("#mkt-hint").textContent = idxs.map((x) => `${x.name} ${num(x.close)}，${x.ok ? "在" : "低于"} 20 周线 ${num(x.ma_w)}`).join("；") + "。";
    $("#mkt-charts").innerHTML = idxs.map((x, i) => `<div><h3>${esc(x.name)}</h3><div class="legend" id="mkt-legend-${i}"></div><div class="chart" id="mkt-chart-${i}"></div></div>`).join("");
    idxs.forEach((x, i) => {
      const ch = mkChart($("#mkt-chart-" + i));
      const a = line(ch, css("--series-1")), b = line(ch, css("--series-2"));
      a.setData(x.series.map(([t, c]) => ({ time: t, value: c })));
      b.setData(x.series.filter((r) => r[2] != null).map(([t, , v]) => ({ time: t, value: v })));
      legend($("#mkt-legend-" + i), [{ name: x.name, s: a, color: css("--series-1") }, { name: "20周均线", s: b, color: css("--series-2") }],
        ch, (v) => num(v));
      ch.timeScale().fitContent();
    });

    const inds = D.industries;
    const max = Math.max(...inds.map((x) => Math.abs(x.ret20 || 0)), 0.01), zero = inds.some((x) => x.ret20 < 0) ? 50 : 0;
    $("#ind-bars").innerHTML = inds.map((x, i) => {
      const v = x.ret20 || 0;
      const w = (Math.abs(v) / max) * (100 - zero);
      const style = v >= 0 ? `left:${zero}%;width:${w}%;background:var(--up)` : `left:${zero - w}%;width:${w}%;background:var(--down)`;
      return `<div class="bar-row" title="${esc(x.name)}：20日涨幅中位数 ${pct(v, 1)}，${x.n} 只" data-ind="${esc(x.name)}">` +
        `<div>${esc(x.name)}</div>` +
        `<div class="bar-track"><div class="axis" style="left:${zero}%"></div><div class="bar ${v < 0 ? "neg" : ""}" style="${style}"></div></div>` +
        `<div class="val ${updn(v)}">${pct(v, 1)}</div></div>`;
    }).join("");
    $$("#ind-bars .bar-row").forEach((r) => r.onclick = () => {
      $("#f-ind").value = r.dataset.ind;
      page = 0;
      renderAll();
      switchTab("all");
    });
  }

  // ---------------------------------------------------------------- 回测
  let btDone = false;
  function btOf(k) { return ((BT && BT.strategies) || []).concat((BM && BM.strategies) || []).find((x) => x.key === k) || null; }
  const btColor = (k) => css(k === "O" ? "--text-primary" : PCOL[k] || "--text-secondary");       // 颜色和纸上账户页一致
  /** 两段对照：规则没见过的 2011–2016，和拿来挑规则的 2017 至今（回测页、读书页共用） */
  function drawOos() {
    const O = BM && BM.oos, Z = BM && BM.starts;
    $("#starts-box").hidden = !Z;
    if (Z) {
      const a = Z.then["2010-12-31"], b = Z.then["2016-12-31"], e = Z.then["2006-12-31"], n = Z.now, p0 = (x) => pct(x, 0, false);
      $("#starts-h").innerHTML = `起点贵不贵会影响结果。按全市场市净率的中位数，${e ? `2007 年初是 ${num(e.pb)}（比 2005 年以来 ${p0(e.pct)} 的月份贵），` : ""}2011 年初是 ${num(a.pb)}（${p0(a.pct)}），2017 年初是 ${num(b.pb)}（${p0(b.pct)}），现在是 <b>${num(n.pb)}（${p0(n.pct)}）</b>，算便宜，不过很多公司利润差，市盈率并不低。所以改看<b>每年比“随便买”多几个点</b>，把行情好坏剔掉。`;
      $("#starts")._sort = null;
      const ex = (k) => ({ f: (x) => (x.name === "全市场平均" ? "0" : `${x[k] > 0 ? "+" : ""}${num(x[k] * 100, 1)}`), cls: (x) => updn(x[k]) }), r = (k) => ({ f: (x) => pct(x[k], 1), cls: (x) => updn(x[k]) });
      table($("#starts"), [{ k: "name", t: "做法", left: true, f: (x) => (x.name === "全市场平均" ? "随便买（全市场平均）" : esc(x.name)) }, ...(Z.rows[0].ex_pre != null ? [{ k: "ex_pre", t: "2007–2010", tip: "每年比随便买多几个点；规则没见过的年份", ...ex("ex_pre") }] : []), { k: "ex_old", t: "2011–2016", tip: "每年比随便买多几个点；规则没见过的年份", ...ex("ex_old") }, { k: "ex_now", t: "2017 至今", tip: "每年比随便买多几个点；规则就是用这段挑的", ...ex("ex_now") },
        { k: "cheap", t: "便宜时买，拿 1 年", tip: "起点时全市场市净率在最低的三分之一，收益的中位数", ...r("cheap") }, { k: "dear", t: "贵时买，拿 1 年", tip: "起点时全市场市净率在最高的三分之一，收益的中位数", ...r("dear") }], Z.rows);
    }
    $$(".oos-box").forEach((d) => { d.hidden = !O; });
    if (!O) return;
    $$(".oos").forEach((t) => {
      t._sort = null;
      table(t, [{ k: "name", t: "做法", left: true },
        ...(O.period_pre ? [{ k: "pc", t: "2007–2010", tip: "年化", f: (x) => pct(x.pre.cagr, 1), sv: (x) => x.pre.cagr, cls: (x) => updn(x.pre.cagr) }, { k: "pm", t: "回撤", tip: "最大回撤", f: (x) => pct(x.pre.mdd, 0), sv: (x) => x.pre.mdd }] : []),
        { k: "cagr", t: "2011–2016", tip: "年化", f: (x) => pct(x.cagr, 1), cls: (x) => updn(x.cagr) }, { k: "mdd", t: "回撤", tip: "最大回撤", f: (x) => pct(x.mdd, 0) },
        { k: "nc", t: "2017 至今", tip: "年化", f: (x) => pct(x.now.cagr, 1), sv: (x) => x.now.cagr, cls: (x) => updn(x.now.cagr) }, { k: "nm", t: "回撤", tip: "最大回撤", f: (x) => pct(x.now.mdd, 0), sv: (x) => x.now.mdd }], O.rows);
    });
  }
  function drawRisk() {
    $("#risk-box").hidden = !RK;
    if (!RK) return;
    const r = (k, nd, c) => ({ f: (x) => pct(x[k], nd), ...(c ? { cls: (x) => updn(x[k]) } : {}) });
    table($("#risk"), [{ k: "name", t: "做法", left: true }, { k: "unseen", t: "没见过的十年", tip: "2007–2016 年化，规则没见过", ...r("unseen", 1, 1) }, { k: "seen", t: "2017 至今", tip: "年化，规则就是用这段挑的", ...r("seen", 1, 1) },
      { k: "mdd", t: "最大回撤", ...r("mdd", 0) }, { k: "under", t: "多久没回本", tip: "两次创新高之间最长隔几年", f: (x) => `${num(x.under / 12, 1)} 年` },
      { k: "lose3", t: "拿 3 年亏钱", tip: "每个月都当一次起点，拿满 3 年还亏的比例", f: (x) => pct(x.lose3, 0, false) }, { k: "trade", t: "最惨一笔", tip: "20 年里亏得最多的一笔交易", ...r("trade", 0) },
      { k: "lo", t: "运气", tip: "20 年年化，十次里有八次落在这个区间", f: (x) => (x.lo == null || x.hi - x.lo < .001 ? "-" : `${pct(x.lo, 0)} ~ ${pct(x.hi, 0)}`) }], RK.rows);
  }
  function drawMix() {
    $("#mix-box").hidden = !ID;
    if (!ID) return;
    const y = (k, t) => ({ k, t, tip: "年化", f: (x) => pct(x[k], 1), cls: (x) => updn(x[k]) });
    table($("#mix"), [{ k: "name", t: "做法", left: true }, y("cagr", "20 年"), { k: "mdd", t: "最大回撤", f: (x) => pct(x.mdd, 0) }, { k: "lose3", t: "拿 3 年亏钱", tip: "每个月都当一次起点，拿满 3 年还亏的比例", f: (x) => pct(x.lose3, 0, false) },
      { k: "under", t: "多久没回本", tip: "两次创新高之间最长隔几年", f: (x) => `${num(x.under / 12, 1)} 年` }, y("c2007", "2007–2010"), y("c2011", "2011–2016"), y("c2017", "2017 至今")], ID.rows);
  }
  function renderBT() {
    if (btDone) return;
    btDone = true;
    drawOos();
    drawRisk();
    if (!BT || !BT.strategies || !BT.slots) { $("#cmp-hint").textContent = "还没有回测数据。"; return; }
    const main = (BM && BM.strategies) || [], test = BT.strategies.filter((x) => x.key !== "O").concat(btOf("O")), all = main.concat(test);
    const label = (x) => (x.key === "O" ? "原规则（对照）" : x.name);
    $("#cmp-hint").innerHTML = `${BT.period[0]} ~ ${BT.period[1]}，都已扣成本，不设止损。` +
      (main.length ? `<b>静水回踩</b> 5 只，涨 25% 或满 60 个交易日卖；<b>独立思考</b>恐慌时买 5 只，拿 10 个交易日；<b>压舱石</b> 3 只，每 4 周调仓；<b>三策略组合</b>把钱平分给它们，每年重新平分一次；<b>两策略组合</b>去掉静水回踩。` : "") +
      `<b>A、B、C 和原规则</b> ${BT.slots} 只，涨 ${P0(BT.take_profit)} 或满 ${BT.max_days} 个交易日卖。信号多时随机挑，跑 ${BT.runs} 次取中位数。`;
    const col = (o) => [
      { k: "cagr", t: "年化", f: (r) => pct(r.cagr, 1), cls: (r) => updn(r.cagr) },
      { k: "train", t: "2017–2022", tip: "训练期", f: (r) => pct(r.train, 1), cls: (r) => updn(r.train) },
      { k: "valid", t: "2023 至今", tip: "验证期", f: (r) => pct(r.valid, 1), cls: (r) => updn(r.valid) },
      { k: "mdd", t: "最大回撤", f: (r) => pct(r.mdd, 0) },
      ...(o ? [{ k: "sharpe", t: "夏普", f: (r) => num(r.sharpe) }, { k: "total", t: "总收益", f: (r) => pct(r.total, 0), cls: (r) => updn(r.total) }] : []),
      { k: "n_year", t: "每年信号", f: (r) => (r.n_year == null ? "-" : num(r.n_year, 0)) },
      ...(o ? [{ k: "buys_year", t: "每年实际买入", f: (r) => (r.buys_year == null ? "-" : r.buys_year < 1 ? "不到 1" : num(r.buys_year, 0)) }] : [])];
    table($("#bt-cmp"), [{ k: "name", t: "标准", left: true, f: (r) => (r.key ? `<span class="sq" style="${PDOT[r.key] ? `border:2px dotted ${btColor(r.key)}` : `background:${btColor(r.key)}`}"></span> ` : "") + esc(r.name) }, { k: "kind", t: "类别", left: true }, ...col(true)],
      main.map((x) => ({ key: x.key, name: x.name, kind: "主策略", ...x.summary })).concat(test.map((x) => ({ key: x.key, name: label(x), kind: x.key === "O" ? "对照" : "测试区", ...x.summary })), { name: "沪深300 买入持有", kind: "对照", ...BT.bench.summary }));
    const yc = (k) => ({ f: (r) => pct(r[k], 1), cls: (r) => updn(r[k]) });
    table($("#bt-yearly"), [{ k: "y", t: "年份", left: true }, ...all.map((x) => ({ k: x.key, t: x.name, ...yc(x.key) })), { k: "I", t: "沪深300", ...yc("I") }],
      Object.keys(BT.bench.yearly).map((y) => ({ y, I: BT.bench.yearly[y], ...Object.fromEntries(all.map((x) => [x.key, x.yearly[y]])) })));
    const views = { main: [main, BM], test: [test, BT] };
    const show = (v) => {
      $$("#bt-view button").forEach((b) => { const on = b.dataset.v === v; b.classList.toggle("on", on); b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; });
      const [xs, src] = views[v], ch = mkChart($("#bt-chart"), { rightPriceScale: { mode: 1, borderColor: css("--border") }, timeScale: { minBarSpacing: 0.02, borderColor: css("--border") } });       // 对数刻度：同样的涨幅，高度一样；手机上也要放得下十年
      const items = xs.map((x) => {
        const sr = line(ch, btColor(x.key), { lastValueVisible: true, title: x.name, lineWidth: x.key === "MX" ? 3 : 2, ...(PDOT[x.key] ? { lineStyle: 1 } : {}) });
        sr.setData(src.equity_dates.map((d, i) => ({ time: d, value: x.equity[i] })));
        return { name: x.name, s: sr, color: btColor(x.key), dot: PDOT[x.key] };
      });
      const bi = line(ch, css("--text-secondary"), { lineStyle: 2, lastValueVisible: true, title: "沪深300" });
      bi.setData(BT.equity_dates.map((d, i) => ({ time: d, value: BT.bench_equity[i] })));
      items.push({ name: "沪深300", s: bi, color: css("--text-secondary"), dot: true });
      legend($("#bt-legend"), items, ch, (x) => num(x, 2));
      ch.timeScale().fitContent();
    };
    $("#bt-view").hidden = !main.length;
    $$("#bt-view button").forEach((b) => { b.onclick = () => show(b.dataset.v); });
    show(main.length ? "main" : "test");
    const sel = $("#bt-pick"), picks = all.filter((x) => x.trade_stats);
    sel.innerHTML = picks.map((x) => `<option value="${x.key}">${esc(x.name)}</option>`).join("");
    sel.onchange = () => btDetail(sel.value, col(false));
    btDetail(sel.value, col(false));
  }
  function btDetail(k, col) {
    const x = btOf(k);
    if (!x) return;
    const isMain = !!x.vary, rules = x.vary || x.drop, full = x.summary.cagr, t = x.trade_stats;
    ["steps", "drop", "year", "rank", "reason", "list"].forEach((id) => { $("#bt-" + id)._sort = null; });
    $("#bt-rules").hidden = k === "O";
    $("#bt-steps-box").hidden = isMain;
    $("#bt-rank-box").hidden = isMain;
    $("#bt-list-box").hidden = !x.trades;
    $("#bt-group-box").hidden = !!x.trades;             // 只有几笔的，直接列出来，不分组
    if (k !== "O") {
      if (!isMain) table($("#bt-steps"), [{ k: "name", t: "改动", left: true }, ...col], x.steps);
      $("#bt-drop-t").textContent = isMain ? "换一换条件会怎样" : "去掉某一个条件会怎样";
      $("#bt-drop-h").textContent = isMain ? "只用来看结果稳不稳：换一点就差很多，说明现在的数字有运气成分。规则已经冻结，不会照这个表去改。" : "比现行规则低，说明这个条件有用；差 2 个点以内基本是运气，不能当真。";
      const diff = { k: "d", t: "和现行规则比", f: (r) => (r.d == null ? "-" : `${r.d > 0 ? "+" : ""}${num(r.d * 100, 1)} 个点`), cls: (r) => updn(r.d) };
      table($("#bt-drop"), [{ k: "name", t: "方案", left: true }, diff, ...col], [{ name: "现行规则", ...x.summary }]
        .concat(rules.map((r) => ({ ...r, name: isMain ? r.name : "去掉：" + r.name, d: r.cagr - full })), (x.live || []).map((r) => ({ ...r, d: r.cagr - full }))));
    }
    const tail = `胜率 ${pct(t["胜率"], 1, false)}，平均每笔 ${pct(t["平均收益"], 2)}，平均盈利 ${pct(t["平均盈利"], 1)}，平均亏损 ${pct(t["平均亏损"], 1)}，平均持有 ${num(t["平均持有天数"], 0)} 个交易日。`;
    const n = num(t["交易数"], 0);
    $("#bt-trades").innerHTML = k === "AN" ? `十年只有 <b>${n} 笔</b>交易，一只平均拿 3 年多。年化 ${pct(full, 1)} 几乎全靠几只大盘股，样本太少，<b>不能当成以后也能做到</b>。`
      : k === "DL" ? `十年出过 ${x.rounds.n} 轮信号，其中 ${pct(x.rounds.win, 0, false)} 的轮次赚钱，平均每轮账户 ${pct(x.rounds.avg, 1)}。逐笔看共 ${n} 笔：${tail}`
      : k === "JS" ? `把每个买入信号都按同样的卖法算一遍，共 ${n} 笔：${tail}账户只放得下 5 只，实际买到约 ${x.acct.n} 笔，平均每笔 ${pct(x.acct.avg, 1)}，比全部信号好：一天冒出 5 只以上信号的那 ${x.busy.n} 笔平均只有 ${pct(x.busy.avg, 1)}，而那时账户常常已经满仓，正好没买。<b>这里有运气成分，年化要打折看。</b>`
      : `把每个买入信号都按同样的卖法算一遍，共 ${n} 笔：${tail}`;
    const gc = [{ k: "k", t: "分组", left: true }, { k: "n", t: "交易数" }, { k: "win", t: "胜率", f: (r) => pct(r.win, 1, false) },
      { k: "avg", t: "平均收益", f: (r) => pct(r.avg), cls: (r) => updn(r.avg) }];
    if (x.trades) table($("#bt-list"), [C.name, C.code, { k: "buy", t: "买入日" }, { k: "sell", t: "卖出日", f: (r) => r.sell || "还拿着" }, { k: "hold", t: "持有交易日" }, { k: "ret", t: "收益", f: (r) => pct(r.ret, 0), cls: (r) => updn(r.ret) }], x.trades);
    else {
      table($("#bt-year"), gc, x.by_year);
      if (!isMain) table($("#bt-rank"), gc, x.by_rank, { empty: "原规则没有优先顺序" });
      $("#bt-reason-t").textContent = k === "DL" ? "按触发信号" : "按卖出原因";
      table($("#bt-reason"), gc, x.by_reason);
    }
  }

  // ---------------------------------------------------------------- 板块与子页
  const STRATS = ["js", "duli", "anchor"];           // 三个策略的子页，共用上面的三张卡片
  const GROUPS = { hold: ["hold"], paper: ["paper"], study: [...STRATS, "market", "all", "turn", "signals", "bt", "books"] };
  const groupOf = (t) => Object.keys(GROUPS).find((g) => GROUPS[g].includes(t));
  const lastOf = {};                // 每个板块上次看的子页
  let cur = "hold";
  function markTabs() {
    const g = groupOf(cur);
    const set = (b, on) => { b.classList.toggle("on", on); b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; };
    $$(".tabs button").forEach((b) => set(b, b.dataset.group === g));
    $$(".group").forEach((d) => d.classList.toggle("on", d.dataset.for === g || d.dataset.for === "strat" && STRATS.includes(cur)));
    $$(".group [data-tab]").forEach((b) => set(b, b.dataset.tab === cur || "strat" in b.dataset && STRATS.includes(cur)));
    $$(".tab").forEach((t) => t.classList.toggle("on", t.id === "tab-" + cur));
    $$(".group.on .seg .on").forEach((b) => { const q = b.parentElement; if (q.scrollWidth > q.clientWidth) q.scrollLeft = b.offsetLeft - q.offsetLeft - 40; });      // 手机上子页签放不下时，把选中的滚到看得见的地方
  }
  function switchTab(name) {
    if (!groupOf(name)) name = "hold";
    cur = name;
    lastOf[groupOf(name)] = name;
    markTabs();
    if (D) ({ market: renderMarket, bt: renderBT, books: drawOos, paper: renderPaper, duli: drawDuli, hold: renderHold }[name] || (() => {}))();
    history.replaceState(null, "", "#" + name);
  }
  $$(".tabs button").forEach((b) => { b.onclick = () => switchTab(lastOf[b.dataset.group] || GROUPS[b.dataset.group][0]); });
  $$(".seg [data-tab]").forEach((b) => { b.onclick = () => switchTab(b.dataset.tab); });
  $$("[role=tablist]").forEach((l) => l.addEventListener("keydown", (e) => {      // 左右方向键切换
    const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!d) return;
    const bs = $$("[role=tab]", l), n = bs[(bs.indexOf(document.activeElement) + d + bs.length) % bs.length];
    n.click();
    n.focus();
    e.preventDefault();
  }));

  const first = location.hash.slice(1);
  if (groupOf(first)) cur = first;
  markTabs();
  load().then(() => { if (D) switchTab(cur); });
})();
