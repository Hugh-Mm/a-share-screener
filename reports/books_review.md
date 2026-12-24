# 读书对照：老书里说的，我们漏了什么（2026-12-23）

> **2026-12-24 更正**：这份报告里"2017 至今"用到市净率的数字偏高。当时历史市净率用的是前复权价 × 现在的股本，等于偷看了以后的分红。改正后：静水回踩 +15.3% → +9.3%，三策略组合 +18.2% → +15.6%，独立思考 +22.0% → +21.1%，压舱石 +17.5% → +15.7%（改取 4 个起始周的中间值），简单做法 +7.7% → +7.6%。2011–2016 那段本来就用当时的股本，几乎没变。结论没有变，反而更清楚；后来又补了 2007–2010 年，见 `optimize_20261224.md`、`start_test.md`、`backtest_main.md`。下面保留原文。

起因：用户要求查阅交易和股票方面的书，对照现在的策略，看漏了哪些关键的点。**只研究，没有改任何选股或买卖规则**（规则冻结到 2027-06-22）。

## 结论

1. **漏得最大的是样本外检验。** 规则全部用 2017 年以后的数据挑出来，没见过 2015 年股灾。补上 2010–2016 年的数据、规则不动再跑一遍：三策略组合年化 +1.4%、最大回撤 −43%，和沪深300（+0.6% / −47%）差不多。
2. **旧回测有两处偷看未来，已改正。** 没有退市股；按"现在的名字"排除 ST。改正后三策略组合 +20.6% → +18.2%，独立思考 +29.7% → +22.0%。
3. **方向是真的，花样靠不住。** 低波动、低换手、低市净率这三项，两段都比全市场每年多 5~6 个点；加上去的精挑买点、只拿 3~5 只、恐慌日打分，样本外几乎没有多赚。
4. 不用改规则就能做的：闲钱放货币基金或逆回购；不借钱，只用亏一半也不影响生活的钱；真钱从小部分开始；不追去年最好的策略。

## 一、换成没见过的年份

| 做法 | 2011–2016 年化 | 回撤 | 2017 至今年化 | 回撤 |
| --- | --- | --- | --- | --- |
| 三策略组合 | +1.4% | −43% | +18.2% | −14% |
| 两策略组合 | +1.9% | −38% | +19.1% | −16% |
| 静水回踩 | +0.2% | −53% | +15.3% | −22% |
| 独立思考 | −0.8% | −47% | +22.0% | −33% |
| 压舱石 | +0.5% | −34% | +17.5% | −22% |
| **简单做法**（三因子排名拿 20 只，4 周调一次） | **+10.3%** | −35% | **+7.7%** | −23% |
| 沪深300 | +0.6% | −47% | +1.6% | −46% |

- 逐年（三策略组合）：2011 −16.3%、2012 +11.2%、2013 −3.1%、2014 +30.1%、2015 −6.3%、2016 −1.6%。最长 882 个交易日没创新高。
- 2011–2016 年里任意一天进场拿 12 个月，46% 的时候亏钱，最差 −37%；2017 至今是 5%，最差 −12%。
- 接起来 16 年：三策略组合 +11.6% / −43%（后十年是挑出来的，偏高），简单做法 +8.7% / −35%，沪深300 +1.3% / −47%。简单做法最长约 8 年没创新高（1980 个交易日）。

### 数据可不可信

- 行情：同花顺不复权开高低收 + 新浪官方涨跌幅（已按除权、配股处理）、真实换手率、成交额。财报：同花顺全部历史单季，按法定披露截止日使用；总市值用当时的股本。含当时在市、后来退市的公司。
- 和正式数据在 2016 年下半年重叠，同样的规则各算一遍：压舱石前 9 名平均 8.98 只相同；静水信号 146 / 152 个，共同 130 个；跌停家数相关 0.998；全市场等权日涨跌最大差 0.1 个点。
- 不足：新浪换手率从 2010 年 3 月开始，**2008 年没有测**；退市股没有开高低，用收盘价代替；ST 从价格推断；行业用现在的分类。

### 差在哪：选股没多赚，还是行情不同

按信号日平均，每笔收益 = 同期全市场平均 + 选股多赚的（标准误在括号里）：

| | 2011–2016 | 2017 至今 |
| --- | --- | --- |
| 静水回踩（全部信号） | +3.56% = +4.40% **− 0.84%**（0.74） | +1.80% = +1.35% **+ 0.45%**（0.51） |
| 独立思考 | +0.30% = +0.18% **+ 0.11%**（0.72） | +3.06% = +1.48% **+ 1.58%**（0.68） |

因子本身（每天等权、不扣成本的年化）：

| | 2011–2016 | 2017 至今 |
| --- | --- | --- |
| 全市场（过滤后） | +10.2% | +1.0% |
| 静水因子池（三因子前 10%） | +15.1% | +7.2% |
| 换手最低 10% | +13.2% | +7.3% |

### 简单做法拿几只都差不多（三因子排名，4 周调仓，跌出 3 倍名次才换，扣成本，4 个起始周平均）

| 只数 | 2011–2016 | 回撤 | 2017 至今 | 回撤 |
| --- | --- | --- | --- | --- |
| 3 | +10.4% | −34% | +10.9% | −23% |
| 5 | +9.8% | −38% | +8.6% | −23% |
| 10 | +9.5% | −36% | +8.2% | −23% |
| 20 | +10.3% | −35% | +7.7% | −23% |
| 30 | +11.5% | −35% | +7.1% | −25% |
| 50 | +12.2% | −37% | +7.5% | −27% |

- 局限：三个因子当初也是看着 2017 年以后的数据定的，但 2011–2016 没用过；那六年小公司大涨，扣成本后只是跟上全市场平均。
- 现成的替代：红利低波 ETF（512890）2019-01-18 至今年化 +12.1%、回撤 −17%，和简单做法的日涨跌相关 0.84；同期简单做法 +9.8% / −19%，三策略组合 +19.7% / −14%（样本内），沪深300 +2.8% / −46%。列在这里只为比较。

## 二、把退市股放回去（2017 至今）

| | 旧口径 | 不偷看 ST | 再加上 251 只退市股 |
| --- | --- | --- | --- |
| 三策略组合 | +20.6% | +18.6% | **+18.2%** |
| 独立思考 | +29.7% | +23.7% | **+22.0%** |
| 静水回踩 | +14.5% | +14.2% | **+15.3%** |
| 压舱石 | +17.1% | +17.2% | **+17.5%** |

- 旧口径按"现在的名字"排除 ST，等于事先知道谁以后会出事。独立思考专买跌得多的公司，受影响最大。
- 三策略和两策略的差距从 2.5 个点缩到 0.9 个点，去掉静水回踩的理由更弱了。
- 没改的：各档金额的表（`capital_tiers.json`）、A / B / C、其他研究报告还是旧口径，偏高。

## 三、逐条对照

| 书里的提醒 | 我们的数据 | 怎么办 |
| --- | --- | --- |
| 留现金（塞尔登、克卢斯） | 三策略组合平均 27% 的钱闲着，独立思考 69% | 放货币基金或逆回购，年息 1%~1.5% 时每年多 0.3~0.5 个点 |
| 不要做得太大、不借钱（道氏、凯恩斯） | 样本外回撤 −43%，最惨一个月 −22% | 只放亏一半也不影响生活的钱 |
| 别追高、别追最好的（塞尔登） | 去年第一名：15 年里 4 年继续第一、5 年垫底；全押去年最好 +13.8%（最差一年 −11%），平分 +13.8%（最差 −6%）；每年踢掉最差的 +11.8% | 组合平分，不按近期成绩换 |
| 亏的卖掉、赚的留着（利弗莫尔） | 和我们相反。以前测过，加止损更差；Kaminski 和 Lo 的论文也说，没有动量的东西，止损只会降低收益 | 不加止损；靠只数分散。最惨单笔：静水 −34%、独立 −34%、压舱石 −42% |
| 鸡蛋别放一个篮子（格雷厄姆、伯恩斯坦） | 三个策略全是 A 股：平时相关低，组合最惨的 5% 的周里 81%~88% 一起跌。和黄金的周相关 0.05 | 观察项。打对折的假设下，留 20% 给黄金：+8.3% / −21% → +9.0% / −18%；但黄金这几年大涨，有后见之明 |
| 模拟交易不算数（威科夫、道氏） | 纸上账户没有心理压力 | 真钱先放小部分，用"有没有照规则做"核对 |
| 见机快（各书） | 独立思考晚一天买：2017 至今 +22.0% → +14.3%；但 2011–2016 早晚都不赚钱 | 该买时按规则第二天开盘买；这一条证据不牢 |
| 开盘还是收盘成交 | A 股平均隔夜跌 0.06%~0.10%、盘中涨 0.10%（和 T+1 有关的论文一致） | 开盘买是对的；开盘卖每笔约少 0.05%，太小，不改 |
| 试得越多越容易碰上好看的（洛佩斯·德·普拉多） | 每个策略是 950~1872 种方案里的第一名 | 规则继续冻结，也不拿 2011–2016 重新调，否则这段也用废了 |
| 赚到钱要取出来（利弗莫尔买年金） | 系统没有这条 | 自己定一个比例，每年取一次 |

## 四、引文原文

- "Another lesson I learned early is that there is nothing new in Wall Street. … Whatever happens in the stock market to-day has happened before and will happen again." — *Reminiscences of a Stock Operator* (1923), I
- "Always sell what shows you a loss and keep what shows you a profit." — 同上, XII
- "After I paid off my debts in full I put a pretty fair amount into annuities. I made up my mind I wasn't going to be strapped and uncomfortable and minus a stake ever again." — 同上, XIV
- "If people with either large or small capital would look upon trading in stocks as an attempt to get 12 per cent. per annum on their money instead of 50 per cent. weekly, they would come out a good deal better in the long run." — S. A. Nelson, *The ABC of Stock Speculation* (1902), XII（标注为道氏理论）
- "The very essence of a panic is that it sweeps away every one who is overtrading — whether it be to a large or to a small extent." — 同上, XX
- "The great cause of loss in times of panic is the failure of the investor to keep enough of his capital in liquid form." — G. C. Selden, *Psychology of the Stock Market* (1912), VI
- "The greatest fault of ninety-nine out of one hundred active traders is being bullish at high prices and bearish at low prices." — 同上, VIII
- "Almost anyone can make money on imaginary trades, for these require no risk of any kind." — R. D. Wyckoff, *Studies in Tape Reading* (1910)
- "Then they always buy good stocks to the extent of their bank balances, which have been permitted to accumulate for just such an emergency." — H. Clews, *Fifty Years in Wall Street* (1908), III（说老手拄着拐杖在恐慌时来买）
- "An investor who proposes to ignore near-term market fluctuations needs greater resources for safety and must not operate on so large a scale, if at all, with borrowed money." — J. M. Keynes, *The General Theory* (1936), 12
- 「貴上極則反賤，賤下極則反貴。貴出如糞土，賤取如珠玉。」「人棄我取，人取我與。」——《史記·貨殖列傳》

## 五、读了什么，没读什么

- **下载了原文、按主题查着读（没有逐页通读）**：上面引用的几本，加上 Mackay《非同寻常的大众幻想》、Harper《投机心理学》、Gibson《投机的周期》、Butler《成功的股票投机》、Crump《证券投机理论》（最后一本只查了几个词，没有用到）。来源：古登堡计划、互联网档案馆、marxists.org。
- **只看公开摘录或论文摘要**：格雷厄姆《聪明的投资者》、林奇《彼得·林奇的成功投资》、马克斯《投资最重要的事》、塔勒布《黑天鹅》、萨普《通向财务自由之路》、道格拉斯《交易心理分析》、施瓦格《金融怪杰》、伯恩斯坦《投资的四大支柱》、洛佩斯·德·普拉多《金融机器学习》（"Researching and backtesting is like drinking and driving"，第十一章）。论文：Barber 和 Odean（2000）、Kaminski 和 Lo（2014）、Qiao 和 Dam（2020）、Bailey 和 López de Prado（2014）、An、Lou 和 Shi（2022）。
- 林奇"三个问题"、马克斯"六英尺高的人"等流传很广的句子，没有核对到出处，所以没有引用。

## 重跑

```
export COMBO_CACHE=某个目录
python scripts/oos_fetch.py dead_list && for k in raw real fin; do python scripts/oos_fetch.py $k; done    # 约 1 小时
for k in old full; do python scripts/oos_test.py build $k; python scripts/oos_test.py prep $k; python scripts/oos_test.py run $k; python scripts/oos_simple.py $k; done
python scripts/oos_why.py old
python scripts/book_test.py cash|risk|open|basket|chase|late
python scripts/oos_test.py publish
```
