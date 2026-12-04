"""Self-contained HTML report (Plotly via pinned CDN, data embedded as JSON)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from ivp.data.universe import SPREAD_SHIFT

PLOTLY = "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o


def build_payload(result: dict) -> dict:
    s = result["summary"]
    scored = result["scored"].copy()
    scored = scored.sort_values(["date", "trade_id"])
    n_cal = min(1000, len(scored) // 5)
    q_split = float(np.quantile(scored["score"].iloc[:n_cal], min(1.0, math.ceil((n_cal + 1) * 0.9) / n_cal)))
    win = 300
    roll = pd.DataFrame({
        "date": scored["date"].values,
        "aci": (1 - scored["miss90"]).rolling(win, min_periods=win // 2).mean().values,
        "gauss": (scored["score"] <= norm.ppf(0.95)).astype(float).rolling(win, min_periods=win // 2).mean().values,
        "split": (scored["score"] <= q_split).astype(float).rolling(win, min_periods=win // 2).mean().values,
    }).groupby("date").last().dropna().reset_index()

    fan = result["fan"]
    fans = {}
    showcase = s.get("showcase", {})
    trades = result["engine"].obs
    for label, isin in showcase.items():
        f = fan[fan["isin"] == isin]
        if f.empty:
            continue
        tr = trades[(trades["isin"] == isin) & (trades["date"] >= f["date"].min())]
        fans[label] = {"isin": isin, "date": f["date"].tolist(), "price": f["price"].tolist(),
                       "fair_lo": f["fair_lo"].tolist(), "fair_hi": f["fair_hi"].tolist(),
                       "pi_lo": f["pi_lo"].tolist(), "pi_hi": f["pi_hi"].tolist(),
                       "true": f["true_price"].tolist(),
                       "trade_date": tr["date"].tolist(), "trade_price": tr["clean_price"].tolist()}

    val = result["valuations"].copy()
    cols = ["isin", "rating", "clean_price", "ytm_xirr_pct", "z_spread_bps", "fair_ci_90", "trade_pi_90",
            "grade", "staleness_bucket", "bond_trade_count", "cold_start"]
    val = val[[c for c in cols if c in val.columns]].sort_values(["grade", "z_spread_bps"], ascending=[False, False])
    truth = result.get("truth")
    return _clean({
        "summary": s,
        "rolling": {c: roll[c].tolist() for c in roll.columns},
        "stress_start": truth.stress_start if truth is not None else None,
        "fans": fans,
        "valuations": val.to_dict("records"),
    })


def write_report(result: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = build_payload(result)
    html = _TEMPLATE.replace("__PLOTLY__", PLOTLY).replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
    path = out / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Illiquid Bond Valuation</title>
<script src="__PLOTLY__"></script>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1f24;--muted:#61656f;--line:#e3e3df;--accent:#2457d6;--good:#1d8a5a;--warn:#b5651d;--bad:#b42335;--band:rgba(36,87,214,.14);--band2:rgba(36,87,214,.07)}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#121317;--panel:#1a1c21;--ink:#e8e9ec;--muted:#9a9ea8;--line:#2a2d34;--accent:#7aa2ff;--good:#4cc38a;--warn:#e2a25a;--bad:#ff6b7d;--band:rgba(122,162,255,.20);--band2:rgba(122,162,255,.09)}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 6px}p.lede{color:var(--muted);margin:0 0 20px;max-width:820px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}.kpi .l{color:var(--muted);font-size:13px}
.kpi .s{font-size:12px;color:var(--muted)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;min-width:0}
.card h3{font-size:14px;margin:2px 0 2px}.card .note{color:var(--muted);font-size:12.5px;margin:0 0 6px}
.chart{width:100%;height:320px}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--panel)}
td:first-child,th:first-child{text-align:left}.tbl{max-height:460px;overflow:auto}
.g{display:inline-block;min-width:22px;text-align:center;border-radius:5px;padding:0 6px;font-weight:650}
.gA{background:rgba(29,138,90,.15);color:var(--good)}.gB{background:rgba(36,87,214,.13);color:var(--accent)}.gC{background:rgba(181,101,29,.15);color:var(--warn)}.gD{background:rgba(180,35,53,.14);color:var(--bad)}
input{width:100%;max-width:320px;padding:7px 10px;border:1px solid var(--line);border-radius:7px;background:var(--panel);color:var(--ink);margin:6px 0 10px}
select{padding:6px 8px;border:1px solid var(--line);border-radius:7px;background:var(--panel);color:var(--ink)}
.muted{color:var(--muted)}code{font-size:12.5px}
</style></head><body><main>
<h1>Illiquid Bond Valuation</h1>
<p class="lede">Walk-forward backtest on a simulated Indian corporate-bond market with known ground truth. Every print is predicted before the engine sees it. Point estimates come from a hierarchical state-space spread model. Intervals are calibrated by Mondrian adaptive conformal inference.</p>
<div class="kpis" id="kpis"></div>

<h2>Calibration</h2>
<div class="grid">
 <div class="card"><h3>Nominal vs empirical coverage</h3><p class="note">Next-print prediction intervals. The diagonal is perfect calibration.</p><div id="cal" class="chart"></div></div>
 <div class="card"><h3>Rolling 90% coverage through the stress regime</h3><p class="note">300-print rolling window. The shaded band marks the stress shock.</p><div id="roll" class="chart"></div></div>
 <div class="card"><h3>Coverage by staleness (Mondrian categories)</h3><p class="note">Each bucket gets its own guarantee. Line: median 90% width (bps, right axis).</p><div id="stale" class="chart"></div></div>
 <div class="card"><h3>PIT histogram (raw Gaussian model)</h3><p class="note">A flat histogram means calibrated. Humps show the misspecification that conformal corrects.</p><div id="pit" class="chart"></div></div>
</div>

<h2>Accuracy</h2>
<div class="grid">
 <div class="card"><h3>Next-print error by staleness</h3><p class="note">Mean absolute spread error, bps. Lower is better.</p><div id="acc" class="chart"></div></div>
 <div class="card"><h3>Fair-value error vs ground truth</h3><p class="note">Mean absolute clean-price error, ₹ per 100 face.</p><div id="fv" class="chart"></div></div>
</div>

<h2>Bond explorer</h2>
<div class="card"><h3>Estimate, fair-value 90% CI and trade 90% PI</h3>
<p class="note">Dots: observed prints. Dashed: true fair value (simulation only). <select id="fansel"></select></p>
<div id="fan" class="chart" style="height:380px"></div></div>

<h2>End-of-horizon valuations</h2>
<div class="card"><input id="flt" placeholder="Filter by ISIN, rating, grade…"><div class="tbl"><table id="vt"></table></div></div>
<p class="muted" style="margin-top:28px;font-size:12.5px" id="foot"></p>
</main>
<script>
const D=__DATA__;const S=D.summary;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C={ink:css('--ink'),muted:css('--muted'),line:css('--line'),a:css('--accent'),good:css('--good'),warn:css('--warn'),bad:css('--bad'),band:css('--band'),band2:css('--band2')};
const L=(o={})=>Object.assign({margin:{l:52,r:16,t:10,b:42},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:C.ink,size:12},
 xaxis:{gridcolor:C.line,zeroline:false},yaxis:{gridcolor:C.line,zeroline:false},legend:{orientation:'h',y:-0.2},hovermode:'x unified'},o);
const cfg={displayModeBar:false,responsive:true};
const pct=x=>(100*x).toFixed(1)+'%',f2=x=>x==null?'–':(+x).toFixed(2);
const cal90=S.calibration.find(r=>Math.abs(r.level-0.9)<1e-9);
const reg=(S.coverage_by_regime||[]).find(r=>r.regime==='stress_90d');
const acc=S.next_trade_accuracy, fv=S.fair_value_accuracy, perf=S.performance;
const k=[
 ['90% PI coverage',pct(cal90.aci_mondrian),'95% CI '+pct(cal90.aci_ci95[0])+' – '+pct(cal90.aci_ci95[1])],
 ['Stress-window coverage',reg?pct(reg.aci_cov90):'–',reg?('Gaussian '+pct(reg.gaussian_cov90)+' · static conformal '+pct(reg.split_cov90)):''],
 ['Next-print MAE',acc.model.mae_bps.toFixed(1)+' bps','matrix '+acc.matrix.mae_bps.toFixed(1)+' · last '+acc.last_spread.mae_bps.toFixed(1)+' bps'],
 fv?['Fair-value MAE','₹'+fv.model.mae_price.toFixed(2),'matrix ₹'+fv.matrix.mae_price.toFixed(2)+' · last ₹'+fv.last_spread.mae_price.toFixed(2)]:null,
 ['Quote latency p50 / p99',(perf.quote_latency_us_p50/1000).toFixed(2)+' / '+(perf.quote_latency_us_p99/1000).toFixed(2)+' ms',Math.round(perf.ingest_trades_per_s).toLocaleString()+' prints/s ingest'],
].filter(Boolean);
document.getElementById('kpis').innerHTML=k.map(([l,v,s])=>`<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join('');

const lv=S.calibration.map(r=>r.level);
Plotly.newPlot('cal',[
 {x:[0.45,1],y:[0.45,1],mode:'lines',line:{color:C.muted,dash:'dot',width:1},name:'ideal',hoverinfo:'skip'},
 {x:lv,y:S.calibration.map(r=>r.gaussian_model),mode:'lines+markers',name:'Gaussian model',line:{color:C.warn}},
 {x:lv,y:S.calibration.map(r=>r.split_conformal_static),mode:'lines+markers',name:'Static split conformal',line:{color:C.muted}},
 {x:lv,y:S.calibration.map(r=>r.aci_mondrian),mode:'lines+markers',name:'Mondrian ACI (ours)',line:{color:C.a,width:3},
  error_y:{type:'data',symmetric:false,array:S.calibration.map(r=>r.aci_ci95[1]-r.aci_mondrian),arrayminus:S.calibration.map(r=>r.aci_mondrian-r.aci_ci95[0]),color:C.a,thickness:1}}
],L({xaxis:{title:'nominal level',gridcolor:C.line},yaxis:{title:'empirical coverage',gridcolor:C.line},hovermode:'closest'}),cfg);

const R=D.rolling;const shapes=[];
if(D.stress_start){const s0=new Date(D.stress_start);const s1=new Date(s0.getTime()+60*864e5);
 shapes.push({type:'rect',xref:'x',yref:'paper',x0:D.stress_start,x1:s1.toISOString().slice(0,10),y0:0,y1:1,fillcolor:C.bad,opacity:.08,line:{width:0}});}
shapes.push({type:'line',xref:'paper',x0:0,x1:1,y0:.9,y1:.9,line:{color:C.muted,dash:'dot',width:1}});
Plotly.newPlot('roll',[
 {x:R.date,y:R.gauss,name:'Gaussian model',line:{color:C.warn}},
 {x:R.date,y:R.split,name:'Static split conformal',line:{color:C.muted}},
 {x:R.date,y:R.aci,name:'Mondrian ACI (ours)',line:{color:C.a,width:2.5}}],
 L({shapes,yaxis:{tickformat:'.0%',gridcolor:C.line}}),cfg);

const cb=S.coverage_by_staleness;
Plotly.newPlot('stale',[
 ...[80,90,95].map((l,i)=>({type:'bar',x:cb.map(r=>r.bucket),y:cb.map(r=>r['cov'+l]),name:l+'%',marker:{color:[C.band,C.a,C.ink][i]},
   text:cb.map(r=>pct(r['cov'+l])),textposition:'outside',cliponaxis:false})),
 {x:cb.map(r=>r.bucket),y:cb.map(r=>r.width90_bps_median),yaxis:'y2',mode:'lines+markers',name:'90% width (bps)',line:{color:C.warn}}],
 L({barmode:'group',yaxis:{range:[0.6,1.04],tickformat:'.0%',gridcolor:C.line},yaxis2:{overlaying:'y',side:'right',showgrid:false,title:'bps'},hovermode:'closest'}),cfg);

Plotly.newPlot('pit',[{type:'bar',x:S.pit_hist.map((_,i)=>((i+.5)/10).toFixed(2)),y:S.pit_hist,marker:{color:C.a}}],
 L({yaxis:{title:'prints',gridcolor:C.line},xaxis:{title:'PIT'},showlegend:false,hovermode:'closest'}),cfg);

const ab=acc.by_staleness;
Plotly.newPlot('acc',[['model_mae_bps','Model (ours)',C.a],['matrix_mae_bps','Matrix pricing',C.warn],['last_spread_mae_bps','Last traded spread',C.muted]]
 .map(([k,n,c])=>({type:'bar',x:ab.map(r=>r.bucket),y:ab.map(r=>r[k]),name:n,marker:{color:c}})),L({barmode:'group',yaxis:{title:'bps',gridcolor:C.line},hovermode:'closest'}),cfg);
if(fv){const fb=fv.by_staleness.slice().sort((a,b)=>['<=7d','8-30d','31-120d','>120d/never'].indexOf(a.bucket)-['<=7d','8-30d','31-120d','>120d/never'].indexOf(b.bucket));
Plotly.newPlot('fv',[['model_mae_price','Model (ours)',C.a],['matrix_mae_price','Matrix pricing',C.warn],['last_mae_price','Last traded spread',C.muted]]
 .map(([k,n,c])=>({type:'bar',x:fb.map(r=>r.bucket),y:fb.map(r=>r[k]),name:n,marker:{color:c}})),L({barmode:'group',yaxis:{title:'₹ / 100 face',gridcolor:C.line},hovermode:'closest'}),cfg);}
else document.getElementById('fv').innerHTML='<p class="muted">No ground truth for this dataset.</p>';

const sel=document.getElementById('fansel');const names={liquid:'Liquid bond',sparse:'Sparsely traded',never_traded:'Never traded',stressed_issuer:'Issuer hit by credit event'};
Object.keys(D.fans).forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=(names[k]||k)+' · '+D.fans[k].isin;sel.appendChild(o)});
function fan(k){const f=D.fans[k];if(!f)return;
 Plotly.react('fan',[
  {x:f.date,y:f.pi_hi,line:{width:0},hoverinfo:'skip',showlegend:false},
  {x:f.date,y:f.pi_lo,fill:'tonexty',fillcolor:C.band2,line:{width:0},name:'trade 90% PI'},
  {x:f.date,y:f.fair_hi,line:{width:0},hoverinfo:'skip',showlegend:false},
  {x:f.date,y:f.fair_lo,fill:'tonexty',fillcolor:C.band,line:{width:0},name:'fair value 90% CI'},
  {x:f.date,y:f.price,name:'estimate',line:{color:C.a,width:2}},
  {x:f.date,y:f.true,name:'true fair value',line:{color:C.ink,dash:'dash',width:1.2}},
  {x:f.trade_date,y:f.trade_price,mode:'markers',name:'prints',marker:{color:C.warn,size:6}}],
  L({yaxis:{title:'clean price',gridcolor:C.line}}),cfg);}
sel.onchange=()=>fan(sel.value);fan(sel.value);

const V=D.valuations;const vt=document.getElementById('vt');
function rng(a){return a?f2(a[0])+' – '+f2(a[1]):'unbounded'}
function draw(q){q=(q||'').toLowerCase();const rows=V.filter(r=>!q||JSON.stringify(r).toLowerCase().includes(q)).slice(0,400);
 vt.innerHTML='<tr><th>ISIN</th><th>Rating</th><th>Price</th><th>YTM %</th><th>Z-spread</th><th>Fair 90% CI</th><th>Trade 90% PI</th><th>Grade</th><th>Staleness</th><th>Prints</th></tr>'+
 rows.map(r=>`<tr><td><code>${r.isin}</code>${r.cold_start?' <span class="muted">(cold)</span>':''}</td><td>${r.rating}</td><td>${f2(r.clean_price)}</td><td>${f2(r.ytm_xirr_pct)}</td><td>${Math.round(r.z_spread_bps)}</td><td>${rng(r.fair_ci_90)}</td><td>${rng(r.trade_pi_90)}</td><td><span class="g g${r.grade}">${r.grade}</span></td><td>${r.staleness_bucket}</td><td>${r.bond_trade_count}</td></tr>`).join('');}
document.getElementById('flt').oninput=e=>draw(e.target.value);draw();
const dd=S.data;document.getElementById('foot').textContent=`${dd.bonds} bonds · ${dd.issuers} issuers · ${dd.trades.toLocaleString()} prints · train ≤ ${dd.train_end} · ${dd.test_days} out-of-sample days · ${S.n_scored_trades.toLocaleString()} scored prints. ${S.calibration_note}.`;
</script></body></html>
"""
