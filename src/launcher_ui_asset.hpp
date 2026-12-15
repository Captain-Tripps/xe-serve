// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2::launcher {

inline constexpr const char* kLauncherUiHtml = R"XE_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xe-serve launcher</title>
<style>
:root{--bg:#fafaf8;--panel:#fff;--line:#deded8;--fg:#16161a;--dim:#6a6a72;--acc:#0b63c5;--onacc:#fff;--ok:#1a7f37;--warn:#a85a00;--bad:#c62828;--soft:#f0f0ec;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#101010;--panel:#161616;--line:#2a2a2a;--fg:#e6e6e6;--dim:#9b9b9b;--acc:#5cb3f2;--onacc:#0a0a0a;--ok:#7ee787;--warn:#e8c55a;--bad:#ff7b72;--soft:#1d1d1d;color-scheme:dark}}
:root[data-theme=dark]{--bg:#101010;--panel:#161616;--line:#2a2a2a;--fg:#e6e6e6;--dim:#9b9b9b;--acc:#5cb3f2;--onacc:#0a0a0a;--ok:#7ee787;--warn:#e8c55a;--bad:#ff7b72;--soft:#1d1d1d;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
.mono,pre,code,input,select,.pill,.tag,.num{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
svg.i{width:15px;height:15px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none;vertical-align:-3px}
header{display:flex;flex-wrap:wrap;align-items:center;gap:10px 18px;padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel);position:sticky;top:0;z-index:5}
.logo{display:flex;align-items:center;gap:8px;font-weight:700;letter-spacing:.2px;font-size:16px}
.logo svg{width:22px;height:22px;stroke:var(--acc)}
.ver{font:11px ui-monospace,monospace;color:var(--dim);border:1px solid var(--line);padding:1px 6px;border-radius:3px}
.hw{display:flex;flex-wrap:wrap;gap:6px 16px;margin-inline-start:6px;color:var(--dim);font-size:12.5px}
.hw b{color:var(--fg);font-weight:600}
.sp{flex:1}
.pill{display:inline-flex;align-items:center;gap:7px;font-size:12px;border:1px solid var(--line);padding:3px 10px;border-radius:999px;background:var(--panel)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--dim)}
.running .dot{background:var(--ok)}.starting .dot{background:var(--warn);animation:bl 1s infinite}.error .dot{background:var(--bad)}
@keyframes bl{50%{opacity:.3}}
button{font:inherit;font-size:12.5px;color:var(--fg);background:var(--panel);border:1px solid var(--line);padding:6px 12px;border-radius:5px;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
button:hover:not(:disabled){border-color:var(--acc);color:var(--acc)}
button:disabled{opacity:.45;cursor:not-allowed}
button.pri{background:var(--acc);border-color:var(--acc);color:var(--onacc);font-weight:600}
button.pri:hover:not(:disabled){color:var(--onacc);filter:brightness(1.1)}
button.dng{border-color:var(--bad);color:var(--bad)}
button.sm{padding:3px 8px;font-size:11.5px}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
main{max-width:1280px;margin:0 auto;padding:20px}
#auth{display:none;border:1px solid var(--warn);background:var(--panel);padding:12px 14px;margin-bottom:16px;border-radius:6px;gap:8px;align-items:center;flex-wrap:wrap}
#auth input{flex:1;min-width:200px}
input,select{font-size:12.5px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:6px 8px;width:100%}
input[type=checkbox]{width:auto}
#toast{display:none;border:1px solid var(--bad);color:var(--bad);padding:8px 12px;border-radius:6px;margin-bottom:16px;background:var(--panel);font-size:13px}
.banner{border:1px solid var(--line);background:var(--panel);border-radius:8px;padding:16px 18px;margin-bottom:22px}
.banner.running{border-color:var(--ok)}.banner.error{border-color:var(--bad)}.banner.starting{border-color:var(--warn)}
.btop{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;justify-content:space-between}
.btop h2{margin:0;font-size:17px}
.meta{color:var(--dim);font-size:12.5px;font-family:ui-monospace,monospace}
.meta b{color:var(--fg);font-weight:500}
.kv{margin:14px 0 4px}
.kvhead{display:flex;justify-content:space-between;font-size:12px;color:var(--dim);margin-bottom:5px;font-family:ui-monospace,monospace;gap:10px;flex-wrap:wrap}
.bar{position:relative;height:14px;border:1px solid var(--line);border-radius:3px;background:var(--soft)}
.bar i{display:block;height:100%;background:var(--ok);transition:width .4s}
.bar.amber i{background:var(--warn)}.bar.red i{background:var(--bad)}
.bar u{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--fg)}
.err{color:var(--bad);font-size:12.5px;margin-top:8px;white-space:pre-wrap}
.agents{margin-top:14px;border-top:1px solid var(--line);padding-top:12px}
.tabs{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:10px}
.tab{border-radius:999px;padding:4px 12px;font-size:12.5px}
.tab.on{background:var(--fg);color:var(--bg);border-color:var(--fg)}
.cmd{position:relative}
.cmd pre{margin:0;padding:10px 70px 10px 12px;background:var(--soft);border:1px solid var(--line);border-radius:5px;font-size:12px;white-space:pre-wrap;word-break:break-all;max-height:200px;overflow:auto}
.cmd button{position:absolute;top:6px;right:6px}
.fam{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:14px}
.fam h2{margin:0;font-size:12px;letter-spacing:1.5px;text-transform:uppercase;color:var(--dim)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,370px),1fr));gap:16px}
.card{border:1px solid var(--line);background:var(--panel);border-radius:8px;padding:16px;display:flex;flex-direction:column;gap:12px}
.card.active{border-color:var(--ok)}
.card h3{margin:0;font-size:16px;line-height:1.3}
.sub{color:var(--dim);font-size:13px}
.tags{display:flex;flex-wrap:wrap;gap:5px}
.tag{font-size:10.5px;letter-spacing:.6px;text-transform:uppercase;border:1px solid var(--line);color:var(--dim);padding:1px 7px;border-radius:3px}
.tag.acc{color:var(--acc);border-color:var(--acc)}.tag.ok{color:var(--ok);border-color:var(--ok)}.tag.warn{color:var(--warn);border-color:var(--warn)}.tag.bad{color:var(--bad);border-color:var(--bad)}
.mem{display:grid;grid-template-columns:repeat(3,1fr);border:1px solid var(--line);border-radius:5px;overflow:hidden}
.mem div{padding:6px 8px;border-inline-end:1px solid var(--line);font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.6px}
.mem div:last-child{border:0}
.mem b{display:block;font:600 14px ui-monospace,monospace;color:var(--fg);text-transform:none;letter-spacing:0}
.note{font-size:12.5px;color:var(--dim)}
.sw{font-size:12.5px;color:var(--warn);border:1px solid var(--warn);border-radius:5px;padding:7px 10px}
.speed{font-size:12.5px}
.speed .tag{margin-inline-start:6px}
.parts{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.part{display:inline-flex;align-items:center;gap:5px;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:2px 10px}
.part.ok{color:var(--ok);border-color:var(--ok)}
button.part{background:none;color:var(--acc);border-color:var(--acc);padding:2px 10px;font-size:12px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:auto}
.row .pri{flex:1;justify-content:center;padding:9px 14px}
details summary{cursor:pointer;font-size:12.5px;color:var(--dim);user-select:none}
details[open] summary{margin-bottom:10px;color:var(--fg)}
.tune{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.tune label{font-size:11.5px;color:var(--dim);display:flex;flex-direction:column;gap:3px}
.tune label.chk{flex-direction:row;align-items:center;gap:6px;grid-column:1/-1;color:var(--fg);font-size:12.5px}
.tune .cmd{grid-column:1/-1}
.logs{margin-top:24px;border:1px solid var(--line);border-radius:8px;background:var(--panel)}
.logs>summary{padding:10px 14px;font-weight:600;color:var(--fg)}
.logbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:0 14px 10px}
.logbar label{font-size:12.5px;color:var(--dim);display:flex;gap:5px;align-items:center}
#log{margin:0 14px 14px;height:260px;overflow:auto;background:var(--soft);border:1px solid var(--line);border-radius:5px;padding:10px;font-size:12px;white-space:pre-wrap;word-break:break-all}
.empty{color:var(--dim);padding:30px;text-align:center;border:1px dashed var(--line);border-radius:8px;grid-column:1/-1}
@media (max-width:640px){header{padding:10px 14px}main{padding:14px}.hw{margin:0}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<symbol id="i-chip" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="1.5"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></symbol>
<symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></symbol>
<symbol id="i-copy" viewBox="0 0 24 24"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/></symbol>
<symbol id="i-check" viewBox="0 0 24 24"><path d="M4 12.5l5 5L20 6.5"/></symbol>
<symbol id="i-dl" viewBox="0 0 24 24"><path d="M12 3v12M7 10l5 5 5-5M4 20h16"/></symbol>
<symbol id="i-play" viewBox="0 0 24 24"><path d="M7 4l13 8-13 8z"/></symbol>
<symbol id="i-stop" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="1"/></symbol>
<symbol id="i-warn" viewBox="0 0 24 24"><path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/></symbol>
</defs></svg>
<header>
  <div class="logo"><svg class="i"><use href="#i-chip"/></svg>xe-serve <span class="ver" id="ver">v0.15.0</span></div>
  <div class="hw" id="hw"></div>
  <div class="sp"></div>
  <span class="pill" id="pill"><span class="dot"></span><span id="pilltxt">Connecting…</span></span>
  <button id="theme" title="Toggle light / dark" aria-label="Toggle theme"><svg class="i"><use href="#i-sun"/></svg></button>
</header>
<main>
  <div id="auth"><span>This server needs an API key.</span><input type="password" id="keyin" placeholder="API key" autocomplete="off"><button class="pri" data-act="savekey">Save</button></div>
  <div id="toast" role="alert"></div>
  <section id="banner"></section>
  <div class="fam"><h2>Models</h2><div class="tabs" id="tabs"></div></div>
  <div class="grid" id="grid"></div>
  <details class="logs" open>
    <summary>Live console</summary>
    <div class="logbar">
      <div class="tabs" style="margin:0" id="logtabs"></div>
      <span class="sp"></span>
      <span class="meta" id="dlstat"></span>
      <label><input type="checkbox" id="auto" checked> Auto-scroll</label>
      <button class="sm" data-act="copylog"><svg class="i"><use href="#i-copy"/></svg>Copy logs</button>
      <button class="sm dng" data-act="dlcancel" id="dlcancel" hidden>Cancel download</button>
    </div>
    <pre id="log" class="mono"></pre>
  </details>
</main>
<script>
"use strict";
const $=(s,r)=>(r||document).querySelector(s);
const esc=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const store={get(k){try{return localStorage.getItem(k)}catch(e){return null}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
const ic=n=>'<svg class="i"><use href="#i-'+n+'"/></svg>';
let ST=null,KEY=store.get("xe-key")||"",TAB="recommended",AGENT="claude",LOGTAB="server",OV={},OPEN=new Set(),SIG="",needKey=false,offline=false,timer=0,lastLog="";
const TABS=[["recommended","Recommended"],["all","All"],["qwen","Qwen4-35B"],["deepseek","DeepSeek-V4.1 748B"],["gemma","Gemma-4"],["other","Other"]];
const AGENTS=[["claude","Claude Code"],["codex","Codex"],["opencode","OpenCode"],["pi","Pi"],["curl","curl"]];

function applyTheme(t){const r=document.documentElement;if(t==="light"||t==="dark")r.setAttribute("data-theme",t);else r.removeAttribute("data-theme")}
function toggleTheme(){const r=document.documentElement;let cur=r.getAttribute("data-theme");if(!cur)cur=matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light";const n=cur==="dark"?"light":"dark";store.set("xe-theme",n);applyTheme(n)}
applyTheme(store.get("xe-theme"));

function toast(m){const t=$("#toast");t.textContent=m;t.style.display="block";clearTimeout(toast.h);toast.h=setTimeout(()=>{t.style.display="none"},8000)}
function showAuth(on){$("#auth").style.display=on?"flex":"none"}
async function api(path,body){
  const h={};if(body!==undefined)h["Content-Type"]="application/json";if(KEY)h.Authorization="Bearer "+KEY;
  const r=await fetch(path,{method:body===undefined?"GET":"POST",headers:h,body:body===undefined?undefined:JSON.stringify(body)});
  if(r.status===401){needKey=true;showAuth(true);throw new Error("auth")}
  let j=null;try{j=await r.json()}catch(e){}
  if(!r.ok){const m=j&&(j.error||j.message);throw new Error(m?(typeof m==="string"?m:JSON.stringify(m)):"HTTP "+r.status)}
  return j;
}
async function refresh(){
  if(needKey)return;
  try{ST=await api("/api/state");offline=false;showAuth(false);render()}
  catch(e){if(e.message!=="auth"){offline=true;renderHead()}}
}
function schedule(){clearTimeout(timer);timer=setTimeout(async()=>{await refresh();schedule()},document.hidden?10000:2000)}
async function act(path,body){
  try{await api(path,body)}catch(e){if(e.message!=="auth")toast(e.message);return}
  await refresh();
}
function copyText(t){
  if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(t).catch(()=>fallback(t))}else fallback(t);
  function fallback(s){const a=document.createElement("textarea");a.value=s;a.style.position="fixed";a.style.opacity="0";document.body.appendChild(a);a.select();try{document.execCommand("copy")}catch(e){}a.remove()}
}
const num=(v,d)=>v==null||v===""||isNaN(+v)?d:+v;
const gb=v=>v==null?"–":(Math.round(+v*10)/10)+" GB";
function fmtUp(s){s=Math.max(0,Math.floor(s||0));const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?h+"h "+String(m).padStart(2,"0")+"m":m?m+"m "+String(s%60).padStart(2,"0")+"s":s+"s"}
const srvOn=()=>ST&&ST.server&&(ST.server.status==="running"||ST.server.status==="starting");
const recipeOf=id=>ST&&ST.recipes.find(r=>r.id===id);

function famKey(r){const f=(r.family||r.name||"").toLowerCase();return f.includes("qwen")?"qwen":f.includes("deepseek")?"deepseek":f.includes("gemma")?"gemma":"other"}
function ovOf(r){
  const d=r.defaults||{};
  const base={max_seq:d.max_seq,moe_host_gb:d.moe_host_gb,kv_quant:d.kv_quant,spec_k:d.spec_k,compact_threshold:d.compact_threshold,port:ST.serve_port||8000,expose_lan:ST.serve_host==="0.0.0.0"};
  return Object.assign(base,OV[r.id]||{});
}
function cmdFor(r){
  const o=ovOf(r),d=r.defaults||{},add=[];
  let c=r.serve_cmd||("xe-serve serve "+(r.serve_args||""));
  if(o.max_seq!=null&&o.max_seq!==d.max_seq)add.push("--max-seq "+o.max_seq);
  if(o.moe_host_gb!=null&&o.moe_host_gb!==d.moe_host_gb)add.push("--moe-host-gb "+o.moe_host_gb);
  if(o.kv_quant&&o.kv_quant!==d.kv_quant)add.push("--kv-quant "+o.kv_quant);
  const sf={mtp:"--mtp-k",dflash:"--dflash-k",dspark:"--dspark"}[d.spec_mode];
  if(sf&&o.spec_k!=null&&o.spec_k!==d.spec_k)add.push(sf+" "+o.spec_k);
  if(o.compact_threshold!=null&&o.compact_threshold!==d.compact_threshold)add.push("--compact-threshold "+o.compact_threshold);
  if(o.port!==(ST.serve_port||8000))add.push("--port "+o.port);
  if(o.expose_lan&&ST.serve_host!=="0.0.0.0")add.push("--host 0.0.0.0");
  return add.length?c+" "+add.join(" "):c;
}

function renderHead(){
  const s=ST&&ST.server,h=ST&&ST.hardware;
  if(ST)$("#ver").textContent=ST.version?(String(ST.version).charAt(0)==="v"?ST.version:"v"+ST.version):"v0.15.0";
  if(h){
    const gpu=(h.gpus||0)+"× "+esc(h.card_label||"GPU")+" · <b>"+gb(h.total_vram_gb)+"</b> VRAM";
    const ram="RAM <b>"+gb(h.host_ram_gb)+"</b>"+(h.host_ram_avail_gb!=null?" ("+gb(h.host_ram_avail_gb)+" free)":"");
    const disk="Disk <b>"+gb(h.disk_free_gb)+"</b> free"+(h.storage_kind?' <span class="tag '+(/nvme/i.test(h.storage_kind)?"ok":"warn")+'">'+esc(h.storage_kind)+"</span>":"");
    $("#hw").innerHTML="<span>"+gpu+"</span><span>"+ram+"</span><span>"+disk+"</span>";
  }
  let cls="",txt="Stopped";
  if(offline){txt="Offline"}
  else if(!ST){txt="Connecting…"}
  else{const st=s.status;cls=st;txt=st==="running"?"Running :"+(s.port||ST.serve_port):st==="starting"?"Starting…":st==="error"?"Error":"Stopped"}
  $("#pill").className="pill "+cls;$("#pilltxt").textContent=txt;
}

function renderBanner(){
  const el=$("#banner");
  if(!ST||ST.server.status==="stopped"){el.innerHTML="";return}
  const s=ST.server,hl=s.health||{},r=recipeOf(s.recipe_id);
  const max=hl.effective_max_seq||hl.kv_pool_capacity_tokens||0,used=hl.kv_pool_used_tokens||0;
  const pct=max?Math.min(100,used/max*100):0,tick=max&&hl.compact_at_tokens?Math.min(100,hl.compact_at_tokens/max*100):0;
  const cls=hl.compact_at_tokens&&used>=hl.compact_at_tokens?"red":(tick&&pct>=tick*0.8)?"amber":"";
  const ep="http://"+location.hostname+":"+(s.port||ST.serve_port)+"/v1";
  const name=r?r.name:(s.recipe_id||"model");
  const kv=s.status==="running"&&hl.reachable?
    '<div class="kv"><div class="kvhead"><span>KV context budget</span><span>'+used.toLocaleString()+" / "+max.toLocaleString()+" tokens"+(hl.kv_pool_free_tokens!=null?" · "+hl.kv_pool_free_tokens.toLocaleString()+" free":"")+(hl.compact_at_tokens?" · compact at "+hl.compact_at_tokens.toLocaleString():"")+" · active "+(hl.active_requests||0)+'</span></div><div class="bar '+cls+'"><i style="width:'+pct.toFixed(1)+'%"></i>'+(tick?'<u style="left:'+tick.toFixed(1)+'%" title="compact threshold"></u>':"")+"</div></div>":
    (s.status==="starting"?'<div class="meta" style="margin-top:10px">Loading model and compiling kernels… see console below.</div>':"");
  const ag=ST.agents||{},cur=ag[AGENT];
  const agv=cur==null?"(not available)":typeof cur==="string"?cur:JSON.stringify(cur,null,2);
  const agents=s.status==="running"?'<div class="agents"><div class="meta" style="margin-bottom:8px">Connect a coding agent</div><div class="tabs">'+AGENTS.map(a=>'<button class="tab'+(a[0]===AGENT?" on":"")+'" data-act="agent" data-v="'+a[0]+'">'+a[1]+"</button>").join("")+'</div><div class="cmd"><pre>'+esc(agv)+'</pre><button class="sm" data-act="copy">'+ic("copy")+"Copy</button></div></div>":"";
  el.innerHTML='<div class="banner '+esc(s.status)+'"><div class="btop"><div><h2>'+esc(name)+'</h2><div class="meta">PID <b>'+esc(s.pid||"–")+"</b> · up <b>"+fmtUp(s.uptime_s)+"</b> · <b>"+esc(ep)+'</b> <button class="sm" data-act="copyep" data-v="'+esc(ep)+'">'+ic("copy")+'</button></div></div><button class="dng" data-act="stop">'+ic("stop")+"Stop</button></div>"+kv+(s.last_error?'<div class="err">'+esc(s.last_error)+"</div>":"")+agents+"</div>";
}

function partsHtml(r){
  const ds=r.downloads||[],dl=ST.download||{},busy=dl.status==="running";
  if(!ds.length)return"";
  const missing=ds.filter(d=>!d.installed);
  const pills=ds.map(d=>{
    const act=busy&&dl.recipe_id===r.id&&(dl.part_id===d.id||dl.part_id==="all");
    if(d.installed)return'<span class="part ok">'+ic("check")+esc(d.label)+(d.size_gb?" · "+gb(d.size_gb):"")+"</span>";
    return'<button class="part" data-act="dl" data-id="'+esc(r.id)+'" data-part="'+esc(d.id)+'"'+(busy?" disabled":"")+">"+ic("dl")+esc(d.label)+(d.size_gb?" · "+gb(d.size_gb):"")+(act?" …":"")+"</button>";
  }).join("");
  const all=missing.length>1?'<button class="sm" data-act="dl" data-id="'+esc(r.id)+'" data-part="all"'+(busy?" disabled":"")+">"+ic("dl")+"Download all missing</button>":"";
  const cmds=missing.filter(d=>d.cmd).map(d=>d.cmd).join("\n");
  const hf=cmds?'<details><summary>Copy <code>hf download</code> commands</summary><div class="cmd"><pre>'+esc(cmds)+'</pre><button class="sm" data-act="copy">'+ic("copy")+"Copy</button></div></details>":"";
  return'<div class="parts">'+pills+all+"</div>"+hf;
}

function tuneHtml(r){
  const o=ovOf(r),d=r.defaults||{};
  const kvs=Array.from(new Set(["bf16","int8","int4","k8v4"].concat(d.kv_quant?[d.kv_quant]:[])));
  const sl={mtp:"Draft K (--mtp-k)",dflash:"Draft K (--dflash-k)",dspark:"Draft K (--dspark)"}[d.spec_mode];
  const f=(k,l,t,x)=>'<label>'+l+'<input data-k="'+k+'" type="'+t+'" value="'+esc(o[k]==null?"":o[k])+'" '+(x||"")+"></label>";
  return'<details data-open="'+esc(r.id)+'"'+(OPEN.has(r.id)?" open":"")+"><summary>Tune flags &amp; CLI</summary><div class=\"tune\" data-id=\""+esc(r.id)+'">'+
    f("max_seq","Max context (--max-seq)","number",'min="512" step="1024"')+
    f("moe_host_gb","Host RAM cache (--moe-host-gb)","number",'min="0" step="1"')+
    '<label>KV quant (--kv-quant)<select data-k="kv_quant">'+kvs.map(v=>"<option"+(v===o.kv_quant?" selected":"")+">"+esc(v)+"</option>").join("")+"</select></label>"+
    (sl?f("spec_k",sl,"number",'min="0" max="16" step="1"'):"")+
    f("compact_threshold","Compact threshold (--compact-threshold)","number",'min="0.1" max="1" step="0.05"')+
    f("port","Port","number",'min="1" max="65535"')+
    '<label class="chk"><input data-k="expose_lan" type="checkbox"'+(o.expose_lan?" checked":"")+"> Expose on LAN / Tailscale (0.0.0.0)</label>"+
    '<div class="cmd"><pre class="pv">'+esc(cmdFor(r))+'</pre><button class="sm" data-act="copy">'+ic("copy")+"Copy</button></div></div></details>";
}

function cardHtml(r){
  const s=ST.server,mine=srvOn()&&s.recipe_id===r.id,other=srvOn()&&!mine;
  const tags=[];
  if(r.recommended||r.badge==="RECOMMENDED")tags.push('<span class="tag acc">Recommended</span>');
  else if(r.badge)tags.push('<span class="tag">'+esc(r.badge)+"</span>");
  tags.push(r.fits===false?'<span class="tag bad">Does not fit</span>':'<span class="tag ok">Fits</span>');
  if(r.storage_warning)tags.push('<span class="tag warn">Disk / RAM warning</span>');
  if(r.installed)tags.push('<span class="tag ok">Installed</span>');
  let btn;
  if(mine)btn='<button class="dng" data-act="stop">'+ic("stop")+"Stop</button><button class=\"pri\" disabled>Running</button>";
  else{
    const why=other?"Another model is running. Stop it first.":!r.installed?"Model files are missing. Download them first.":"";
    btn='<button class="pri" data-act="start" data-id="'+esc(r.id)+'"'+(why?' disabled title="'+esc(why)+'"':"")+">"+ic("play")+"Launch model</button>";
  }
  return'<article class="card'+(mine?" active":"")+'" data-id="'+esc(r.id)+'"><div><h3>'+esc(r.name)+'</h3><div class="sub">'+esc(r.subtitle||"")+'</div></div><div class="tags">'+tags.join("")+"</div>"+
    '<div class="mem"><div>VRAM<b>'+gb(r.vram_gb)+"</b></div><div>Host RAM<b>"+gb(r.ram_gb)+"</b></div><div>Disk<b>"+gb(r.disk_gb)+"</b></div></div>"+
    (r.speed_hint?'<div class="speed">'+esc(r.speed_hint)+(r.provenance?'<span class="tag">'+esc(r.provenance)+"</span>":"")+"</div>":"")+
    (r.fit_note?'<div class="note">'+esc(r.fit_note)+"</div>":"")+
    (r.storage_warning?'<div class="sw">'+ic("warn")+" "+esc(r.storage_warning)+"</div>":"")+
    partsHtml(r)+tuneHtml(r)+'<div class="row">'+btn+"</div></article>";
}

function renderGrid(){
  const rs=ST.recipes||[];
  const sig=JSON.stringify([TAB,rs,ST.server.status,ST.server.recipe_id,ST.download.status,ST.download.recipe_id,ST.download.part_id,ST.serve_port,ST.serve_host]);
  if(sig===SIG)return;SIG=sig;
  $("#tabs").innerHTML=TABS.map(t=>'<button class="tab'+(t[0]===TAB?" on":"")+'" data-act="tab" data-v="'+t[0]+'">'+t[1]+"</button>").join("");
  const list=rs.filter(r=>TAB==="all"||(TAB==="recommended"?r.recommended:famKey(r)===TAB));
  $("#grid").innerHTML=list.length?list.map(cardHtml).join(""):'<div class="empty">No models in this view.</div>';
}

function renderLogs(){
  $("#logtabs").innerHTML=[["server","Server logs"],["download","Download progress"]].map(t=>'<button class="tab'+(t[0]===LOGTAB?" on":"")+'" data-act="logtab" data-v="'+t[0]+'">'+t[1]+"</button>").join("");
  const dl=ST.download||{},run=dl.status==="running";
  $("#dlcancel").hidden=!run;
  $("#dlstat").textContent=dl.status&&dl.status!=="idle"?"download: "+dl.status+(dl.part_id?" · "+dl.part_id:"")+(dl.repo?" · "+dl.repo:""):"";
  const lines=(LOGTAB==="server"?ST.server.logs:dl.logs)||[];
  let txt=lines.join("\n");
  if(LOGTAB==="download"&&dl.last_error)txt+=(txt?"\n":"")+"error: "+dl.last_error;
  const key=LOGTAB+"|"+txt.length+"|"+txt.slice(-64);
  if(key===lastLog)return;lastLog=key;
  const el=$("#log");el.textContent=txt||"(no output yet)";
  if($("#auto").checked)el.scrollTop=el.scrollHeight;
}

function render(){renderHead();renderBanner();renderGrid();renderLogs()}

document.addEventListener("click",e=>{
  const b=e.target.closest("[data-act]");if(!b)return;
  const a=b.dataset.act,v=b.dataset.v;
  if(a==="copy"){const p=$("pre",b.parentNode);if(p)copyText(p.textContent)}
  else if(a==="copyep")copyText(v);
  else if(a==="copylog")copyText($("#log").textContent);
  else if(a==="tab"){TAB=v;SIG="";render()}
  else if(a==="agent"){AGENT=v;renderBanner()}
  else if(a==="logtab"){LOGTAB=v;lastLog="";renderLogs()}
  else if(a==="stop")act("/api/stop",{});
  else if(a==="dlcancel")act("/api/download/cancel",{});
  else if(a==="dl")act("/api/download",{recipe_id:b.dataset.id,part_id:b.dataset.part});
  else if(a==="start"){
    const r=recipeOf(b.dataset.id);if(!r)return;
    const o=ovOf(r),ov={};
    ["max_seq","moe_host_gb","spec_k","compact_threshold","port"].forEach(k=>{if(o[k]!=null&&o[k]!=="")ov[k]=+o[k]});
    if(o.kv_quant)ov.kv_quant=o.kv_quant;
    ov.expose_lan=!!o.expose_lan;
    act("/api/start",{recipe_id:r.id,overrides:ov});
  }
  else if(a==="savekey"){KEY=$("#keyin").value.trim();store.set("xe-key",KEY);needKey=false;refresh()}
});
document.addEventListener("input",e=>{
  const t=e.target,k=t.dataset&&t.dataset.k;if(!k)return;
  const box=t.closest(".tune");if(!box)return;
  const id=box.dataset.id,r=recipeOf(id);if(!r)return;
  const o=OV[id]=OV[id]||{};
  o[k]=t.type==="checkbox"?t.checked:t.type==="number"?num(t.value,null):t.value;
  $(".pv",box).textContent=cmdFor(r);
});
document.addEventListener("toggle",e=>{const id=e.target.dataset&&e.target.dataset.open;if(!id)return;if(e.target.open)OPEN.add(id);else OPEN.delete(id)},true);
document.addEventListener("visibilitychange",()=>{if(!document.hidden){refresh();schedule()}});
$("#theme").addEventListener("click",toggleTheme);
$("#keyin").addEventListener("keydown",e=>{if(e.key==="Enter")$("[data-act=savekey]").click()});
refresh().then(schedule);
</script>
</body>
</html>
)XE_UI";

} // namespace xe2::launcher
