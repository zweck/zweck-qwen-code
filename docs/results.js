"use strict";
const get = id => document.getElementById(id);
const arms = [["q2","2-bit base"],["grpo","zweck Rust"],["q4","4-bit base"],["q8","8-bit base"]];
const names = {pass:"Passed",compile_error:"Compile error",test_failure:"Test failed"};
const captions = {
  poly:["Complete libraries","The primary comparison used 30 whole-file replacements. The adapter cut compile failures from 18 to 13 on the first try, yet it still solved the same number of libraries as the 2-bit base."],
  bevy:["Game systems","The adapter solved five more tasks than the 2-bit base after feedback. In a separate run, shuffling retry batches reduced that lead to three. This small sample leaves the size of the effect uncertain."],
  rust:["Standalone functions","The adapter finished seven behind 8-bit Qwen. In a separate test on the same 29 failed drafts from the 2-bit base, they made 16 and 17 successful repairs respectively."]
};
let suite="poly", data=[];
function add(parent,tag,content,cls=""){
  const node=document.createElement(tag);
  node.className=cls;
  node.textContent=content;
  parent.append(node);
  return node;
}
function render(){
  const tasks=data.filter(x=>x.suite===suite);
  const stage=get("stage").value;
  const passed=(t,m)=>t[m+"_"+stage]==="pass";
  const fixed=(t,m)=>t[m+"_first"]!=="pass" && t[m+"_final"]==="pass";
  const total=tasks.length;
  get("chartTitle").textContent=stage==="final"?"Solved with up to one retry":"Solved on the first attempt";
  get("bars").replaceChildren();
  for(const [m,label] of arms){
    const n=tasks.filter(t=>passed(t,m)).length;
    const row=add(get("bars"),"div","","bar"+(m==="grpo"?" z":""));
    add(row,"span",label);
    add(add(row,"div","","track"),"i","").style.width=(100*n/total)+"%";
    add(row,"b",n+"/"+total);
    add(row,"small",(100*n/total).toFixed(1)+"%");
  }
  const left=tasks.filter(t=>passed(t,"grpo")&&!passed(t,"q8")).length;
  const right=tasks.filter(t=>!passed(t,"grpo")&&passed(t,"q8")).length;
  get("note").textContent="Head to head with 8-bit Qwen, zweck solved "+left+" tasks that Qwen missed. Qwen solved "+right+" that zweck missed.";
  get("takeaway").textContent=captions[suite][0];
  get("copy").textContent=captions[suite][1];
  const filter=get("filter").value;
  const query=get("search").value.trim().toLowerCase();
  get("rows").replaceChildren();
  let visible=0;
  for(const t of tasks){
    if(!t.task.toLowerCase().includes(query)) continue;
    const z=passed(t,"grpo"),q=passed(t,"q8");
    if(!({all:true,wins:z&&!q,losses:q&&!z,diff:z!==passed(t,"q2"),repairs:fixed(t,"grpo")})[filter]) continue;
    visible++;
    const row=add(get("rows"),"tr","");
    add(row,"td",t.task);
    for(const [m] of arms){
      const status=t[m+"_"+stage];
      add(row,"td",stage==="final"&&fixed(t,m)?"Repaired":names[status],status+(m==="grpo"?" z":""));
    }
  }
  const notes=stage==="raw"?"Scored exactly as submitted.":suite==="rust"?"Function signature supplied.":"One enclosing Markdown fence allowed.";
  get("details").textContent=visible+" of "+total+" tasks · "+notes+(stage==="final"?" Repaired means the retry passed.":"");
}
function update(){
  const stage=get("stage"),filter=get("filter");
  stage.querySelector('[value="raw"]').disabled=suite!=="bevy";
  if(suite!=="bevy"&&stage.value==="raw") stage.value="first";
  filter.querySelector('[value="repairs"]').disabled=stage.value!=="final";
  if(stage.value!=="final"&&filter.value==="repairs") filter.value="all";
  render();
}
async function load(){
  const response=await fetch("comparison.csv");
  if(!response.ok) throw Error("unavailable");
  // Release CSV fields are restricted to letters, digits, dots, underscores and hyphens.
  const [header,...lines]=(await response.text()).trim().split(/\r?\n/);
  const keys=header.split(",");
  if(lines.length!==234) throw Error("bad length");
  data=lines.map(line=>{
    const fields=line.split(",");
    if(fields.length!==keys.length || fields.some(x=>!/^[\w.-]*$/.test(x))) throw Error("bad field");
    return Object.fromEntries(keys.map((k,i)=>[k,fields[i]]));
  });
  for(const b of document.querySelectorAll("[data-suite]")) b.onclick=()=>{
    suite=b.dataset.suite;
    for(const btn of document.querySelectorAll("[data-suite]")) btn.setAttribute("aria-pressed",String(btn===b));
    get("search").value="";
    get("filter").value="all";
    update();
  };
  get("stage").onchange=update;
  get("filter").onchange=render;
  get("search").oninput=render;
  update();
}
load().catch(()=>{get("details").textContent="Could not load comparison.csv. Open the hosted page or serve the docs folder over HTTP.";});
