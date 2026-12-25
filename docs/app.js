const $=id=>document.getElementById(id)
const query=$('query'),result=$('result'),run=$('run'),remote=()=>$('mode').value==='remote'
let revision=0, assets
function add(parent,tag,text,cls=''){
 const node=document.createElement(tag)
 node.textContent=text;node.className=cls;parent.append(node);return node
}
function reset(){
 revision++
 $('topics').replaceChildren()
 result.textContent='Run the classifier to see matching topics.'
 $('length').textContent=query.value.length+' / 1200'
 $('privacy').textContent=remote()?'Sends this text to Render. Do not include names or contact details.':'Runs in this tab. No message is uploaded.'
 run.textContent=remote()?'Send to Render →':'Classify message →'
}
for(const [title,text] of Object.entries({
 Flood:query.value,Earthquake:'Earthquake destroyed homes and damaged roads.',
 Medical:'Medical supplies and shelter are urgently needed.',
 Storm:'A hurricane damaged power lines and blocked the roads.'
})){
 add($('examples'),'button',title,'alt').onclick=()=>{query.value=text;reset()}
}
query.oninput=$('mode').onchange=reset
reset()
function load(){
 if(!assets)assets=Promise.all([fetch('./model.json').then(r=>r.json()),fetch('./weights.bin').then(r=>r.arrayBuffer())])
 .then(([model,bytes])=>{
  const weights=new Float32Array(bytes),vocab=new Map(model.words.map((w,i)=>[w,i]))
  if(weights.length!==vocab.size*model.labels.length)throw Error('Missing classifier weights')
  model.labels.forEach((name,i)=>add($('stats'),'div',name.replaceAll('_',' ')+' · '+model.counts[i]))
  return {model,weights,vocab}
 }).catch(e=>{assets=null;throw e})
 return assets
}
load().catch(()=>{$('stats').textContent='Model files unavailable. Reload to try again.'})
async function local(text){
 const {model,weights,vocab}=await load()
 const words=text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu)||[]
 const terms=new Map()
 for(const w of words)if(vocab.has(w))terms.set(vocab.get(w),(terms.get(vocab.get(w))||0)+1)
 if(!terms.size)throw Error('No recognized words. Try a longer English example.')
 const vector=[...terms].map(([i,count])=>[i,(1+Math.log(count))*model.idf[i]])
 const norm=Math.hypot(...vector.map(pair=>pair[1]))
 const topics=model.labels.map((label,j)=>({label,margin:vector.reduce(
  (s,[i,v])=>s+weights[i*model.labels.length+j]*v/norm,model.bias[j])}))
  .filter(t=>t.margin>0).sort((a,b)=>b.margin-a.margin)
 return {topics,tokens:words.length,recognized:[...terms.values()].reduce((a,b)=>a+b)}
}
async function server(text){
 if(/@|\d{7,}/.test(text))throw Error('Remove contact information first.')
 const response=await fetch('https://devcodex-ai.onrender.com/api/disaster',{
  method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text}),
  credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(130000)})
 const data=await response.json().catch(()=>null)
 if(!response.ok||!data)throw Error(data?.detail||'Server unavailable. Retry or use private mode.')
 return data
}
run.onclick=async()=>{
 const id=revision,text=query.value.trim()
 run.disabled=true;$('topics').replaceChildren()
 result.textContent=remote()?'Analyzing on Render. A sleeping instance may take a minute.':'Classifying on device…'
 if(matchMedia('(max-width:760px)').matches)$('panel').focus()
 try{
  if(text.length<2)throw Error('Enter an English example.')
  const {topics,recognized,tokens}=await (remote()?server:local)(text)
  if(id!==revision)return
  result.textContent=topics.length?(remote()?'Render':'On device')+' · '+topics.length+' matches · '+recognized+' of '+tokens+' words recognized. Bars compare margins above the decision threshold, not probabilities.':'No matching topics. Review manually.'
  for(const t of topics){
   const card=add($('topics'),'article',''),row=add(card,'div','','row')
   add(row,'b',t.label.replaceAll('_',' '))
   const bar=add(row,'meter','')
   bar.max=topics[0].margin||1;bar.value=t.margin
   bar.setAttribute('aria-label','Decision margin '+t.margin.toFixed(2))
   if(t.evidence?.length)add(card,'p','Supporting words · '+t.evidence.join(', '))
  }
 }catch(e){if(id===revision)result.textContent=e.message}
 finally{run.disabled=false}
}
