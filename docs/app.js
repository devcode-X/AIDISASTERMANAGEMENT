const $=id=>document.getElementById(id)
const query=$('query'),result=$('result'),run=$('run')
let index=0
$('sample').onclick=()=>{
 query.value=['Earthquake destroyed homes.','Medical supplies and shelter are urgently needed.','We need food and clean water after the flood.'][index++%3]
 result.textContent='Run the classifier for this example.'
}
query.oninput=()=>result.textContent='Ready for a new message.'
try {
 const [model,bytes]=await Promise.all([fetch('./model.json').then(r=>r.json()),fetch('./weights.bin').then(r=>r.arrayBuffer())])
 const weights=new Float32Array(bytes), vocab=new Map(model.words.map((w,i)=>[w,i])), n=model.labels.length
 if(weights.length!==vocab.size*n)throw Error('Missing weights')
 $('stats').textContent=model.labels.map((t,i)=>t.replaceAll('_',' ')+' ('+model.counts[i]+')').join(' · ')
 run.disabled=false
 run.textContent='Classify message →'
 run.onclick=()=>{
  const terms=new Map()
  for(const word of query.value.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu)||[]){
   if(vocab.has(word))terms.set(vocab.get(word),(terms.get(vocab.get(word))||0)+1)
  }
  if(!terms.size){result.textContent='No recognized terms. Try a longer English message.';return}
  const vector=[...terms].map(([i,count])=>[i,(1+Math.log(count))*model.idf[i]])
  const norm=Math.hypot(...vector.map(pair=>pair[1]))
  const scores=model.bias.map((b,j)=>vector.reduce((s,[i,v])=>s+weights[i*n+j]*v/norm,b))
  const tags=model.labels.filter((_,j)=>scores[j]>0)
  result.textContent=tags.length?'':'No topics matched. Review manually.'
  for(const tag of tags){const el=document.createElement('mark');el.textContent=tag.replaceAll('_',' ');result.append(el)}
 }
}catch{result.textContent='Could not load the classifier. Reload to try again.';run.textContent='Unavailable'}
