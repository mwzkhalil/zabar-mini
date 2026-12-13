const M=/*MODEL*/;
const S=new Set(M.ur), P=M.prior, PAIRS=new Set(P.pairs);
const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const mod=new WebAssembly.Instance(new WebAssembly.Module(decode(M.wasm)),{env:{exp:Math.exp}}).exports;
const data=decode(M.w);
new Uint8Array(mod.memory.buffer,mod.wptr(),data.length).set(data);
const src=new Int32Array(mod.memory.buffer,mod.iptr(),1136*3),scores=new Float32Array(mod.memory.buffer,mod.optr(),1136*16);
function key(s){let h=2166136261;for(const c of s)h=Math.imul(h^(M.map[c]||c).charCodeAt(0),16777619);return String(h>>>0)}
function izafat(w,i){
  let a=w[i],b=w[i+1];
  if(a.length<2)return false;
  if(PAIRS.has(key(a+' '+b)))return true;
  if(!P.ez)return false;
  let f=['a'+a,'b'+b,'e'+a.slice(-1),'f'+a.slice(-2),'g'+b.slice(0,2),'h'+b.slice(-2),'p'+a+' '+b,'lp'+(w[i-1]||''),'rp'+(w[i+2]||''),'xy'+a.slice(-1)+b.slice(0,1),'w'+a+' '+b.slice(-2),'z'+b+' '+a.slice(-2)];
  let v=P.ez.offset;for(let t of f)v+=P.ez.map[key(t)]||0;
  return v>=0;
}
function best(x,i,n){let a=i;for(let q=i+1;q<i+n;q++)if(x[q]>x[a])a=q;return a}
function tag(str,mode,progress){
  const s=[],m=[],w=[],spans=[],read=(mode==='reading'||mode==='vowels');
  for(const c of str){
    if(M.target.includes(c)&&s.length&&S.has(s[s.length-1]))m[m.length-1]+=c;
    else{s.push(c);m.push('')}
  }
  const len=s.length, f=new Int32Array(len*3),y=new Float32Array(len*16);
  let last=-1;
  for(let i=0;i<len;i++){
    const c=s[i],v=S.has(c)?M.chars[M.map[c]||c]||5:M.stops.includes(c)?1:/\s/u.test(c)?2:/\p{Nd}/u.test(c)?3:4;
    f[3*i]=v;if(v<5)last=i;
    f[i*3+1]=Math.min(i-last,7)
  }
  last=len;for(let i=len-1;i>=0;i--){if(f[i*3]<5)last=i;f[i*3+2]=Math.min(last-i,7)}
  for(let i=0;i<len;){
    if(f[3*i]<5){i++;continue}
    let j=i+1;while(j<len&&f[j*3]>=5)j++;
    spans.push([i,j]);w.push(s.slice(i,j).map(c=>M.map[c]||c).join(''));i=j;
  }
  for(let i=0;i<len;i+=1024){
    let a=Math.max(i-56,0),j=Math.min(len,i+1024),b=Math.min(len,j+56);
    src.set(f.subarray(a*3,b*3));
    if(mod.forward(b-a,M.vocab)*4!==data.length)throw Error('Model dimensions do not match.');
    y.set(scores.subarray((i-a)*16,(j-a)*16),i*16);
    if(len>1500)progress(j/len)
  }
  for(let wi=0;wi<spans.length;wi++){
    let [i,j]=spans[wi],word=s.slice(i,j).join(''),k=key(word),d=P.dense[k];
    if(mode==='prose'){
      for(let u=i;u<j;u++){
        let p=16*u,avg=(y[p+12]+y[p+13]+y[p+14]+y[p+15])/4;
        for(let k=1;k<=3;k++){
          let add=Math.max(-3,Math.min(3,y[p+11+k]-avg));y[p+k]+=add;y[p+k+5]+=add;
        }
      }
      continue
    }
    if(mode==='soft'&&d&&d[0].length===j-i)for(let u=0;u<j-i;u++)y[16*(i+u)+d[0][u]]+=d[1]<5?1.6:2.3;
    if(mode!=='soft'){
      for(let [pattern,wt] of P.empirical[k]||[]){
        if(pattern.length===j-i)for(let u=0;u<j-i;u++)y[16*(i+u)+pattern[u]]+=wt*(read?4:10)
      }
      let patterns=P.candidates[k],score=-Infinity,winner;
      if(patterns&&patterns[0].length===j-i){
        for(let pat of patterns){
          let total=0;for(let u=0;u<j-i;u++)total+=y[16*(i+u)+pat[u]];
          if(total>score){winner=pat;score=total}
        }
        for(let u=0;u<j-i;u++)y[16*(i+u)+winner[u]]+=5;
      }
    }
    if(!read)continue;
    let ez=spans[wi+1]&&spans[wi+1][0]===j+1&&s[j]===' '&&izafat(w,wi);
    for(let [u,b,n,r] of P.sparse[k]||[]){
      if(i+u>=j||(u===j-i-1&&b===2&&!ez))continue;
      let a=r>=.48?3.5:r>=.14?2.1:.8,p=16*(i+u);
      if(b<=3&&best(y,p+12,3)-p-11===b)a+=.55;
      let bestv=best(y,p+1,3);
      if(b===5&&y[bestv]>y[p]&&y[bestv]>y[p+4])y[bestv+5]=Math.max(y[bestv+5],y[bestv]+a-1.8);
      y[p+b]+=a;
    }
    const pattern=P.words[word];
    if(pattern)for(let u=0;u<pattern.length;u++)if(!ez||u<pattern.length-1)y[16*(i+u)+pattern[u]]=y[best(y,16*(i+u),12)]+8;
    let end=16*(j-1);
    if(ez&&!'یئےہواں'.includes(s[j-1]))y[end+2]=y[best(y,end,12)]+5;
    else if(word.length>1&&!('اآیہوےں'.includes(s[j-1]))){y[end+2]-=10;y[end+1]-=3;y[end+3]-=3}
  }
  const out=[],limit={soft:0,full:0,reading:.54,careful:.90,vowels:.55,prose:0}[mode];
  let count=0;
  for(let i=0;i<len;i++){
    const c=s[i];out.push(c);
    if(m[i]){out.push(m[i]);continue}
    if(!S.has(c))continue;
    let p=i*16,h=best(y,p,12),v=M.table[h-p];if(!v)continue;
    let total=0;for(let q=0;q<12;q++)total+=Math.exp(y[p+q]-y[h]);
    if(1/total<limit)continue;
    if(read){
      if(v==='ْ'&&(!S.has(s[i+1])||'ویاےںھ'.includes(c)))continue;
      if('آںےھؤئ'.includes(c)&&'َُِْ'.includes(v))continue;
      if(c==='ا'&&S.has(s[i-1])&&M.vow.includes(v))continue;
      if('یےوا'.includes(c)&&M.vow.includes(v)&&i+1<s.length&&!S.has(s[i+1]))continue;
      if(mode==='vowels')v=[...v].filter(a=>M.vow.includes(a)).join('');
    }
    out.push(v);count+=v.length;
  }
  const text=out.join(''),remove=t=>[...t].filter(c=>!M.target.includes(c)).join('');
  if(remove(str)!==remove(text))throw Error('Input preservation check failed.');
  return {text,count}
}
function documentTag(s,mode){
  let pieces=s.split(/((?<=[۔؟!])\s+|[\r\n]\s*)/u),done=0,count=0,prev=-1;
  let result=pieces.map((t,i)=>{
    let progress=r=>{let p=Math.round(97*(done+r*t.length)/Math.max(1,s.length));if(p>prev){postMessage({progress:p});prev=p}};
    const v=(i%2||!t)?{text:t,count:0}:tag(t,mode,progress);
    progress(1);done+=t.length;count+=v.count;
    return v.text
  });
  return {text:result.join(''),count}
}
onmessage=e=>{try{postMessage(documentTag(e.data.text,e.data.mode))}catch(err){postMessage({error:String(err)})}};
