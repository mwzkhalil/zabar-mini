"""Recalculate dense and naturally occurring scores. Blanks in editorial text are never negatives."""
from pathlib import Path
from collections import Counter
import json, time,sys,platform
from rapidfuzz.distance import Levenshtein
from zabar.marks import *
from zabar.model import Zabar,render
from data import read

def aligned(text):
    # Keep the mark-stripped string for copy scoring, even for stray marks on spaces or punctuation.
    core,diacs=parse(text)
    if not any(c in TARGET for c in core):return core,diacs
    return bare(core),[marks for c,marks in zip(core,diacs) if c not in TARGET]
def counts(ref,out):
    s,m=aligned(ref);p,b=aligned(out)
    c=Counter(lines=1,base_exact=int(s==p),base_chars=len(s),base_edits=Levenshtein.distance(s,p),raw_chars=len(ref),raw_edits=Levenshtein.distance(ref,out))
    if s==p:proj=b
    else:
        proj=[None]*len(s)
        for op,a1,a2,b1,b2 in Levenshtein.opcodes(s,p):
            if op=='equal':proj[a1:a2]=b[b1:b2]
    yes=True;word=False
    for i,ch in enumerate(s):
        if not ur(ch):
            if word:c.update(words=1,word_correct=int(yes))
            word=False;yes=True
            continue
        g=''.join(sorted(m[i]));h=''.join(sorted(proj[i])) if proj[i]!=None else None
        ok=g==h
        word=True;yes=yes and ok
        c['letter']+=1;c['exact']+=ok
        if g:c['marked']+=1;c['m_correct']+=ok
        if h:c['added']+=1;c['a_correct']+=ok
        for v in VOW+SH+'ْ':
            if v in g:
                c[v]+=1;c[v+'+']+=int(bool(h and v in h))
                if v in VOW:
                    c['vowel']+=1;c['v_correct']+=int(bool(h and v in h))
        r=next((x for x in g if x in CORE),'')
        a=next((x for x in (h or '') if x in CORE),'')
        c['core_exact']+=int(h is not None and r==a)
    if word:c.update(words=1,word_correct=int(yes))
    return c

def rates(c,sparse=False):
    def pct(key,total):
        return round(c[key]*100/c[total],4) if c[total] else None
    d=dict(items=c['lines'],base_exact=c['base_exact'],source_copy_pct=pct('base_exact','lines'),base_cer_pct=pct('base_edits','base_chars'),supplied_vowels=c['vowel'],short_vowel_recovery_pct=pct('v_correct','vowel'),by_mark={v:[c[v+'+'],c[v],pct(v+'+',v)] for v in VOW+SH+'ْ'})
    if not sparse:d.update(letters=c['letter'],letter_accuracy_pct=pct('exact','letter'),der_pct=round(100-pct('exact','letter'),4),core_accuracy_pct=pct('core_exact','letter'),marked_positions=c['marked'],marked_accuracy_pct=pct('m_correct','marked'),marks_predicted=c['added'],mark_precision_pct=pct('a_correct','added'),words=c['words'],word_accuracy_pct=pct('word_correct','words'),raw_cer_pct=pct('raw_edits','raw_chars'))
    return d

def score_lines(refs,outputs,partial=False):
    if len(refs)!=len(outputs):raise ValueError('Different populations')
    c=Counter()
    for x,y in zip(refs,outputs):c.update(counts(x,y))
    return rates(c,partial)
def multi(net,text):
    zz=net.logits(text)
    return {mode:render(text,['']*len(text),zz,None if mode=='neural' else net.priors,'full' if mode=='neural' else mode) for mode in ('neural','soft','full','prose','reading','careful','vowels')}
def evaluate(net,out):
    results={}
    for spl in ('test','realtest'):
        rows=read(spl)
        group={name:Counter() for name in ('neural','soft','full','prose','reading','careful','vowels','no_marks')}
        for x in rows:
            s=bare(x)
            for k,v in dict(**multi(net,s),no_marks=s).items():group[k].update(counts(x,v))
        results[spl]={k:rates(c,spl=='realtest') for k,c in group.items()}
        for name,val in results[spl].items():print(spl,name,*(val.get(k) for k in ('letter_accuracy_pct','marked_accuracy_pct','short_vowel_recovery_pct','mark_precision_pct','word_accuracy_pct')),flush=True)
    result_path=Path(out)
    result_path.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    evaluate(Zabar(sys.argv[1],threads=2),sys.argv[2])
