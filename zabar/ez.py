"""Izafat scoring from the word-boundary table stored in the priors."""
from .marks import key


def feats(words, i):
    a = words[i]; b = words[i+1]
    return ('a'+a, 'b'+b, 'e'+a[-1:], 'f'+a[-2:], 'g'+b[:2], 'h'+b[-2:],
            'p'+a+' '+b, 'lp'+(words[i-1] if i else ''), 'rp'+(words[i+2] if i+2 < len(words) else ''),
            'xy'+a[-1:]+b[:1], 'w'+a+' '+b[-2:], 'z'+b+' '+a[-2:])


def prob(terms, idx, g):
    return g['offset']+sum(g['map'].get(key(v), 0.) for v in feats(terms, idx))
