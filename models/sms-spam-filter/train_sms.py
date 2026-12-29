import re
from pathlib import Path
import numpy as np
from data import sms

# Binary votes for strong cues, pairs of weaker cues. Greedy set cover
# penalizes false positives and charges for the actual regex length.
x,_,y,_ = sms()
patterns = r'''\d{5}|\xa3|\d{4}|\d{3}|\d\d|\d+p|\d[Pp]|\d/|\d:|\d%|\d!|\d[A-Z]|[A-Z]{4}|[A-Z]{5}|[A-Z]{6}|[A-Z]{7}|[A-Z]{8}|[A-Z]{3}|[A-Z]{2} |!|:|\*|@|/|\+|\$|#|%|&|\?|\.com|www|http|\.uk|wap|FREE|STOP|WIN|NOW|SMS|TXT|CALL|URGENT|YES|REPLY|[Ff]ree|[Rr]eply|[Cc]all|[Tt]ext|[Tt]xt|[Ww]in|[Ss]top|[Mm]obile|[Pp]rize|[Cc]ash|[Tt]one|[Ss]ervice|[Cc]ustomer|[Cc]lub|[Cc]hat|[Ss]ex|[Ss]end|[Oo]ffer|[Uu]rgent|[Vv]ideo|[Gg]ame|[Nn]ow|[Yy]our|[Aa]ward|[Cc]laim|[Gg]et|[Ss]ub|[Cc]redit|[Ss]ms|[Nn]ew|[Ww]on|[Cc]hance|[Oo]range|[Rr]ing|[Pp]oly|[Ss]pecial|[Ww]eek|[Pp]hone|[Aa]lert|[Jj]oin|[Hh]ot|[Pp]lease|[Ff]or|[Ll]td|[Mm]sg|[Cc]ontact|[Cc]ost|[Cc]ode|[Pp]er|[Tt]erms|[Ll]andline|[Tt]oday|[Mm]in|[Pp]ounds|[Rr]ate|[Mm]ember|[Oo]2|[Ee]nd|[Mm]essage|[Uu]pdate|[Nn]okia|[Vv]oucher'''.split('|')
patterns += r'ringtone|[Tt]ones|[Cc]ontent|[Dd]ownload|\.co\.uk|FreeMsg|[Aa]dult|[Ss]ingles|[Mm]obile [Cc]|[Ss]exy|[Rr]eply [A-Z]|[Tt]ext [A-Z]|[Tt]xt [A-Z]|[Cc]all 0|[Ss]top [A-Z]|[Ff]ree [Pp]hone'.split('|')
hits = np.array([[bool(r.search(s)) for s in x] for r in map(re.compile,patterns)])
weights = np.where(y,1.,-2.5)
strong,groups = [],[]


def source():
    rules = ';'.join('|'.join(group) for group in groups)
    return f"import re\ndef spam(s):return bool(re.search(r'{'|'.join(strong)}',s)or any(sum(bool(re.search(p,s))for p in g.split('|'))>1 for g in r'{rules}'.split(';')))\n"


covered = np.zeros(len(x),bool)
weak = []
for mode in ['strong','pair','weak','extra']+['pair','weak']*6:
    while True:
        w = weights*~covered
        if mode=='pair':
            gains = (hits*w)@hits.T
            np.fill_diagonal(gains,0)
            i,j = np.unravel_index(gains.argmax(),gains.shape)
            weak = [patterns[i],patterns[j]]
            if gains[i,j]<2 or len(source())+sum(map(len,weak))+2>511:
                break
            groups.append(weak)
            covered |= hits[i]&hits[j]
            one = hits[i]|hits[j]
            break
        gains = (hits*(w*one if mode=='weak' else w)).sum(1)
        for i,p in enumerate(patterns):
            if p in weak+strong or len(source())+len(p)+1>511 or (mode=='strong' and p in [r'\d{4}',r'\d{3}']):
                gains[i]=0
        i = (gains/np.sqrt(list(map(len,patterns)))).argmax()
        if gains[i] < (8 if mode=='strong' else 1.5):
            break
        if mode!='weak':
            strong.append(patterns[i])
            covered |= hits[i]
        else:
            weak.append(patterns[i])
            covered |= one&hits[i]
            one |= hits[i]
print(source(),len(source()),'train FN/FP',sum(y&~covered),sum(~np.array(y)&covered))
Path(__file__).with_name('sms_spam_tiny.py').write_text(source())
