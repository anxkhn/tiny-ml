import re
def spam(s):return bool(re.search(r'\d{5}|FREE|www|\.uk|FreeMsg|ringtone|[Tt]ones|[Mm]obile [Cc]',s)or any(sum(bool(re.search(p,s))for p in g.split('|'))>1 for g in r'\d{3}|[A-Z]{3}|\d/|[Tt]xt|[Oo]2|[Ss]ervice|[Ss]ms|[Cc]hance;\d{4}|[Cc]all;[A-Z]{4}|SMS;!|[Ss]ub;[Mm]obile|[Yy]our|\xa3|[Cc]ontent;\d{3}|[Ww]in;\d\d|[Ss]ex'.split(';')))
