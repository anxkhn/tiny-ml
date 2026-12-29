import re
def lang(s):
 s=''.join(c if c.isascii()else chr(65+ord(c)%26)for c in s.lower())
 return max(range(10),key=lambda i:sum(min(2,s.count(g))for g in re.findall('..','thf why edbyg eafogho wawnt bulyshclascurphexptm|iJ yo JnueJ l Day HoadRnn mRosaHieZscudorDunrRRs|TodoXTm ouo aXZ ei onh qumadLe clhgtemRrfa ZpeAn|Q ourZt tZquZele QZ u ZsieP nsmZeu c FZtuiZpauts|eihrzuausch ehunwuieufwehlsthtimfSbeiq uZotzheah|ttY o zi Ylli uodizzccaloBnngiglcotQscnz uBlazne|eeaaijoo voegeuiop zvaj weieux hjkdox t jnzip ou|Ur Ui v Mrt ocskavttm VrfMomVnadh igvUpVr V mVkt|czw owrz znizyi V dz wwyzey ieejaKa szycodz Jwo |T Tnyak i dTir ysTlelTnTndTrbitTedu yeveNtekn aN'.split('|')[i])))
