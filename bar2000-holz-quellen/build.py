import math,sys
sys.path.insert(0,'/tmp/claude-0/s/739921292552/scratchpad/bar')
from gen_flowers import kasten
t=open('/tmp/claude-0/s/739921292552/scratchpad/bar/v2/template.html').read()
# Giebel
g=['<svg class="giebel" viewBox="0 0 400 118" aria-hidden="true">',
   '<defs><clipPath id="gf"><path d="M200 16L24 112H376Z"/></clipPath></defs>',
   '<path d="M200 16L24 112H376Z" fill="#6b3f1f"/>',
   '<g clip-path="url(#gf)">']
x=24
while x<380:
    g.append(f'<rect x="{x+12.5:.1f}" y="0" width="1.5" height="118" fill="#3a2111"/>'); x+=14
g.append('</g>')
# Zierkante (Halbkreise) unter dem Ortbrett
for side in (-1,1):
    x0,y0=200,16; x1,y1=200+side*176,112
    L=math.hypot(x1-x0,y1-y0); n=int(L/8)
    for i in range(1,n):
        f=i/n; px=x0+(x1-x0)*f; py=y0+(y1-y0)*f
        g.append(f'<circle cx="{px:.1f}" cy="{py+1.5:.1f}" r="2.8" fill="#3a2111"/>')
# Ortbretter
g.append('<path d="M200 0L-4 112H14L200 13L386 112H404Z" fill="#3a2111"/>')
g.append('<path d="M200 0L-4 112H2L200 5Z" fill="#55311a"/>')
# Lüftungs-Edelweiß
g.append('<use href="#edel" transform="translate(200 72) scale(.85)" fill="#efdfbf"/>')
g.append('<rect x="18" y="108" width="364" height="10" fill="#3a2111"/>')
g.append('</svg>')
route="https://www.google.com/maps/dir/?api=1&amp;destination=Bar+2000+Caf%C3%A9%2C+Str.+Dursan+16D%2C+39047+St.+Christina+in+Gr%C3%B6den"
t=t.replace('{{GIEBEL}}',''.join(g)).replace('{{KASTEN1}}',kasten(3)).replace('{{KASTEN2}}',kasten(8)).replace('{{ROUTE}}',route)
assert '{{' not in t
open('/home/user/Test/bar2000-holz/index.html','w').write(t)
