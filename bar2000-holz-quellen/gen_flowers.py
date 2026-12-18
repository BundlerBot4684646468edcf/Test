# erzeugt das SVG für einen Blumenkasten (Petunien), deterministisch
import random, math
def kasten(seed, w=240):
    r=random.Random(seed)
    out=[]
    # Blätter
    for i in range(70):
        x=r.uniform(6,w-6); y=r.uniform(10,34)
        a=r.uniform(-60,60); rx=r.uniform(4,7); ry=rx*0.5
        g=r.choice(['#3f6b2e','#4f7d36','#365f28','#5c8a3c'])
        out.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{g}" transform="rotate({a:.0f} {x:.1f} {y:.1f})"/>')
    # hängende Ranken über die Kastenkante
    for i in range(14):
        x=r.uniform(10,w-10); L=r.uniform(10,26)
        out.append(f'<path d="M{x:.1f} 36q{r.uniform(-4,4):.1f} {L/2:.1f} {r.uniform(-6,6):.1f} {L:.1f}" stroke="#3f6b2e" stroke-width="2.2" fill="none" stroke-linecap="round"/>')
    farben=['#d6336c','#e64980','#c2255c','#f7f1e8','#f7f1e8','#9c36b5','#e8590c','#d6336c']
    def bluete(x,y,s):
        c=r.choice(farben)
        dark={'#f7f1e8':'#e3c766'}.get(c,'#5c0f2e' if c!='#e8590c' else '#7a2e06')
        petals=''.join(f'<circle cx="{x+math.cos(k*1.2566+0.3)*s*0.55:.1f}" cy="{y+math.sin(k*1.2566+0.3)*s*0.55:.1f}" r="{s*0.55:.1f}"/>' for k in range(5))
        return f'<g fill="{c}">{petals}</g><circle cx="{x:.1f}" cy="{y:.1f}" r="{s*0.22:.1f}" fill="{dark}"/>'
    for i in range(46):
        out.append(bluete(r.uniform(6,w-6), r.uniform(6,32), r.uniform(4.2,6.4)))
    for i in range(12):
        out.append(bluete(r.uniform(10,w-10), r.uniform(44,62), r.uniform(3.6,5.2)))
    # Kasten
    out.append(f'<rect x="2" y="34" width="{w-4}" height="14" fill="#5a3519"/>')
    out.append(f'<rect x="2" y="34" width="{w-4}" height="2.5" fill="#744824"/>')
    out.append(f'<rect x="2" y="45.5" width="{w-4}" height="2.5" fill="#3e2310"/>')
    # Blüten die vor der Kante hängen zuletzt
    for i in range(10):
        out.append(bluete(r.uniform(10,w-10), r.uniform(38,58), r.uniform(3.8,5.4)))
    return f'<svg class="kasten" viewBox="0 0 {w} 66" aria-hidden="true">'+''.join(out)+'</svg>'
if __name__=='__main__':
    import sys; print(kasten(int(sys.argv[1])))
