"""Draw the icon: python tools/icon.py SVG_FOLDER PNG_FOLDER (PNGs come out four times too large, to shrink)."""
import math,sys,os
os.environ["QT_QPA_PLATFORM"]="offscreen"
# The app's own first drawing, x = sin 3t, y = sin 4t, on its white page, being drawn by a green pen.
def curve(cx,cy,r,a,b,stop,n=240):
    # Smooth cubic segments from the exact tangents.
    f=lambda t:(cx+r*math.sin(a*t),cy+r*math.sin(b*t)); g=lambda t:(r*a*math.cos(a*t),r*b*math.cos(b*t))
    N=48; h=stop/N; o="M%.1f %.1f"%f(0)
    for i in range(N):
        t,u=i*h,(i+1)*h; p,q=f(t),f(u); d,e=g(t),g(u)
        o+="C%.1f %.1f %.1f %.1f %.1f %.1f"%(p[0]+d[0]*h/3,p[1]+d[1]*h/3,q[0]-e[0]*h/3,q[1]-e[1]*h/3,*q)
    return o
def logo(a,b,w,small):
    page=(74,62,280,388) if not small else (56,48,300,416)
    x,y,pw,ph=page; cx,cy=x+pw/2,y+ph/2; r=pw*(0.40 if not small else 0.36)
    full=curve(cx,cy,r,a,b,2*math.pi)
    # where the pen is: lower right part of the curve
    best=max((math.sin(a*t)+math.sin(b*t),t) for t in [i*2*math.pi/2000 for i in range(2000)])[1]
    px,py=cx+r*math.sin(a*best),cy+r*math.sin(b*best)
    s=1.04 if not small else 1.45
    pen=f'''<g transform="translate({px:.1f} {py:.1f}) rotate(40) scale({s})">
    <path d="M0 0 L-17 -46 H17 Z" fill="#F8FAFC" stroke="#0F172A" stroke-width="7" stroke-linejoin="round"/>
    <path d="M0 0 L-6.5 -17.500 H6.5 Z" fill="#0F172A"/>
    <rect x="-23" y="-196" width="46" height="150" rx="9" fill="#22C55E" stroke="#0F172A" stroke-width="7"/>
    <rect x="-23" y="-88" width="46" height="13" fill="#15803D"/>
  </g>'''
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <title>Plottter</title>
  <rect x="16" y="16" width="480" height="480" rx="108" fill="#0F172A"/>
  <rect x="17.500" y="17.500" width="477" height="477" rx="106.500" fill="none" stroke="#475569" stroke-width="3"/>
  <rect x="{x}" y="{y}" width="{pw}" height="{ph}" rx="8" fill="#FFFFFF"/>
  <path d="{full}Z" fill="none" stroke="#0F172A" stroke-width="{w}" stroke-linejoin="round"/>
  {pen}
</svg>
'''
out=sys.argv[1]
open(out+"/plottter.svg","w").write(logo(3,4,8,False)); open(out+"/plottter-small.svg","w").write(logo(2,3,26,True))
from PyQt6.QtGui import QGuiApplication,QImage,QPainter
from PyQt6.QtSvg import QSvgRenderer
app=QGuiApplication([])
for n in (16,24,32,48,64,128,256,512):
    im=QImage(n*4,n*4,QImage.Format.Format_ARGB32); im.fill(0); p=QPainter(im); p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(out+("/plottter-small.svg" if n<=48 else "/plottter.svg")).render(p); p.end(); im.save(f"{sys.argv[2]}/{n}@4.png")
