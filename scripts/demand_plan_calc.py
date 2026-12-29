"""Пробные расчёты для презентации по видео WNs48pxe2po. Вне доверенного ядра.

A. Как ошибка входных данных меняет выбор металла по порогам
   (плотность <= 5 г/см3, плавление >= 900 K, без радиоактивных).
   Столбцы: число измерений, сдвиг, случайная ошибка, доля верных списков, ошибок в списке.
B. Сколько двухэлементных формул остаётся после проверки зарядов и теряются ли известные.

Запуск из корня: PYTHONPATH=. python scripts/demand_plan_calc.py
"""
import json,re,random
from math import gcd
from collections import Counter
from delta_science.atoms import elements
from delta_science.bonds import is_metal,classify_pair
E=elements()
# A: выбор материала
P=[(e.symbol,float(e.density),float(e.melting_point)) for e in E.values() if e.standard_state=='Solid' and e.density and e.melting_point and is_metal(e.symbol) and e.z<=83 and e.z not in(43,61)]
sel=lambda r:frozenset(s for s,d,m in r if d<=5 and m>=900)
base=sel(P)
metals=[e for e in E.values() if is_metal(e.symbol)]
solid=[e for e in metals if e.standard_state=='Solid']
light=[p for p in P if p[1]<=5]
print('A',len(E),'метал',len(metals),'тв',len(solid),'с данными',len(P),'лёгкие',len(light),'итог',sorted(base))
random.seed(20261229);T=2000
for n,b in((1, 0), (25, 0), (25, .1), (25, -.1)):
  for s in(0,.01,.02,.05,.1,.2,.3):
    ok=err=0
    for _ in range(T):
      sc=s/n**.5
      r=sel([(q,d*(1+b)*(1+random.gauss(0,sc)),m*(1+b)*(1+random.gauss(0,sc))) for q,d,m in P])
      ok+=r==base; err+=len(r^base)
    print(n,b,s,round(ok/T,3),round(err/T,2))
# B: порождение
ox={e.symbol:[int(x) for x in re.findall(r'[+-]?\d+',e.oxidation_states) if int(x)] for e in E.values()}
sy=[e.symbol for e in E.values()];en={e.symbol:e.electronegativity for e in E.values()}
R=[(x,y) for x in range(1,7) for y in range(1,7) if gcd(x,y)==1]
tot=len(sy)*(len(sy)-1)//2*len(R)
c1=0;out={}
for i,a in enumerate(sy):
  for b in sy[i+1:]:
    if en[a] is None or en[b] is None or not ox[a] or not ox[b]: continue
    c1+=len(R)
    if en[a]==en[b]: continue
    p,n=(a,b) if en[a]<en[b] else (b,a)
    for x,y in R:
      if any(u>0 and v<0 and x*u+y*v==0 for u in ox[p] for v in ox[n]): out[(p,x,n,y)]=classify_pair(p,n)[0]
z={e.symbol:e.z for e in E.values()}
st={k:v for k,v in out.items() if all(z[q]<=83 and z[q] not in(43,61) for q in(k[0],k[2]))}
print('B всего',tot,'есть данные',c1,'заряд',len(out),'без радиоакт',len(st),Counter(st.values()))
known=set();miss=[]
cs=json.load(open('data/compound-seed.json'))['targets'];lst=[c['formula'] for c in cs]
for f in lst:
  t=re.findall(r'([A-Z][a-z]?)(\d*)',f)
  if len({q for q,_ in t})!=2 or len(t)!=2 or '(' in f: continue
  (a,x),(b,y)=[(q,int(k or 1)) for q,k in t]; g=gcd(x,y)
  k1,k2=(a,x//g,b,y//g),(b,y//g,a,x//g)
  known.add(f)
  if k1 not in out and k2 not in out: miss.append(f)
print('бинарных в базе',len(known),'потеряны',miss)
kk=set()
for f in known:
  (a,x),(b,y)=[(q,int(k or 1)) for q,k in re.findall(r'([A-Z][a-z]?)(\d*)',f)];g=gcd(x,y);kk|={(a,x//g,b,y//g),(b,y//g,a,x//g)}
print('вне базы',sum(k not in kk for k in st)); 
