"""Two-phase PID-Expert schematic with restrained process and I/O symbols.

The left phase constructs the current prediction; the right phase updates the
coverage multiplier, expert weights, and independent PID states after observation.
"""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/pid-framework-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch

OUT=Path(__file__).resolve().parents[1]
STEM='pid_expert_framework'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':9,'mathtext.fontset':'cm','mathtext.default':'it','font.weight':'normal','pdf.fonttype':42})
# Single vector schematic: prediction and update phases share persistent state.
fig=plt.figure(figsize=(245/25.4,176/25.4),facecolor='white')
ax=fig.add_axes([0,0,1,1],xlim=(0,270),ylim=(-20,174)); ax.axis('off')
ax.add_patch(Rectangle((0,-20),111,194,fc='#EAF0F7',ec='none',zorder=0))
ax.add_patch(Rectangle((111,-20),159,194,fc='#F3F4F4',ec='none',zorder=0))
INK='#20292F'; EDGE='#39464D'; labels=[]
PHASE_TITLE_SIZE=14
CONTENT_SIZE=10.6
FORMULA_SIZE=11.6
def txt(x,y,s,size=CONTENT_SIZE,bold=False,ha='center',color=INK):
    t=ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,
        fontweight='bold' if bold else 'normal',linespacing=1.3,zorder=5)
    labels.append(t); return t

def node(x,y,w,h,title,body=None,io=False):
    if io:
        ax.add_patch(Polygon([(x+3,y),(x+w,y),(x+w-3,y+h),(x,y+h)],
            closed=True,fc='white',ec=EDGE,lw=.85,zorder=2))
    else:
        ax.add_patch(Rectangle((x,y),w,h,fc='white',ec=EDGE,lw=.85,zorder=2))
    if body:
        txt(x+w/2,y+h-5.5,title)
        txt(x+w/2,y+6.2,body,FORMULA_SIZE if body.startswith('$') and body.endswith('$') else CONTENT_SIZE)
    else: txt(x+w/2,y+h/2,title)

def arrow(points,dashed=False):
    if len(points)>2:
        ax.plot(*zip(*points[:-1]),color=EDGE,lw=.85,zorder=1,
            linestyle=(0,(4,3)) if dashed else '-')
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
        mutation_scale=8,lw=.85,color=EDGE,shrinkA=0,shrinkB=0,zorder=1))

txt(8,164,'Prediction at round $t$',PHASE_TITLE_SIZE,True,ha='left')
txt(119,164,'Updates after observing $y_t$',PHASE_TITLE_SIZE,True,ha='left')

# Sparse forward prediction chain.
node(25,132,70,22,'Available information',
     'Forecast and score history\nPID states and expert weights',io=True)
node(25,100,70,22,'PID expert library',
     r'Candidate thresholds $q_t^{(m)}$')
node(25,68,70,22,'Threshold aggregation',
     r'$q_t=\sum_m w_t^{(m)}q_t^{(m)}$')
node(25,36,70,22,'Output prediction interval',
     r'$\widehat C_t=[\widehat y_{t\mid t-1}-q_t,\;\widehat y_{t\mid t-1}+q_t]$',
     io=True)
for a,b in [(132,122),(100,90),(68,58)]: arrow([(60,a),(60,b)])

# A separate observation enters only the update phase.
node(192,132,68,22,'Observed response',r'$y_t$',io=True)
node(192,100,68,22,'Evaluate miscoverage',
     r'Aggregate $\mathrm{err}_t$ and expert $\mathrm{err}_t^{(m)}$')
node(192,68,68,22,'Update coverage multiplier',
     r'$\lambda_t=[\lambda_{t-1}+\nu(\mathrm{err}_t-\alpha)]_+$')
node(192,36,68,22,'Compute expert losses',
     r'$\ell_t^{(m)}=\frac{2q_t^{(m)}}{B_q}+\lambda_t\,\mathrm{err}_t^{(m)}$')
node(192,4,68,22,'Update expert weights',
     'Exponential update + fixed share')
for a,b in [(132,122),(100,90),(68,58),(36,26)]: arrow([(226,a),(226,b)])

# The shared threshold information is available when the response arrives.
arrow([(93.5,47),(105,47),(105,111),(192,111)])
ax.plot([95,105],[111,111],color=EDGE,lw=.85,zorder=1)
ax.plot(105,111,'o',color=EDGE,markersize=2.2,zorder=3)
txt(149,116.5,'Prediction and candidate thresholds')
# Experts update their own states independently of the multiplier and weights.
node(120,44,57,25,'Update PID states',
     'Each expert uses its\nown miscoverage')
arrow([(208,100),(208,95),(148.5,95),(148.5,69)])
txt(151,81,r'$\mathrm{err}_t^{(m)}$',FORMULA_SIZE,ha='left')

# A single return path carries both updates to the next prediction round.
node(120,-13,140,12,r'Advance $t\leftarrow t+1$; retain states, weights, and $\lambda_t$')
arrow([(226,4),(226,-1)])
arrow([(148.5,44),(148.5,-1)])
txt(151,22,'Updated\nPID states',ha='left')
arrow([(120,-7),(12,-7),(12,143),(26.5,143)],dashed=True)
txt(64,-2,'Repeat for the next observation')

fig.canvas.draw(); renderer=fig.canvas.get_renderer()
for t in labels:
    b=t.get_window_extent(renderer)
    assert fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1),t.get_text()
fig.savefig(OUT/f'{STEM}.pdf',metadata={'Title':'PID-Expert prediction and update workflow',
    'Creator':None,'Producer':None,'Author':None,'CreationDate':None})
plt.close(fig)
print('Generated',STEM)
