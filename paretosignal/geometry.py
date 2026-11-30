"""Special-case implicit CIRCLE recovery for synthetic-geometry diagnostics.

NOT generic implicit symbolic regression, and cannot prove universal model selection.
"""
import numpy as np


def fit_circle(x,y):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<6:
        raise ValueError('Need at least 6 x/y point pairs')
    # Algebraic least-squares: x²+y² + A x+B y+C=0.
    A=np.column_stack([x,y,np.ones(len(x))])
    rhs=-(x*x+y*y)
    a,b,c=np.linalg.lstsq(A,rhs,rcond=None)[0]
    cx,cy=-a/2,-b/2
    r2=cx*cx+cy*cy-c
    if r2<=0:raise ValueError('Degenerate or noncircular data')
    r=float(np.sqrt(r2)); residual=np.hypot(x-cx,y-cy)-r
    return {'center_x':float(cx),'center_y':float(cy),'radius':r,
       'radial_rmse':float(np.sqrt(np.mean(residual**2))),
       'radial_mae':float(np.mean(np.abs(residual))),
       'max_abs_radial_error':float(np.max(np.abs(residual))),
       'equation':f'(x - ({cx:.6g}))² + (y - ({cy:.6g}))² = {r*r:.6g}',
       'model':'algebraic least-squares circle fit (assumed circle)',
       'complexity':'O(n) to construct and solve a 3-parameter normal/least-squares system (fixed 3 features)',
       'limitation':'This fits a known circle family. It is not universal implicit model discovery.'}
