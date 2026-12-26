"""Paired resampling, Wald contrasts and ranking procedures."""
from __future__ import annotations

import numpy as np
from scipy import stats

from ..evaluation_v3.inference.hac_wald import newey_west_covariance


def mc(draws: np.ndarray, observed: float) -> float:
    """Finite replication upper-tail probability with inclusive ties."""
    return (1 + np.count_nonzero(draws >= observed)) / (len(draws) + 1)


def block_starts(n: int, b: int, draws: int, seed: int) -> np.ndarray:
    """Common circular blocks. Wrapping gives equal expected date weights."""
    if not 1 <= b <= n:
        raise ValueError("Invalid block length")
    return np.random.default_rng(seed).integers(n, size=(draws, (n+b-1)//b))


def block_means(x: np.ndarray, b: int, starts: np.ndarray) -> np.ndarray:
    """Compute exact bootstrap means using prefix sums, without B by T by K arrays."""
    n = len(x)
    prefix = np.vstack([np.zeros(x.shape[1]), np.concatenate([x, x[:b]]).cumsum(0)])
    tail = n-(starts.shape[1]-1)*b
    result = np.empty((len(starts), x.shape[1]))
    for i in range(0, len(starts), 256):
        s = starts[i:i+256]
        ends = s + np.r_[np.full(s.shape[1]-1, b), tail]
        result[i:i+len(s)] = (prefix[ends]-prefix[s]).sum(1)/n
    return result


def stationary_indices(n: int, b: int, draws: int, seed: int) -> np.ndarray:
    """Geometric restart stationary bootstrap with circular continuation."""
    rng = np.random.default_rng(seed)
    candidate = rng.integers(n, size=(draws,n), dtype=np.int32)
    breaks = rng.random((draws,n)) < 1/b
    breaks[:,0] = True
    times = np.arange(n, dtype=np.int32)
    last = np.maximum.accumulate(np.where(breaks,times,0),axis=1)
    return (np.take_along_axis(candidate,last,axis=1)+times-last)%n


def multiplier_batches(n: int, width: int, draws: int, seed: int):
    """Generate Gaussian sequence with covariance max(1-|lag|/width,0)."""
    rng = np.random.default_rng(seed)
    for j in range(0,draws,256):
        z = rng.normal(size=(min(draws-j,256), n+width-1))
        pref = np.pad(z.cumsum(axis=1),((0,0),(1,0)))
        yield (pref[:,width:]-pref[:,:-width])/np.sqrt(width)


def difference(n: int) -> np.ndarray:
    """Adjacent contrasts, each earlier element minus the next."""
    return -np.diff(np.eye(n),axis=0)


def interaction(n: int) -> np.ndarray:
    """Low and High slopes versus their 1D counterparts, with free intercepts."""
    r = np.zeros((2*(n-1),3*n))
    for j in range(2*(n-1)):
        c = 1+j%2
        r[j,c] = -1
        r[j,3*(1+j//2)+c] = 1
    return r


def regression(y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """OLS and per-date influence contributions, ordered by response then regressor."""
    v = np.linalg.solve(z.T@z/len(z),z.T).T
    beta = v.T@y/len(z)
    influence = ((y-z@beta)[:,:,None]*v[:,None,:]).reshape(len(z),-1)
    return beta.T.ravel(),influence


def wald(theta: np.ndarray, score: np.ndarray, lag: int, tol: float,
         draws: np.ndarray | None = None) -> dict:
    """Use full-rank covariance only. Optional draws are centred mean deviations."""
    v = newey_west_covariance(score,lag)/len(score)
    eig, rot = np.linalg.eigh(v)
    top = eig[-1]
    rank = int(np.count_nonzero(eig > max(top*tol,0)))
    ok = rank == len(eig) and top > 0
    out = dict(rank=rank,df=len(eig),min_eigenvalue=eig[0],
               condition_number=top/eig[0] if eig[0]>0 else np.inf,
               status="ok" if ok else "singular",stat=np.nan,p=np.nan)
    if ok:
        whitening = rot/np.sqrt(eig)
        obs = np.sum((theta@whitening)**2)
        out.update(stat=obs,p=stats.chi2.sf(obs,len(eig)))
        if draws is not None:
            out.update(bootstrap_p=mc(np.sum((draws@whitening)**2,axis=1),obs), valid_draws=len(draws))
    return out


def dm(d: np.ndarray,h: int,bartlett: bool) -> dict:
    """One-sided loss-based DM–HLN applied to a date-indexed differential."""
    n = len(d)
    u = d-d.mean()
    gamma = np.array([u[j:]@u[:n-j]/n for j in range(h)])
    weights = 1-np.arange(1,h)/h if bartlett else np.ones(h-1)
    v = gamma[0]+2*weights@gamma[1:]
    if v<=0:
        return dict(p=np.nan,stat=np.nan,status="non_positive_variance")
    stat = np.sqrt(n/v)*d.mean()*np.sqrt((n+1-2*h+h*(h-1)/n)/n)
    return dict(p=stats.t.sf(stat,n-1),stat=stat,status="ok")


def ratio(delta: np.ndarray,se: np.ndarray) -> np.ndarray:
    """Exactly redundant contrasts contribute zero to the maximum."""
    inactive=se<=0
    if np.any(inactive & (np.abs(delta)>1e-14)):
        raise ValueError("Nonzero constant loss contrast")
    return np.divide(delta,se,out=np.zeros_like(delta),where=~inactive)


def mcs(loss: np.ndarray, boot: np.ndarray, kind: str) -> list[dict]:
    """Sequential equal predictive ability tests and coherent removal."""
    left=list(range(len(loss)))
    result=[]
    prev=0.
    centered=boot-boot.mean(0)
    while len(left)>1:
        a=loss[left]
        z=centered[:,left]
        if kind=="TR":
            observed=a[:,None]-a
            draws=z[:,:,None]-z[:,None,:]
            se=draws.std(0,ddof=1)
            vals=ratio(observed,se)
            participant=vals.max(1)
            null=ratio(draws,se).max(axis=(1,2))
        else:
            observed=a-a.mean()
            draws=z-z.mean(1,keepdims=True)
            se=draws.std(0,ddof=1)
            participant=ratio(observed,se)
            null=ratio(draws,se).max(1)
        value=participant.max()
        p=mc(null,value)
        at=np.flatnonzero(participant==value)
        drop=left[at[np.argmax(a[at])]]
        prev=max(p,prev)
        result.append(dict(model_index=drop,active=left.copy(),stat=value,step_p=p,mcs_p=prev,
                           degenerate=int(np.count_nonzero(se==0))-(len(left) if kind=="TR" else 0)))
        left.remove(drop)
    result.append(dict(model_index=left[0],active=left,stat=0.,step_p=1.,mcs_p=1.,degenerate=0))
    return result


def top_credit(loss: np.ndarray,k: int) -> np.ndarray:
    """Split the remaining top-k slots equally between exact ties at the cutoff."""
    cutoff=np.sort(loss,axis=-1)[...,k-1,None]
    lower=loss<cutoff
    same=loss==cutoff
    return lower+same*(k-lower.sum(axis=-1,keepdims=True))/same.sum(axis=-1,keepdims=True)


def rank_bands(loss: np.ndarray, boot: np.ndarray, level: float):
    """Invert joint pairwise max-|t| bands into best/worst admissible ranks."""
    i,j=np.triu_indices(len(loss),1)
    diff=loss[i]-loss[j]
    draws=boot[:,i]-boot[:,j]
    se=draws.std(axis=0,ddof=1)
    t=ratio(draws-draws.mean(axis=0),se)
    critical=np.quantile(np.max(np.abs(t),axis=1),level,method="higher")
    lo,hi=diff-critical*se,diff+critical*se
    lower,upper=np.ones(len(loss),int),np.full(len(loss),len(loss),int)
    np.add.at(lower,i,lo>0)
    np.add.at(upper,j,-(lo>0).astype(int))
    np.add.at(lower,j,hi<0)
    np.add.at(upper,i,-(hi<0).astype(int))
    return lower,upper,i,j,diff,lo,hi,critical

