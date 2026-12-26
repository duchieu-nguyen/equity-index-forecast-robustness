"""Deterministic checks for the V3.1 inference layer."""
import numpy as np
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from src.statistical_v31.core import (block_means,block_starts,difference,interaction,mc,
    mcs,multiplier_batches,rank_bands,regression,stationary_indices,top_credit,wald)
from src.statistical_v31.data import loss_estimands
from src.statistical_v31.economic import cer
from src.statistical_v31.inference import studentized_means
from src.evaluation_v3.inference.holm import holm_bonferroni
from src.evaluation_v3.bootstrap.mbb import vectorized_bartlett_hac_wald
from src.v31_cash import net_components


def test_seed_estimands():
    y=np.array([1.,0.,1.])
    x=np.array([[0.,2.],[1.,-1.],[2.,1.]])
    l=loss_estimands(y,x)
    np.testing.assert_allclose(l["mean"],((y[:,None]-x)**2).mean(1))
    np.testing.assert_allclose(l["ensemble"],(y-x.mean(1))**2)
    assert np.any(l["mean"]!=l["ensemble"])
    z=loss_estimands(y,x[:,:1])
    for a in z.values():
        np.testing.assert_array_equal(a,z["reference"])
    np.testing.assert_array_equal(loss_estimands(y,np.repeat(x[:,:1],10,1))["ensemble"],z["mean"])


def test_block_pairing_and_reproducibility():
    n,b=33,7
    x=np.random.default_rng(22).normal(size=(n,3))
    k=block_starts(n,b,50,4)
    np.testing.assert_array_equal(k,block_starts(n,b,50,4))
    ix=((k[:,:,None]+np.arange(b))%n).reshape(len(k),-1)[:,:n]
    np.testing.assert_allclose(block_means(x,b,k),x[ix].mean(1))
    s=stationary_indices(n,b,70,37)
    np.testing.assert_array_equal(s,stationary_indices(n,b,70,37))
    assert s.min()>=0 and s.max()<n
    assert mc(np.zeros(10),1.)==1/11
    assert mc(np.zeros(10),0.)==1.


def test_multiplier_covariance_and_restrictions():
    a=np.vstack(list(multiplier_batches(20,5,9999,1)))
    np.testing.assert_allclose(np.cov(a[:,0],a[:,2])[0,1],.6,atol=.035)
    r=interaction(5)
    assert r.shape==(8,15)
    assert not r[:,::3].any() and np.linalg.matrix_rank(r)==8
    assert np.linalg.matrix_rank(difference(3))==2
    assert wald(np.zeros(2),np.ones((20,2)),5,1e-12)["status"]=="singular"


def test_studentized_implementation_matches_v3():
    n=73
    x=np.random.default_rng(9).normal(size=(n,4))
    x-=x.mean(0)
    k=np.random.default_rng(2).integers(n,size=(30,n))
    for lag in (0,5,20):
        a,nvalid=studentized_means(x,k,lag,1e-12)
        assert nvalid==len(k)
        np.testing.assert_allclose(a,vectorized_bartlett_hac_wald(x,np.eye(4),k,lag),atol=1e-10)


def test_ties_rank_bounds_and_mcs():
    rng=np.random.default_rng(4)
    n=160
    x=np.abs(rng.normal(size=(n,4)))
    x[:,1]=x[:,0]
    x[:,3]+=1
    a=x.mean(0)
    boot=block_means(x,15,block_starts(n,15,399,4))
    for statistic in ("TR","Tmax"):
        trace=mcs(a,boot,statistic)
        assert trace[0]["model_index"]==3
        p=np.array([r["mcs_p"] for r in trace])
        assert np.all(np.diff(p)>=0)
        assert set(np.flatnonzero(p>.1))<=set(np.flatnonzero(p>.05))
        tied=mcs(a[:2],boot[:,:2],statistic)
        assert all(r["mcs_p"]==1 for r in tied)
    lo,hi,*_=rank_bands(a,boot,.95)
    assert np.all(lo>=1) and np.all(hi<=len(a)) and np.all(lo<=hi)
    assert lo[0]==lo[1] and hi[0]==hi[1]
    np.testing.assert_array_equal(top_credit(np.array([[1.,1.,2.,3.]]),1),[[.5,.5,0.,0.]])
    np.testing.assert_array_equal(rankdata([1.,1.,2.]),[1.5,1.5,3.])


def test_cer_matches_paired_net_returns():
    w=np.array([[.75,1.],[.25,1.],[.5,1.]])
    r=np.array([.01,-.04,.02])
    c=np.full(3,.0001)
    gross,turn=net_components(w,r,c)
    assert (turn[0]==w[0]).all() and (turn[-1]>0).all()
    net=gross-.001*turn
    a=cer(net.mean(0),(net**2).mean(0),len(w),5)
    np.testing.assert_allclose(a,252*(net.mean(0)-2.5*net.var(0,ddof=1)))
    assert a[0]-a[0]==0 and a[0]-a[1]==-(a[1]-a[0])
    k=block_starts(len(w),2,15,1)
    q=block_means(np.column_stack([net,net**2]),2,k)
    assert np.std(cer(q[:,:2],q[:,2:],len(w),5)[:,0])>0


def test_direct_contrast_and_holm():
    rng=np.random.default_rng(70)
    n=120
    codes=np.arange(n)%3
    z=np.column_stack([np.ones(n),codes==1,codes==2])
    y=rng.normal(size=(n,5))
    hm=(y-rng.normal(size=y.shape))**2
    a=(y-rng.normal(size=y.shape))**2
    b=(y-rng.normal(size=y.shape))**2
    paired=(a-b)/hm.mean(0)
    np.testing.assert_allclose(paired,((hm-b)-(hm-a))/hm.mean(0))
    bet,inf=regression(paired,z)
    inv,reverse=regression(-paired,z)
    np.testing.assert_allclose(inv,-bet)
    np.testing.assert_allclose(reverse,-inf)
    np.testing.assert_allclose(regression((hm-b)/hm.mean(0),z)[0]-
                               regression((hm-a)/hm.mean(0),z)[0],bet)
    p=np.linspace(.002,.08,8)
    np.testing.assert_allclose(holm_bonferroni(p)[0],multipletests(p,method="holm")[1])
    adj,_=holm_bonferroni([.01,.02,np.nan])
    np.testing.assert_allclose(adj,[.03,.04,np.nan])

