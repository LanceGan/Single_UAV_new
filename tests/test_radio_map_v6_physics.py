"""Independent deterministic and statistical checks. Run python -m unittest -v."""
import unittest
from dataclasses import replace
import tempfile
from pathlib import Path
import numpy as np
from journal.radio_map_v6 import (Config,build_environment,dbm_to_w,noise_w, line_of_sight,
    rma_av_pathloss_db,antenna_gain_linear,channel_gain,fading_bank,outage_samples,
    g2a_statistics,a2g_statistics,sample_instantaneous_uplink_snr,generate)

class Tests(unittest.TestCase):
    def setUp(self): self.c=Config()
    def test_link_budget(self):
        self.assertAlmostEqual(float(dbm_to_w(46)),39.8107170553,8)
        self.assertAlmostEqual(
            10*np.log10(noise_w(self.c.bandwidth_ul_hz,9)*1000),
            -101.98970004336019,
            8,
        )
        self.assertAlmostEqual(
            10*np.log10(noise_w(self.c.bandwidth_ul_hz,5)*1000),
            -105.98970004336019,
            8,
        )
    def test_geometry(self):
        b,box=build_environment(self.c); b2,box2=build_environment(self.c)
        np.testing.assert_array_equal(b,b2); np.testing.assert_array_equal(box,box2)
        self.assertEqual(len(box),200)
        self.assertAlmostEqual(np.sum(np.prod(box[:,2:4]-box[:,:2],axis=1))/2000**2,.2,10)
        self.assertTrue(np.all(box[:,0:2]>=0)); self.assertTrue(np.all(box[:,2:4]<=2000))
        self.assertTrue(np.all(box[:,4]<=40))
        overlap=np.all((box[:,None,:2]<box[None,:,2:4])&(box[:,None,2:4]>box[None,:,:2]),axis=2)
        self.assertEqual(np.count_nonzero(overlap),200)
        self.assertFalse(np.any(np.all((b[:,None,:2]>=box[None,:,:2])&(b[:,None,:2]<=box[None,:,2:4]),axis=2)))
    def test_los_exact(self):
        bs=[0,0,25]; p=[[100,0,100],[100,60,100],[0,0,100]]
        box=np.array([[10,-5,20,5,40]])
        np.testing.assert_array_equal(line_of_sight(p,bs,box),[False,True,True])
        box[0,4]=10
        self.assertTrue(line_of_sight(p,bs,box).all())
        self.assertTrue(line_of_sight(p,bs,np.empty((0,5))).all())
    def test_pathloss(self):
        d=np.array([100.,500.,1000.,2000.]); h=100.; f=2.
        base=20*np.log10(40*np.pi*f/3)
        expected=20.3*np.log10(d)+base
        los=rma_av_pathloss_db(d,h,f,True); nlos=rma_av_pathloss_db(d,h,f,False)
        np.testing.assert_allclose(los,expected,rtol=1e-13)
        np.testing.assert_allclose(nlos,np.maximum(expected,-12+24.4*np.log10(d)+base))
        self.assertTrue(np.all(nlos>=los)); self.assertTrue(np.all(np.diff(los)>0))
    def test_array_gain(self):
        g=antenna_gain_linear([102],[0],2,self.c)[0,1]
        self.assertAlmostEqual(g,8*10**((8-12*(12/65)**2)/10),12)
        # power gain from the original fixed-array expression, independent of Tx power.
        self.assertTrue(np.isfinite(antenna_gain_linear([0,90,180],[0,120,-120],2,self.c)).all())
    def test_single_rayleigh_outage(self):
        bank=fading_bank(200000,1,15,123)
        ray,ric=bank
        self.assertLess(abs(ray.mean()-1),.01); self.assertLess(abs(ric.mean()-1),.01)
        # Exponential power with mean 2, noise 1, threshold 1: 1-exp(-1/2).
        out,joint=outage_samples(np.array([[2.]]),np.array([[False]]),bank,1.,1.)
        self.assertLess(abs(out[0,0]-(1-np.exp(-.5))),.006)
        self.assertEqual(out[0,0],joint[0])
    def test_interference(self):
        bank=(np.ones((10,2)),np.ones((10,2)))
        p=np.array([[4.,1.]]); los=np.array([[True,True]])
        out,joint=outage_samples(p,los,bank,1.,1.5)
        np.testing.assert_array_equal(out,[[0,1]]); np.testing.assert_array_equal(joint,[0])
    def test_statistics(self):
        bs,boxes=build_environment(self.c)
        gain,los=channel_gain([[500,500,100],[1000,1200,100]],bs,boxes,2,self.c)
        c=replace(self.c,samples=5000)
        banks=[fading_bank(c.samples,12,15,i) for i in (1,2,3)]
        dl=g2a_statistics(gain,los,c,banks[:2]); ul=a2g_statistics(gain,los,c,banks[2])
        self.assertTrue(((dl['outage_probability']>=0)&(dl['outage_probability']<=1)).all())
        np.testing.assert_allclose(dl['outage_probability']+dl['coverage_probability'],1)
        self.assertTrue(np.all(dl['ideal_instantaneous_best_outage']<=dl['outage_probability']))
        np.testing.assert_array_equal(dl['outage_probability'],dl['sector_outage_evaluation'][np.arange(2),dl['selected_sector']])
        np.testing.assert_allclose(ul['mean_snr_linear'],ul['sector_mean_snr_linear'].max(axis=1))
        np.testing.assert_allclose(ul['mean_snr_db'],10*np.log10(ul['mean_snr_linear']))
        np.testing.assert_allclose(
            ul['shannon_rate_from_mean_snr_bps'],
            c.bandwidth_ul_hz * np.log2(1+ul['mean_snr_linear']),
        )
        ss=sample_instantaneous_uplink_snr(ul['sector_mean_snr_linear'],los,np.random.default_rng(2))
        self.assertTrue(np.all(ss>=0))
    def test_npz_and_batch_invariance(self):
        c=replace(self.c,grid_m=500,samples=200)
        with tempfile.TemporaryDirectory() as d:
            a=generate('G2A',c,Path(d)/'a',3,False); b=generate('G2A',c,Path(d)/'b',8,False)
            u=generate('A2G',c,Path(d)/'a',7,False)
            with np.load(a) as x,np.load(b) as y,np.load(u) as z:
                np.testing.assert_array_equal(x['outage_probability'],y['outage_probability'])
                np.testing.assert_array_equal(x['building_boxes_m'],z['building_boxes_m'])
                np.testing.assert_array_equal(x['sector_los'],z['sector_los'])
                np.testing.assert_allclose(x['sector_channel_power_gain'],z['sector_channel_power_gain'])
                self.assertEqual(x['outage_probability'].shape,(5,5)); self.assertEqual(z['sector_mean_snr_linear'].shape,(5,5,12))
                self.assertEqual(x['x_m'][-1],2000)
if __name__=='__main__': unittest.main(verbosity=2)
