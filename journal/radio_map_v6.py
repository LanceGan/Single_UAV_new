"""Frozen dual-radio-map physics for the paper-parameter rerun.

All coordinates are metres, powers are watts, and frequencies are GHz.

Adapted from the user-supplied g2a_fdd_lower_bound.py (fixed sector array,
link-budget structure) and radio_map_G2A/A2G.py (four sites, fading).
The resulting model is a hybrid of explicit building obstruction and TR 36.777
Annex B, Table B-2 RMa-AV path loss. It is not a complete 3GPP channel
simulator or a validated field deployment.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

VERSION = 'P3-radio-map-final-6.0'
BS_XY = np.array([[477.,456.],[1489.,489.],[463.,1378.],[1348.,1489.]])
BORESIGHT = np.array([-120.,0.,120.])
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / 'configs'
    / 'radio_map_v6_b10_dense.json'
)

@dataclass(frozen=True)
class Config:
    area_m: float = 2000.
    grid_m: float = 5.
    uav_height_m: float = 100.
    bs_height_m: float = 25.
    fc_dl_ghz: float = 2.
    fc_ul_ghz: float = 2.
    bandwidth_dl_hz: float = 10e6
    bandwidth_ul_hz: float = 10e6
    bs_sector_dbm: float = 46.
    uav_dbm: float = 20.
    nf_uav_db: float = 9.
    nf_bs_db: float = 5.
    noise_psd_dbm_hz: float = -174.
    sinr_threshold_db: float = 0.
    downtilt_deg: float = 12.
    array_elements: int = 8
    spacing_m: float = .075
    element_gain_dbi: float = 8.
    beamwidth_deg: float = 65.
    max_element_attenuation_db: float = 30.
    uav_gain_dbi: float = 0.
    rician_k_db: float = 15.
    building_fraction: float = .2
    building_density_km2: int = 50
    building_rayleigh_scale_m: float = 30.
    building_min_m: float = 5.
    building_max_m: float = 40.
    building_seed: int = 1
    fading_seed: int = 20261201
    samples: int = 10000
    association: str = 'min_outage'

    def validate(self):
        vals = [v for v in asdict(self).values() if isinstance(v,(int,float))]
        if not np.all(np.isfinite(vals)): raise ValueError('Nonfinite configuration')
        if self.area_m != 2000: raise ValueError('Fixed four-site 2000 m scenario')
        if self.grid_m <= 0 or not np.isclose(self.area_m/self.grid_m, round(self.area_m/self.grid_m)):
            raise ValueError('grid_m must divide 2000 m exactly')
        if not 10 < self.uav_height_m <= 300 or self.uav_height_m <= max(self.bs_height_m,self.building_max_m):
            raise ValueError('UAV height must be in (10,300] m and above BS/roofs')
        if min(self.bs_height_m,self.fc_dl_ghz,self.fc_ul_ghz,self.bandwidth_dl_hz,self.bandwidth_ul_hz,self.spacing_m,self.beamwidth_deg) <= 0:
            raise ValueError('Positive height/frequency/bandwidth/spacing/beamwidth required')
        if self.samples < 2 or self.array_elements < 1 or self.building_density_km2 < 0 or self.building_seed < 0 or self.fading_seed < 0:
            raise ValueError('Invalid sample/array/density/seed')
        if not 0 <= self.building_fraction < 1 or not 0 <= self.downtilt_deg <= 90 or not 0 <= self.building_min_m <= self.building_max_m or self.building_rayleigh_scale_m <= 0:
            raise ValueError('Invalid geometry or antenna parameter')
        if (self.building_density_km2==0) != (self.building_fraction==0):
            raise ValueError('For empty environment set both density and fraction to zero')
        if self.association not in ('min_outage','mean_sinr_lb','instantaneous_best'):
            raise ValueError('Unknown association')


def dbm_to_w(x): return 10.**((np.asarray(x)-30.)/10.)
def linear_to_db(x):
    with np.errstate(divide='ignore'):
        return 10.*np.log10(x)
def noise_w(bandwidth_hz,nf_db,psd=-174.):
    return float(dbm_to_w(psd+10*np.log10(bandwidth_hz)+nf_db))


def build_environment(c):
    """Flat terrain; nonoverlapping square buildings; reject BS footprints.
    Changed from legacy (overlapping random centres and almost-flat terrain).
    Bounds are [xmin,ymin,xmax,ymax,roof_height_m], all within area.
    """
    c.validate()
    n=int(round(c.building_density_km2*(c.area_m/1000)**2))
    bs=np.column_stack([BS_XY,np.full(len(BS_XY),c.bs_height_m)])
    if not n: return bs,np.empty((0,5))
    side=np.sqrt(c.building_fraction*c.area_m**2/n)
    rng=np.random.default_rng(c.building_seed)
    heights=np.clip(rng.rayleigh(c.building_rayleigh_scale_m,n),c.building_min_m,c.building_max_m)
    boxes=np.empty((n,5)); count=0
    for _ in range(200000):
        low=rng.uniform(0,c.area_m-side,size=2); high=low+side
        if np.any(np.all((BS_XY>=low)&(BS_XY<=high),axis=1)): continue
        if count and np.any(np.all((boxes[:count,:2]<high)&(boxes[:count,2:4]>low),axis=1)): continue
        boxes[count]=[*low,*high,heights[count]]; count+=1
        if count==n: return bs,boxes
    raise RuntimeError('Cannot place nonoverlapping buildings; revise geometry explicitly')


def line_of_sight(points,bs,boxes):
    """Exact segment/prism intersection (flat ground, rectangular buildings).
    Boundary contact counts as blockage. Vectorized over points/buildings.
    For upward rays, the lowest height within a footprint is at entry.
    """
    points=np.atleast_2d(np.asarray(points,float)); bs=np.asarray(bs,float)
    if not len(boxes): return np.ones(len(points),bool)
    diff=points-bs
    lo=np.zeros((len(points),len(boxes))); hi=np.ones_like(lo)
    for j in range(2):
        d=diff[:,j,None]; parallel=(d==0)
        safe=np.where(parallel,1.,d)
        t1=(boxes[None,:,j]-bs[j])/safe
        t2=(boxes[None,:,j+2]-bs[j])/safe
        inside=(bs[j]>=boxes[None,:,j])&(bs[j]<=boxes[None,:,j+2])
        lo=np.maximum(lo,np.where(parallel,np.where(inside,-np.inf,np.inf),np.minimum(t1,t2)))
        hi=np.minimum(hi,np.where(parallel,np.where(inside,np.inf,-np.inf),np.maximum(t1,t2)))
    hit=lo<=hi
    entry=np.clip(lo,0,1); exit=np.clip(hi,0,1)
    zmin=bs[2]+np.minimum(entry*diff[:,2,None],exit*diff[:,2,None])
    zmax=bs[2]+np.maximum(entry*diff[:,2,None],exit*diff[:,2,None])
    return ~np.any(hit & (zmin<=boxes[None,:,4]) & (zmax>=0),axis=1)


def rma_av_pathloss_db(distance_m,height_m,fc_ghz,los):
    """TR 36.777 Table B-2, aerial-height formula only; d3D in m, fc GHz."""
    d=np.asarray(distance_m,float); h=np.asarray(height_m,float)
    if np.any(d<=0) or np.any((h<=10)|(h>300)) or fc_ghz<=0:
        raise ValueError('Invalid RMa-AV path-loss arguments')
    base=20*np.log10(40*np.pi*fc_ghz/3)
    pl_los=np.maximum(23.9-1.8*np.log10(h),20.)*np.log10(d)+base
    pl_nlos=np.maximum(pl_los,-12+(35-5.3*np.log10(h))*np.log10(d)+base)
    return np.where(los,pl_los,pl_nlos)


def antenna_gain_linear(theta_deg,phi_deg,fc_ghz,c):
    """Fixed element pattern and normalized vertical array from senior code.
    theta=90 horizontal; 90+downtilt is downward. No optimized beamforming.
    """
    theta=np.atleast_1d(theta_deg); phi=np.atleast_1d(phi_deg)
    rel=(phi[:,None]-BORESIGHT+180)%360-180
    ah=-np.minimum(12*(rel/c.beamwidth_deg)**2,c.max_element_attenuation_db)
    av=-np.minimum(12*((theta[:,None]-90)/c.beamwidth_deg)**2,c.max_element_attenuation_db)
    element=10**((c.element_gain_dbi-np.minimum(-(ah+av),c.max_element_attenuation_db))/10)
    kz=2*np.pi*fc_ghz*1e9/3e8*np.arange(c.array_elements)*c.spacing_m
    phase=(np.cos(np.deg2rad(theta))[:,None]-np.cos(np.deg2rad(90+c.downtilt_deg)))*kz
    array=np.abs(np.exp(-1j*phase).sum(axis=1))**2/c.array_elements
    return element*array[:,None]*10**(c.uav_gain_dbi/10)


def channel_gain(points,bs,boxes,fc_ghz,c):
    """Power gain G*beta per sector; no small-scale fading or Tx power."""
    points=np.atleast_2d(np.asarray(points,float)); gain=[]; los_all=[]
    for b in bs:
        diff=points-b; horizontal=np.hypot(diff[:,0],diff[:,1]); d=np.linalg.norm(diff,axis=1)
        if np.any(horizontal>10000): raise ValueError('Outside RMa-AV distance range')
        los=line_of_sight(points,b,boxes)
        pl=rma_av_pathloss_db(d,points[:,2],fc_ghz,los)
        theta=np.rad2deg(np.arctan2(horizontal,diff[:,2]))
        phi=np.rad2deg(np.arctan2(diff[:,1],diff[:,0]))
        gain.append(antenna_gain_linear(theta,phi,fc_ghz,c)*10**(-pl[:,None]/10))
        los_all.append(np.repeat(los[:,None],3,axis=1))
    return np.concatenate(gain,axis=1),np.concatenate(los_all,axis=1)


def fading_bank(samples,sectors,k_db,seed):
    """Independent unit-mean-power fading samples across sectors/realizations.
    Common random numbers reused spatially for reproducible marginal maps;
    NOT a temporal or spatial fading process for actual flights.
    """
    rng=np.random.default_rng(seed)
    z=(rng.standard_normal((samples,sectors))+1j*rng.standard_normal((samples,sectors)))/np.sqrt(2.)
    k=10**(k_db/10)
    return np.abs(z)**2,np.abs(np.sqrt(k/(k+1))+z/np.sqrt(k+1))**2


def sampled_power(mean_power,los,bank):
    ray,ric=bank
    return mean_power[:,None,:]*np.where(los[:,None,:],ric[None,:,:],ray[None,:,:])


def outage_samples(mean_power,los,bank,noise,threshold_linear):
    """Per-sector outage and joint all-sector outage (ideal fast association)."""
    s=sampled_power(mean_power,los,bank)
    i=np.maximum(s.sum(axis=2,keepdims=True)-s,0.)
    bad=s<=threshold_linear*(i+noise)
    return bad.mean(axis=1),bad.all(axis=2).mean(axis=1)


def g2a_statistics(gain,los,c,banks):
    p=gain*dbm_to_w(c.bs_sector_dbm)
    noise=noise_w(c.bandwidth_dl_hz,c.nf_uav_db,c.noise_psd_dbm_hz)
    th=10**(c.sinr_threshold_db/10)
    pilot,joint_pilot=outage_samples(p,los,banks[0],noise,th)
    evaluation,joint=outage_samples(p,los,banks[1],noise,th)
    lb=p/(np.maximum(p.sum(axis=1,keepdims=True)-p,0)+noise)
    # Ties in pilot outage resolved by stronger mean-power SINR lower bound.
    selected=np.argmax(np.where(pilot==pilot.min(axis=1,keepdims=True),lb,-np.inf),axis=1)
    if c.association=='mean_sinr_lb': selected=np.argmax(lb,axis=1)
    result=evaluation[np.arange(len(p)),selected]
    if c.association=='instantaneous_best':
        result=joint; selected=np.full(len(p),-1,dtype=int)
    return dict(outage_probability=result,coverage_probability=1-result,
                sector_outage_pilot=pilot,sector_outage_evaluation=evaluation,
                selected_sector=selected,ideal_instantaneous_best_outage=joint,
                expected_sinr_lower_bound_linear=lb.max(axis=1),
                sector_sinr_lower_bound_linear=lb,sector_mean_received_power_w=p)


def a2g_statistics(gain,los,c,bank):
    """Nominal SNR = arithmetic mean linear SNR; not instantaneous.
    Single UAV, full UL band, no other cochannel uplink transmitters.
    Preserve sector-specific statistics so downstream can choose its model.
    """
    snr=gain*dbm_to_w(c.uav_dbm)/noise_w(c.bandwidth_ul_hz,c.nf_bs_db,c.noise_psd_dbm_hz)
    selected=np.argmax(snr,axis=1); best=snr[np.arange(len(snr)),selected]
    instant=sampled_power(snr,los,bank)
    rate=c.bandwidth_ul_hz*np.log2(1+instant)
    mean_rate=rate.mean(axis=1)
    return dict(sector_mean_snr_linear=snr,sector_mean_snr_db=linear_to_db(snr),
                mean_snr_linear=best,mean_snr_db=linear_to_db(best),selected_sector=selected,
                shannon_rate_from_mean_snr_bps=c.bandwidth_ul_hz*np.log2(1+best),
                sector_ergodic_rate_mc_bps=mean_rate,
                selected_sector_ergodic_rate_mc_bps=mean_rate[np.arange(len(snr)),selected],
                best_ergodic_rate_mc_bps=mean_rate.max(axis=1))


def sample_instantaneous_uplink_snr(sector_mean_snr_linear,sector_los,rng,k_db=15.):
    """One independent fading realization for an explicitly chosen fast-fading model.
    Downstream must define coherence time and sampling/association policy.
    Not appropriate to treat independent 0.5 s draws as a validated temporal channel.
    """
    s=np.asarray(sector_mean_snr_linear,float); los=np.asarray(sector_los,bool)
    z=(rng.standard_normal(s.shape)+1j*rng.standard_normal(s.shape))/np.sqrt(2)
    k=10**(k_db/10)
    return s*np.where(los,np.abs(np.sqrt(k/(k+1))+z/np.sqrt(k+1))**2,np.abs(z)**2)


def metadata(c,kind,bs,boxes):
    geometry_hash=hashlib.sha256(np.ascontiguousarray(bs,dtype='<f8').tobytes()+np.ascontiguousarray(boxes,dtype='<f8').tobytes()).hexdigest()
    config_hash=hashlib.sha256(json.dumps(asdict(c),sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
    return dict(version=VERSION,kind=kind,config=asdict(c),geometry_sha256=geometry_hash,
        config_sha256=config_hash,
        array_axes='y,x[,sector]; sector index=3*BS index+boresight index, zero based',
        coordinate_units='m',power_units='W',rate_units='bit/s',probability_units='dimensionless',
        propagation='Hybrid explicit rectangular obstruction + TR 36.777 Table B-2 RMa-AV aerial path loss; not full standard',
        terrain='flat; no shadow fading; 25 m BS height is retained scenario assumption',
        fading='independent normalized Rician/Rayleigh per sector and draw; spatial common random numbers; no temporal process',
        g2a='all other 11 sectors active cochannel; pilot-based association and independent MC evaluation; instantaneous_best is idealized',
        a2g='single UAV noise-limited; primary nominal arithmetic mean linear SNR, dB after averaging; auxiliary ergodic MC rate; Shannon of mean SNR is surrogate only',
        frequency='equal default reference carrier frequencies, not explicit FDD allocation',
        actual_building_fraction=float(np.sum((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))/c.area_m**2),
        source='User supplied g2a_fdd_lower_bound.py, radio_map_G2A.py, radio_map_A2G.py; TR 36.777 Annex B Table B-2')


def generate(kind,c,outdir,batch=128,plot=True):
    c.validate(); bs,boxes=build_environment(c)
    if batch<1: raise ValueError('batch must be positive')
    axis=np.linspace(0,c.area_m,round(c.area_m/c.grid_m)+1)
    xx,yy=np.meshgrid(axis,axis,indexing='xy'); points=np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,c.uav_height_m)])
    freq=c.fc_dl_ghz if kind=='G2A' else c.fc_ul_ghz
    banks=[fading_bank(c.samples,12,c.rician_k_db,np.random.SeedSequence([c.fading_seed,j])) for j in (0,1,2)]
    accum={}
    for start in range(0,len(points),batch):
        stop=min(start+batch,len(points)); gain,los=channel_gain(points[start:stop],bs,boxes,freq,c)
        stats=g2a_statistics(gain,los,c,banks[:2]) if kind=='G2A' else a2g_statistics(gain,los,c,banks[2])
        stats.update(sector_channel_power_gain=gain,sector_los=los)
        for key,val in stats.items():
            if key not in accum: accum[key]=np.empty((len(points),*val.shape[1:]),dtype=val.dtype)
            accum[key][start:stop]=val
    result={k:v.reshape(xx.shape+v.shape[1:]) for k,v in accum.items()}
    meta=metadata(c,kind,bs,boxes)
    result.update(x_m=axis,y_m=axis,bs_xyz_m=bs,building_boxes_m=boxes,sector_boresight_deg=BORESIGHT,
                  metadata_json=np.array(json.dumps(meta,ensure_ascii=False,sort_keys=True)))
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    dst=outdir/f'RadioMap_{kind}.npz'
    if dst.exists(): raise FileExistsError(f'{dst} exists; choose a new output directory')
    np.savez_compressed(dst,**result)
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        key='coverage_probability' if kind=='G2A' else 'mean_snr_db'
        data=result[key]
        fig,ax=plt.subplots(figsize=(6.6,5.7),layout='constrained')
        im=ax.pcolormesh(axis,axis,np.ma.masked_invalid(data),shading='nearest',cmap='viridis',**({'vmin':0,'vmax':1} if kind=='G2A' else {}))
        for x,y,x2,y2,h in boxes: ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor='white',linewidth=.25,alpha=.5))
        ax.scatter(bs[:,0],bs[:,1],marker='^',c='white',edgecolors='black',s=45,label='GBS')
        ax.set(xlabel='X (m)',ylabel='Y (m)',xlim=(0,c.area_m),ylim=(0,c.area_m),aspect='equal',title=('G2A coverage probability' if kind=='G2A' else 'A2G nominal SNR (dB)'))
        fig.colorbar(im,ax=ax,label='Coverage probability' if kind=='G2A' else 'Mean-power SNR (dB)'); ax.legend(loc='upper right')
        fig.savefig(outdir/f'RadioMap_{kind}.png',dpi=180); plt.close(fig)
    mainkey='outage_probability' if kind=='G2A' else 'mean_snr_db'; data=result[mainkey]
    print(f'{kind}: {xx.shape}, {len(boxes)} buildings, LoS fraction={result["sector_los"].mean():.6f}, {mainkey} min/max={data.min():.6g}/{data.max():.6g}',flush=True)
    print(f'geometry_sha256={meta["geometry_sha256"]}\nSaved {dst}',flush=True)
    return dst


def cli(kind):
    p=argparse.ArgumentParser(description=f'Generate frozen v6 {kind} radio map')
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG_PATH)
    p.add_argument('--outdir',type=Path,default=Path('results/radio_maps_v6'))
    p.add_argument('--grid-m',type=float)
    p.add_argument('--samples',type=int)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--no-plot',action='store_true')
    a=p.parse_args(); options=json.loads(a.config.read_text(encoding='utf-8'))
    if a.grid_m is not None: options['grid_m']=a.grid_m
    if a.samples is not None: options['samples']=a.samples
    generate(kind,Config(**options),a.outdir,a.batch,not a.no_plot)
