"""Metric support for cropped people, sleeves and entering fingertips.

The camera's coarser depth raster is not a silhouette. It can identify a
continuous physical surface behind missing RGB segmentation. Limit recovery
to connected close surfaces which already have clear foreground evidence and
terminate at a frame edge. Refit the edge with the full-resolution image.
"""
from functools import lru_cache
import cv2 as cv
import numpy as np

@lru_cache(None)
def ellipse(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2)


def clean_components(mask, limit=100):
    n, lab, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    use = stats[:, cv.CC_STAT_AREA] >= limit
    use[0] = False
    return use[lab].astype(np.uint8)


def smooth_depth(z):
    """Edge-preserving 5x5 median filter on valid TrueDepth pixels to kill 360p speckle."""
    if z.dtype != np.float32:
        z = z.astype(np.float32)
    med = cv.medianBlur(z, 5)
    return np.where(z > 0.02, np.where(med > 0.02, med, z), 0.0).astype(np.float32)


def fill_far_border(z, cut):
    """Extend ONLY confirmed far background (>= cut) into dead top/bottom sensor strips."""
    z_clean = z.copy()
    zh = z.shape[0]
    valid_rows = np.flatnonzero((z > 0).mean(axis=1) > 0.25)
    if len(valid_rows):
        top_r, bot_r = int(valid_rows[0]), int(valid_rows[-1])
        if top_r > 0:
            rt = z[top_r:top_r + 1]
            z_clean[:top_r] = np.where(rt >= cut, rt, 0.0)
        if bot_r < zh - 1:
            rb = z[bot_r:bot_r + 1]
            z_clean[bot_r + 1:] = np.where(rb >= cut, rb, 0.0)
    return z_clean


def detect_person_heads(core_mask):
    """Detect head-crown bounding regions for 1-3 people, excluding raised hands/fingers."""
    zh, zw = core_mask.shape
    head_zone = np.zeros_like(core_mask, dtype=np.uint8)
    n_p, lab_p, stats_p, _ = cv.connectedComponentsWithStats(core_mask.astype(np.uint8), connectivity=8)
    min_area = max(60, int(0.015 * zh * zw))
    for k in range(1, n_p):
        if stats_p[k, cv.CC_STAT_AREA] < min_area:
            continue
        comp = (lab_p == k)
        cw = int(stats_p[k, cv.CC_STAT_WIDTH])
        row_w = comp.sum(axis=1)
        wide = np.flatnonzero(row_w >= max(8, int(cw * 0.22)))
        if not len(wide):
            continue
        yt, yb = int(wide[0]), int(wide[-1])
        yh_end = min(zh, yt + max(18, int((yb - yt) * 0.42)))
        # Separate head oval from any raised fingers/arms sticking up inside [yt:yh_end]
        # by finding wide sub-components in the upper slice rather than spanning full body width!
        sl = comp[yt:yh_end, :].astype(np.uint8)
        ns, labs, sstats, _ = cv.connectedComponentsWithStats(sl, connectivity=8)
        min_head_w = max(14, int(min(cw * 0.22, zw * 0.11)))
        found_sub = False
        for s in range(1, ns):
            sw_s = int(sstats[s, cv.CC_STAT_WIDTH])
            sh_s = int(sstats[s, cv.CC_STAT_HEIGHT])
            if sw_s < min_head_w or sstats[s, cv.CC_STAT_AREA] < max(40, int(0.005 * zh * zw)):
                continue
            sx0 = max(0, int(sstats[s, cv.CC_STAT_LEFT]) - 10)
            sx1 = min(zw, int(sstats[s, cv.CC_STAT_LEFT]) + sw_s + 10)
            sy0 = max(0, yt + int(sstats[s, cv.CC_STAT_TOP]) - 18)
            sy1 = min(zh, yt + int(sstats[s, cv.CC_STAT_TOP]) + sh_s + 2)
            head_zone[sy0:sy1, sx0:sx1] = 1
            found_sub = True
        if not found_sub:
            x0 = max(0, int(stats_p[k, cv.CC_STAT_LEFT]) - 10)
            x1 = min(zw, int(stats_p[k, cv.CC_STAT_LEFT]) + cw + 10)
            head_zone[max(0, yt - 18):yh_end, x0:x1] = 1
    return head_zone


def warm_skin_mask(bgr_u8):
    """Conservative warm-skin detector (BGR uint8) to protect ears, cheeks, forehead & hands."""
    b = bgr_u8[:, :, 0].astype(np.int16)
    g = bgr_u8[:, :, 1].astype(np.int16)
    r = bgr_u8[:, :, 2].astype(np.int16)
    skin = (r > 58) & (r > g + 6) & (g >= b - 4) & (r > b + 12) & ((r - np.minimum(g, b)) > 12)
    return skin.astype(np.uint8)


def islands(z,alpha,cut,bgr=None):
    npx=z.size
    h,w=z.shape
    keep=(z>.1)&(z<cut)
    # No large closing radius. A gap can separate the subject from a
    # chair, a mirror image or a close object resting in the room.
    base=cv.morphologyEx(keep.astype('uint8'),cv.MORPH_CLOSE,ellipse(1))
    n,labels,info,_=cv.connectedComponentsWithStats(base,8)
    skin_z=None
    if bgr is not None:
        bgr_z=cv.resize(bgr,(w,h),interpolation=cv.INTER_AREA)
        skin_z=warm_skin_mask(bgr_z)>0
    recover=np.zeros_like(base);observed=np.zeros_like(base)
    for k in range(1,n):
        x,y,bw,bh,area=info[k]
        if area<max(14,npx*.000075):continue
        sel=labels==k;solid=sel&(alpha>.72)
        hits=solid.sum()
        # Case B: close foreground hand/arm entering from bottom/side border that RGB
        # missed completely due to camouflage (e.g. skin over tan wood frame).
        # Reject broad dark backpacks/bed corners via size + skin chromaticity checks.
        z_comp=z[sel&keep]
        if hits<max(9,.06*area):
            if (len(z_comp)>=max(450,int(npx*.004)) and area<=.14*npx
                and bh>=max(42,int(.14*h))
                and min(x,w-x-bw,h-y-bh)<=min(h,w)*.045 and y+bh>=h-max(8,int(.04*h))):
                q10,q50,q90=np.percentile(z_comp,[10,50,90])
                skin_ok=(skin_z is None) or (float(skin_z[sel&keep].mean())>=0.22)
                if q50<=min(cut-.15,.42) and (q90-q10)<.18 and skin_ok:
                    observed[sel]=1
                    recover[sel]=1
            continue
        observed[sel]=1
        if area<max(300,npx*.019) or area>.75*npx:continue
        if min(x,y,w-x-bw,h-y-bh)>min(h,w)*.065:continue
        missing=sel&(alpha<.10)&keep
        if np.count_nonzero(missing)<max(.045*area,npx*.005):continue
        known=z[solid&keep];lost=z[missing]
        if not len(known) or not len(lost):continue
        near,far=np.percentile(known,[10,90])
        if np.quantile(lost,.65)>far+.061 or np.quantile(lost,.2)<near-.32:continue
        if np.quantile(lost,.95)-np.quantile(lost,.05)>.44:continue
        # Require an uninterrupted junction with a colour-supported part
        # of the same object. Only fill significant clipped components.
        missing_u8=missing.astype('uint8')
        n2,comps,stats,_=cv.connectedComponentsWithStats(missing_u8,8)
        junction=cv.dilate(solid.astype('uint8'),ellipse(max(4,int(.034*min(h,w)))))
        for c in range(1,n2):
            xx,yy,cw,ch,size=stats[c]
            if size<npx*.003 or min(xx,yy,w-xx-cw,h-yy-ch)>.060*min(h,w):continue
            m=comps==c
            if np.sum(m&(junction>0))<max(16,npx*.00015):continue
            zone=cv.dilate(m.astype('uint8'),ellipse(7))
            recover[sel&(zone>0)]=1
    if np.any(recover):
        # Lens correction leaves a wedge of invalid pixels at the rim.
        # It can end at a different column on each scanline. Extend a
        # supported *mask* only across that narrow, unobserved wedge.
        for arr in (recover,observed):
            for m,d in [(arr,z),(arr.T,z.T)]:
                for line,depth in [(m,d),(m[::-1],d[::-1])]:
                    first=np.argmax(depth>.05,axis=0)
                    boundary=(first>0)&(first<min(h,w)*.060)
                    boundary&=line[first,np.arange(len(first))]>0
                    line[(np.arange(len(line))[:,None]<first[None,:])&boundary[None,:]]=1
        recover=cv.morphologyEx(recover,cv.MORPH_CLOSE,ellipse(2))
    return observed,recover

def extend(alpha,z,cut,bgr=None):
    h,w=alpha.shape
    az=cv.resize(alpha,z.shape[::-1],interpolation=cv.INTER_AREA)
    support,rec=islands(z,az,cut,bgr=bgr)
    if not np.any(rec):return alpha,support
    # Find the missing interior, then re-estimate its boundary using the
    # corresponding full-resolution luma. No RGB edges are lightened here.
    mask=cv.resize(rec.astype('f'),(w,h),interpolation=cv.INTER_LINEAR)
    # A second RGB failure is common when the neural matte contains only
    # part of an arm. Patterned cloth directly behind a hand can leak into
    # the IR shadow. Limit that expansion to a few native depth pixels.
    guard=cv.dilate(support,ellipse(3))
    boundary=cv.resize(cv.GaussianBlur(guard.astype('f'),(0,0),.8),(w,h))
    alpha=alpha*boundary
    mask=np.maximum(mask,alpha)
    if bgr is not None:
        guide=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY).astype('f')/255.
        r=max(5,round(4.2*w/z.shape[1]))
        def box(x):return cv.boxFilter(x,cv.CV_32F,(2*r+1,)*2)
        avg=box(guide);mean=box(mask)
        scale=(box(guide*mask)-avg*mean)/np.maximum(box(guide*guide)-avg*avg+.00033,.00033)
        smooth=box(scale)*guide+box(mean-avg*scale)
        smooth=np.clip((smooth-.20)*1.55,0.,1.)
        # Keep the confirmed 3D interior core 100% opaque so camouflaged hands/palms
        # never go ghostly translucent; only refine the narrow boundary band via RGB guide.
        core_z=cv.erode(rec,ellipse(2))
        ring_z=np.clip(cv.dilate(rec,ellipse(4)).astype('int16')-core_z.astype('int16'),0,1).astype('uint8')
        weight=cv.resize(cv.GaussianBlur(ring_z.astype('f'),(0,0),1.6),(w,h))
        core_full=cv.resize(cv.GaussianBlur(core_z.astype('f'),(0,0),.8),(w,h))
        mask=np.maximum(alpha,mask+weight*(smooth-mask))
        mask=np.maximum(mask,np.clip(core_full*1.15,0.,1.))
    return mask,support

def select_subjects(alpha,z,cut,support):
    # Keep small, physically corroborated entering fingers. The old
    # percentage-of-screen rule discarded them twice (before and after flow).
    h,w=alpha.shape
    hard=np.uint8(alpha>.25)
    n,ids,stat,_=cv.connectedComponentsWithStats(hard,8)
    if n<=1:return alpha
    biggest=1+int(np.argmax(stat[1:,4]))
    flags=np.zeros(n,np.uint8);flags[biggest]=1
    valid=cv.resize(support,(w,h),interpolation=cv.INTER_NEAREST)
    valid_count=np.bincount(ids.ravel(),weights=valid.ravel(),minlength=n)
    z_up=None
    for k in range(1,n):
        if k==biggest:continue
        x,y,bw,bh,pix=stat[k]
        entering=min(x,y,w-x-bw,h-y-bh)<=max(4,int(.008*min(h,w)))
        if pix>=max(35,h*w*(.000054 if entering else .00025)) and valid_count[k]>.21*pix:
            flags[k]=1
        elif pix>=.010*h*w:
            if z_up is None:z_up=cv.resize(z,(w,h),interpolation=cv.INTER_NEAREST)
            dep=z_up[ids==k]
            dep=dep[dep>.05]
            if not len(dep) or np.median(dep)<cut+.12:flags[k]=1
    region=flags[ids]
    radius=max(4,int(round(8*min(h,w)/1080.)))
    region=cv.dilate(region,ellipse(radius))
    return alpha*cv.GaussianBlur(region.astype('f'),(0,0),1.65)

def detail_alpha(alpha,bgr):
    """Re-estimate the mixed-pixel fraction where local RGB supports it.

    Solve I = alpha*F + (1-alpha)*B from two locally sampled colors. Use
    only a narrow, neural-supported boundary. Ignore flat, uncertain and
    chromatically inconsistent patches. The input controls topology.
    """
    h,w=alpha.shape
    dim=min(h,w)
    solid=np.uint8(alpha>.96)
    clear=np.uint8(alpha<.035)
    rr=max(1,round(2*dim/1080))
    k=ellipse(rr)
    fg=cv.erode(solid,k)
    bg=cv.erode(clear,k)
    band=(fg==0)&(bg==0)
    y,x=np.nonzero(band)
    if not len(x):return alpha
    # Local colors/weights at half res. Only the final projection is
    # calculated at every original pixel in the band.
    half=(max(1,w//2),max(1,h//2))
    size=max(4,round(8.*dim/1080))*2+1
    img=cv.resize(bgr,half,interpolation=cv.INTER_AREA).astype('f')
    yy=np.minimum(y//2,half[1]-1);xx=np.minimum(x//2,half[0]-1)
    def estimate(mask):
        mask=cv.resize(mask.astype('f'),half,interpolation=cv.INTER_AREA)
        mass=cv.boxFilter(mask,cv.CV_32F,(size,size))[yy,xx]
        col=cv.boxFilter(mask[:,:,None]*img,cv.CV_32F,(size,size))[yy,xx]
        return col/np.maximum(mass,.0001)[:,None],mass
    F,wf=estimate(fg);B,wb=estimate(bg)
    I=bgr[y,x].astype('f')
    residual=I-B;direction=F-B
    energy=np.sum(direction**2,axis=1)
    observed=np.clip(np.sum(residual*direction,axis=1)/np.maximum(energy,.01),0,1)
    error=np.sum((residual-observed[:,None]*direction)**2,axis=1)
    prior=alpha[y,x]
    certainty=np.clip((np.minimum(wf,wb)-.02)*12.,0.,1.)*np.clip((energy-1250.)/9200.,0.,1.)
    certainty*=1./(1.+error/540.)
    update=(observed-prior)
    # Foreground-to-background contrast is valuable for thin dark hairs.
    # Keep supported wisps. Avoid bringing real wall lines into clear space.
    weight=.82*certainty*np.minimum(1.,prior*6.+.1)
    bounded=np.clip(update,-.36,.32)
    out=alpha.copy()
    out[y,x]=np.clip(prior+weight*bounded,0.,1.)
    out[out<.008]=0.;out[out>.995]=1.
    return out
