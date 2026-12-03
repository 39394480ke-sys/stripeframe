"""Variable-width stripe portrait; dimensions are millimetres, STL units are mm."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.affinity import scale
import trimesh


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', nargs='?', type=Path)
    p.add_argument('--output', type=Path, required=True)
    for name, default in [('width',60),('height',75),('margin',2),('pitch',.8),
                          ('dy',.2),('w-min',.2),('g-min',.15),('gamma',1.8),
                          ('t-white',.06),('min-run',1),('sigma',1),
                          ('base-thickness',1.12),('line-height',.16),
                          ('first-layer',.20),('pixels-per-mm',20),
                          ('low-percentile',1),('high-percentile',99),
                          ('clahe-clip',2)]:
        p.add_argument('--'+name, type=float, default=default)
    p.add_argument('--clahe-grid', type=int, default=8)
    p.add_argument('--cap-steps', type=int, default=20)
    p.add_argument('--edge-tip-width', type=float, help='Common diameter of outer portrait caps (mm)')
    p.add_argument('--edge-blend', type=float, default=1.0, help='Outer tip transition length (mm)')
    for flag in ['clahe','invert','facedown','calibration']:
        p.add_argument('--'+flag, action='store_true')
    p.add_argument('--calibration-pitches', type=float, nargs='+', default=[.7,.8,.9,1.0])
    p.add_argument('--calibration-block-width', type=float, default=6)
    return p


def validate(a):
    positive = ['width','height','pitch','dy','w_min','gamma','min_run',
                'base_thickness','line_height','first_layer','pixels_per_mm','clahe_clip']
    if any(not math.isfinite(v) for v in vars(a).values() if isinstance(v,float)):
        raise ValueError('All numerical parameters must be finite.')
    if any(getattr(a,k)<=0 for k in positive):
        raise ValueError('Sizes, gamma and sampling parameters must be positive.')
    if a.g_min < .12 or a.w_min > a.pitch-a.g_min:
        raise ValueError('Require g_min >= 0.12 and w_min <= pitch-g_min.')
    if a.edge_tip_width is not None and (a.calibration or a.edge_blend <= 0 or
                                         not a.w_min <= a.edge_tip_width <= a.pitch-a.g_min):
        raise ValueError('Edge tips require portrait mode, printable width and positive blend length.')
    if a.margin < (a.pitch-a.g_min)/2 or a.width < a.pitch:
        raise ValueError('Margin must contain round caps; width must contain one pitch.')
    if not 0<=a.t_white<=1 or a.sigma<0 or a.pixels_per_mm<10:
        raise ValueError('Require t_white in [0,1], sigma >= 0, preview >= 10 px/mm.')
    if not 0<=a.low_percentile<a.high_percentile<=100 or a.cap_steps<4 or a.clahe_grid<1:
        raise ValueError('Invalid percentiles, cap steps or CLAHE grid.')
    if a.calibration and a.facedown:
        raise ValueError('Calibration is upright only, because labels are embossed.')
    if a.calibration and (a.calibration_block_width<=0 or any(
            not math.isfinite(p) or p-a.g_min<a.w_min for p in a.calibration_pitches)):
        raise ValueError('Invalid calibration block width or pitches.')
    if not a.calibration and a.image is None:
        raise ValueError('Provide an image or --calibration.')


def preprocess(a):
    size = (round(a.width*a.pixels_per_mm), round(a.height*a.pixels_per_mm))
    with Image.open(a.image) as im:
        im = ImageOps.exif_transpose(im).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white'); bg.alpha_composite(im)
        original = ImageOps.fit(bg.convert('L'),size,method=Image.Resampling.LANCZOS)
    data = np.asarray(original,dtype=float)/255
    lo,hi = np.percentile(data,[a.low_percentile,a.high_percentile])
    # Constant images retain their luminance; no division by zero.
    if hi>lo:
        data = np.clip((data-lo)/(hi-lo),0,1)
    if a.clahe:
        import cv2
        data = cv2.createCLAHE(a.clahe_clip,(a.clahe_grid,a.clahe_grid)).apply(
            np.uint8(np.round(data*255))).astype(float)/255
    if a.invert:
        data = 1-data
    return original, data, {'low':float(lo),'high':float(hi),'constant':bool(hi==lo)}


def area_resample(data, edges, axis):
    """Exact integral of piecewise-constant pixels at fractional rectangle edges."""
    values = np.moveaxis(data,axis,0)
    integ = np.concatenate([np.zeros_like(values[:1]),np.cumsum(values,axis=0)],axis=0)
    e = np.clip(edges,0,len(values)); i = np.minimum(e.astype(int),len(values)-1)
    f = (e-i).reshape((-1,)+(1,)*(values.ndim-1))
    at = integ[i]+f*values[i]
    result = np.diff(at,axis=0)/np.diff(e).reshape((-1,)+(1,)*(values.ndim-1))
    return np.moveaxis(result,0,axis)


def runs(mask):
    cuts = np.r_[0,np.flatnonzero(mask[1:]!=mask[:-1])+1,len(mask)]
    return [(int(s),int(e),bool(mask[s])) for s,e in zip(cuts[:-1],cuts[1:])]


def widths(dark,a,pitch):
    # Integral subtraction may exceed [0, 1] by floating-point roundoff.
    dark = np.clip(dark, 0.0, 1.0)
    w = a.w_min+(pitch-a.g_min-a.w_min)*dark**a.gamma
    if a.sigma:
        r = math.ceil(4*a.sigma); x = np.arange(-r,r+1)
        kernel = np.exp(-.5*(x/a.sigma)**2); kernel /= kernel.sum()
        w = np.convolve(np.pad(w,r,mode='edge'),kernel,mode='valid')
    return np.clip(w,a.w_min,pitch-a.g_min)


def stripe_polygons(x, edges, dark, a, pitch):
    w = widths(dark,a,pitch)
    mask = dark>=a.t_white
    # Fill short white gaps (including edge gaps), then delete short black islands.
    for s,e,on in runs(mask):
        if not on and edges[e]-edges[s]<a.min_run-1e-9:
            mask[s:e]=True
    for s,e,on in runs(mask):
        if on and edges[e]-edges[s]<a.min_run-1e-9:
            mask[s:e]=False
    polygons=[]
    mid = (edges[:-1]+edges[1:])/2
    for s,e,on in runs(mask):
        if not on: continue
        y = np.r_[edges[s],mid[s:e],edges[e]]
        ww = np.r_[w[s],w[s:e],w[e-1]]
        if a.edge_tip_width is not None:
            # Short edge runs keep their interior highlight cap at its original width.
            distance = np.full_like(y, np.inf)
            if s == 0:
                distance = y-y[0]
            if e == len(w):
                distance = np.minimum(distance, y[-1]-y)
            t = np.minimum(distance/min(a.edge_blend, y[-1]-y[0]), 1)
            weight = (1-t)**2 * (1+2*t)
            ww += (a.edge_tip_width-ww)*weight
            w[s:e] = ww[1:-1]
        left = [(x-v/2,t) for t,v in zip(y,ww)]
        right = [(x+v/2,t) for t,v in zip(y[::-1],ww[::-1])]
        top = [(x+ww[-1]/2*np.cos(t),y[-1]+ww[-1]/2*np.sin(t))
               for t in np.linspace(np.pi,0,a.cap_steps+1)[1:-1]]
        bottom = [(x+ww[0]/2*np.cos(t),y[0]+ww[0]/2*np.sin(t))
                  for t in np.linspace(0,-np.pi,a.cap_steps+1)[1:-1]]
        poly = Polygon(left+top+right+bottom)
        if not poly.is_valid or not poly.exterior.is_simple or poly.area<=0:
            raise ValueError('Non-simple stripe polygon; refusing automatic repair.')
        polygons.append(poly)
    return polygons, np.where(mask,w,0), sum(not on for _,_,on in runs(mask))


def portrait(a):
    original,data,levels = preprocess(a)
    n = math.floor(a.width/a.pitch+1e-9)
    xe = np.arange(n+1)*a.pitch
    ye = np.r_[np.arange(0,a.height,a.dy),a.height]
    # Image rows run down; model Y runs up. Use rectangle integration, not pixels.
    sampled = area_resample(data[::-1],xe/a.width*data.shape[1],1)
    sampled = area_resample(sampled,ye/a.height*data.shape[0],0)
    polys=[]; ws=[]; breaks=0
    for i in range(n):
        pp,w,b = stripe_polygons(a.margin+(i+.5)*a.pitch,ye+a.margin,1-sampled[:,i],a,a.pitch)
        polys.extend(pp); ws.extend(w); breaks+=b
    return polys,np.array(ws),breaks,n,original,levels,[],a.width+2*a.margin,a.height+2*a.margin


# Small embedded pixel font: deterministic raised labels without platform font dependencies.
FONT = {'0':['111','101','101','101','111'],'1':['010','110','010','010','111'],
 '2':['111','001','111','100','111'],'3':['111','001','111','001','111'],
 '4':['101','101','111','001','001'],'5':['111','100','111','001','111'],
 '6':['111','100','111','101','111'],'7':['111','001','010','010','010'],
 '8':['111','101','111','101','111'],'9':['111','101','111','001','111'],
 '.':['000','000','000','000','010']}


def label(text,x,y,pixel=.24):
    cells=[]
    for k,ch in enumerate(text):
        for row,bits in enumerate(FONT[ch]):
            for col,bit in enumerate(bits):
                if bit=='1':
                    xx=x+(k*4+col)*pixel; yy=y+(4-row)*pixel
                    cells.append(box(xx,yy,xx+pixel+.001,yy+pixel+.001))
    return unary_union(cells).simplify(1e-8, preserve_topology=True)


def calibration(a):
    bw=a.calibration_block_width; W=14+11*bw; H=10+10*len(a.calibration_pitches)
    polys=[]; ws=[]; labels=[]; breaks=0; count=0
    reference=Image.new('L',(round(W*a.pixels_per_mm),round(H*a.pixels_per_mm)),255)
    draw=ImageDraw.Draw(reference)
    for j in range(11): labels.append(label(str(j*10),12+j*bw,H-5))
    for r,pitch in enumerate(a.calibration_pitches):
        y=H-13-r*10
        labels.append(label(f'{pitch:.1f}',2,y+2))
        for j in range(11):
            x=12+j*bw; n=math.floor(bw/pitch); count+=n
            edges=np.r_[np.arange(0,6,a.dy),6]+y
            for i in range(n):
                pp,w,b=stripe_polygons(x+(i+.5)*pitch,edges,np.full(len(edges)-1,j/10),a,pitch)
                polys.extend(pp); ws.extend(w); breaks+=b
            draw.rectangle((x*a.pixels_per_mm,(H-y-6)*a.pixels_per_mm,
                            (x+bw)*a.pixels_per_mm,(H-y)*a.pixels_per_mm),fill=round(255*(1-j/10)))
    return polys,np.array(ws),breaks,count,reference,{},labels,W,H


def extrude(poly,height,z):
    mesh=trimesh.creation.extrude_polygon(poly,height,engine='earcut')
    mesh.apply_translation([0,0,z]); return mesh


def pieces(geom):
    return [geom] if geom.geom_type=='Polygon' else list(geom.geoms)


def render(polys,W,H,ppm,labels=()):
    # Supersampling preserves fine widths in the raster preview.
    s=ppm*2; im=Image.new('RGB',(round(W*s),round(H*s)),'white'); d=ImageDraw.Draw(im)
    for poly in polys:
        d.polygon([(x*s,(H-y)*s) for x,y in poly.exterior.coords],fill='black')
    for label_geom in labels:
        for poly in pieces(label_geom):
            d.polygon([(x*s,(H-y)*s) for x,y in poly.exterior.coords],fill='#aaaaaa')
            for hole in poly.interiors:
                d.polygon([(x*s,(H-y)*s) for x,y in hole.coords],fill='white')
    return im.resize((round(W*ppm),round(H*ppm)),Image.Resampling.LANCZOS)


def main(argv=None):
    a=parser().parse_args(argv); validate(a)
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError('Output directory is not empty; choose a new directory to preserve originals.')
    polys,ws,breaks,n,original,levels,labels,W,H = calibration(a) if a.calibration else portrait(a)
    if not polys:
        raise ValueError('No black segments survive; an empty lines.stl cannot be watertight.')
    # STRtree nearest neighbour excluding itself measures ALL segments, including same-line gaps.
    tree=shapely.STRtree(polys)
    _, distances=tree.query_nearest(polys,exclusive=True,return_distance=True)
    gap=float(distances.min()) if len(distances) else None
    if gap is not None and gap<a.g_min-1e-9:
        raise ValueError(f'Actual gap {gap:.9f} < requested {a.g_min}; no relaxation applied.')
    front_polys=polys
    if a.facedown: polys=[scale(p,xfact=-1,yfact=1,origin=(W/2,0)) for p in polys]
    panel=box(0,0,W,H)
    if any(not panel.covers(p) for p in polys): raise ValueError('Stripe extends beyond the base.')
    black=unary_union(polys)
    lh=a.first_layer if a.facedown else a.line_height
    z=0 if a.facedown else a.base_thickness
    lines=trimesh.util.concatenate([extrude(p,lh,z) for p in polys])
    if a.facedown:
        # Exact recesses: lower white complement + continuous upper backing, union removes internal faces.
        lower=[extrude(p,lh,0) for p in pieces(panel.difference(black))]
        base=trimesh.boolean.union(lower+[extrude(panel,a.base_thickness,lh)],engine='manifold')
    else:
        base=extrude(panel,a.base_thickness,0)
        if labels:
            base=trimesh.boolean.union([base]+[extrude(p,a.line_height,a.base_thickness)
                                      for g in labels for p in pieces(g)],engine='manifold')
    a.output.mkdir(parents=True,exist_ok=True)
    mesh_stats={}
    for name,mesh in [('base',base),('lines',lines)]:
        if not mesh.is_watertight or not mesh.is_volume: raise ValueError(f'{name} is not a closed positive solid.')
        path=a.output/(name+'.stl'); mesh.export(path)
        loaded=trimesh.load_mesh(path)
        if not loaded.is_watertight or not loaded.is_volume: raise ValueError(f'{name} STL round-trip failed.')
        mesh_stats[name]={'watertight':bool(loaded.is_watertight),'is_volume':bool(loaded.is_volume),
                          'bounds':loaded.bounds.tolist(),'volume_mm3':float(loaded.volume),'faces':len(loaded.faces)}
    preview=render(front_polys,W,H,a.pixels_per_mm,labels); preview.save(a.output/'preview.png')
    if a.facedown: render(polys,W,H,a.pixels_per_mm).save(a.output/'print_orientation.png')
    reference=Image.new('RGB',preview.size,'white')
    reference.paste(original.convert('RGB'),(0,0) if a.calibration else (round(a.margin*a.pixels_per_mm),)*2)
    comparison=Image.new('RGB',(preview.width*2,preview.height),'white')
    comparison.paste(reference,(0,0)); comparison.paste(preview,(preview.width,0))
    comparison.save(a.output/'comparison.png')
    positive=ws[ws>0]; hist,edges=np.histogram(positive,bins=np.linspace(a.w_min,max(a.pitch,max(a.calibration_pitches) if a.calibration else a.pitch)-a.g_min,11))
    stats={'stripe_centers':n,'polygon_segments':len(polys),'white_runs':breaks,
           'zero_width_samples':int((ws==0).sum()),'width_min_mm':float(positive.min()),
           'width_max_mm':float(positive.max()),'width_histogram':{'counts':hist.tolist(),'edges_mm':edges.tolist()},
           'actual_min_gap_mm':gap,'gap_pass':gap is None or gap>=a.g_min-1e-9,
           'gap_numeric_tolerance_mm':1e-9,'meshes':mesh_stats}
    report={'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            'statistics':stats,'levels':levels,'card_size_mm':[W,H],
            'versions':{'python':sys.version,'numpy':np.__version__,'shapely':shapely.__version__,'trimesh':trimesh.__version__},
            'limitations':['Facedown uses both white and black in the first layer; configure multi-material printing.'] if a.facedown else []}
    (a.output/'params.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    try: main()
    except (ValueError,ImportError) as exc: sys.exit(f'ERROR: {exc}')




