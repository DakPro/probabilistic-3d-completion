import glob
from pathlib import Path
import open3d as o3d, numpy as np
import numpy as np, open3d as o3d

def view_dir_cam(az, el, r):
    return r * np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])

def self_occlusion(pts, cam):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    r = np.linalg.norm(cam)
    _, idx = pcd.hidden_point_removal(cam, radius=r * 100)
    return np.asarray(idx)

def occluded_by_sphere(pts, cam, center, rad):
    d = pts - cam                                  
    f = cam - center
    a = (d * d).sum(1)
    b = 2 * (d @ f)
    c = f @ f - rad**2
    disc = b*b - 4*a*c
    ok = disc > 0
    sq = np.sqrt(np.where(ok, disc, 0))
    t1, t2 = (-b - sq) / (2*a), (-b + sq) / (2*a)
    return ok & (t1 < 1) & (t2 > 0)               

def occluded_by_box(pts, cam, lo, hi):
    d = pts - cam
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t1, t2 = (lo - cam) / d, (hi - cam) / d
    tmin = np.minimum(t1, t2).max(1)
    tmax = np.maximum(t1, t2).min(1)
    return (tmax > np.maximum(tmin, 0)) & (tmin < 1)

def sample_partial(pts, n_views=(5, 10), n_occ=(2, 5), vis_range=(0.25,0.4),seed=0):
    np.random.seed(seed)
    # resample until visibility is acceptable
    for _ in range(20):
        visible = np.zeros(len(pts), bool)
        for _ in range(np.random.randint(n_views[0], n_views[1] + 1)):
            az = np.random.uniform(0, 2*np.pi)
            el = np.random.uniform(-0.35, 1.05)
            cam = view_dir_cam(az, el, np.random.uniform(1.8, 3.0))
            vis = np.zeros(len(pts), bool)
            vis[self_occlusion(pts, cam)] = True
            for _ in range(np.random.randint(n_occ[0], n_occ[1] + 1)):
                # place occluder partway along the camera->center line, with jitter
                s = np.random.uniform(0.3, 0.7)
                center = cam * (1 - s) + np.random.normal(0, 0.25, 3)
                if np.random.rand() < 0.5:
                    vis &= ~occluded_by_sphere(pts, cam, center, np.random.uniform(0.1, 0.35))
                else:
                    half = np.random.uniform(0.08, 0.3, 3)
                    vis &= ~occluded_by_box(pts, cam, center - half, center + half)
            visible |= vis
        tmp_vis=visible.mean()
        if  vis_range[1] >= tmp_vis and tmp_vis >= vis_range[0]:
            return visible
    return visible

from multiprocessing import Pool

def process(f):
    #turn path into Path
    path = Path(f)

    #make new path
    new_path = path.parent.parent.parent.parent/"Occluded"/path.parent.parent.name/path.parent.name/path.name

    #if we already have the file we don't recompute (allows re running without re computation)
    if new_path.exists():
        return
    try:
        #loads data
        data = np.load(path, allow_pickle=False)
    except:
        #in case we have a corrput/ cannot read file
        print(f"Could not read file {path}") 
        return
    #takes normals and points
    pts = data["points"].astype(np.float32)
    nrm = data["normals"].astype(np.float32)

    #find occlusions
    vis = sample_partial(pts, seed=hash(f) % 2**32)

    #make sure new path exists
    new_path.parent.mkdir(parents=True, exist_ok=True)

    #save file
    np.savez_compressed(new_path, points=pts[vis], normals=nrm[vis],
                        loc=data["loc"], scale=data["scale"])

if __name__ == "__main__":
    files = glob.glob("data/ShapeNet/**/*.npz", recursive=True)
    one = len(files)//1000
    with Pool() as p:
        for i, _ in enumerate(p.imap_unordered(process, files, chunksize=16)):
            if i%one==0:
                print(f"{(i//one)/10}% done")
