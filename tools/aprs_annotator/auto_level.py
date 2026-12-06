"""Estimate scene vertical from perspective line planes, independently per ERP."""
import cv2
import numpy as np
from memory.projection import erp_to_perspective


def estimate_vertical(panorama):
    normals, weights, views = [], [], []
    detector = cv2.createLineSegmentDetector()
    for yaw in range(-180, 180, 45):
        rgb, mx, my = erp_to_perspective(panorama, yaw, 0, 800, 800, 90, 90)
        lines = detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
        if lines is None:
            continue
        for x0, y0, x1, y1 in lines.reshape(-1, 4):
            length = np.hypot(x1-x0, y1-y0)
            if length < 50 or abs(y1-y0) < abs(x1-x0) * .65:
                continue
            rays = []
            for x, y in ((x0,y0), (x1,y1)):
                ix, iy = np.clip(int(round(x)),0,799), np.clip(int(round(y)),0,799)
                lon = ((float(mx[iy,ix])+.5)/panorama.shape[1]-.5)*2*np.pi
                lat = (.5-(float(my[iy,ix])+.5)/panorama.shape[0])*np.pi
                rays.append([np.cos(lat)*np.sin(lon), -np.sin(lat), np.cos(lat)*np.cos(lon)])
            n = np.cross(*rays)
            n /= np.linalg.norm(n)
            normals.append(n); weights.append(min(length, 200)); views.append(yaw)
    if len(normals) < 12:
        return {'status':'review', 'reason':'insufficient_structure', 'line_count':len(normals)}
    n, w = np.array(normals), np.array(weights)
    rng = np.random.default_rng(0)
    best = None
    for _ in range(3000):
        a,b = rng.choice(len(n), 2, replace=False)
        up = np.cross(n[a],n[b])
        if np.linalg.norm(up) < .1:
            continue
        up /= np.linalg.norm(up)
        if up[1] > 0: up = -up
        if -up[1] < np.cos(np.deg2rad(55)): continue
        mask = np.abs(n @ up) < np.sin(np.deg2rad(2))
        score = w[mask].sum()
        if best is None or score > best[0]: best = score, mask
    if best is None:
        return {'status':'review','reason':'no_vertical_consensus'}
    mask = best[1]
    for _ in range(3):
        _,_,vt = np.linalg.svd(n[mask]*np.sqrt(w[mask,None]), full_matrices=False)
        up = vt[-1]
        if up[1]>0: up=-up
        mask = np.abs(n@up)<np.sin(np.deg2rad(2))
    residual = np.rad2deg(np.arcsin(np.clip(np.abs(n[mask]@up),0,1)))
    confidence = float(w[mask].sum()/w.sum())
    coverage = len(set(np.array(views)[mask]))
    tilt = float(np.rad2deg(np.arccos(np.clip(-up[1],-1,1))))
    v = np.cross(up,[0,-1,0]); c = -up[1]
    k = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    matrix = np.eye(3)+k+k@k/(1+c)
    reliable = mask.sum()>=12 and confidence>=.35 and coverage>=3 and np.median(residual)<1
    return {'status':'accepted' if reliable else 'review', 'reason':None if reliable else 'weak_consensus',
            'fitted_scene_up_original':up.tolist(), 'old_to_leveled_rotation_matrix':matrix.tolist(),
            'tilt_deg':tilt, 'residual_median_deg':float(np.median(residual)),
            'confidence':confidence, 'inlier_count':int(mask.sum()), 'line_count':len(n),
            'view_coverage':coverage, 'resampled':tilt>.25}
