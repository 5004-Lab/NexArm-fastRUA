"""Resolve placement from a visible inner boundary and registered rim depth."""
import cv2
import numpy as np

from .run_evidence import full_mask, measure_region, same_region


def mouth_pairs(bodies, openings):
    """Associate a visible hole with its own silhouette, excluding unrelated holes."""
    pairs = []
    for body in bodies:
        binary = body.mask.astype(np.uint8)
        pixels = cv2.findNonZero(binary)
        if pixels is None:
            continue
        footprint = np.zeros_like(binary)
        cv2.fillConvexPoly(footprint, cv2.convexHull(pixels), 1)
        area = int(footprint.sum())
        for mouth in openings:
            mask = mouth.mask
            count = int(mask.sum())
            if count < max(120, .045*area) or count > .85*area:
                continue
            if np.count_nonzero(mask & footprint) < .93*count:
                continue
            edge = cv2.dilate(mask.astype(np.uint8), np.ones((7,7), np.uint8)).astype(bool) & ~mask
            if np.count_nonzero(edge & body.mask) >= .60*np.count_nonzero(edge):
                pairs.append((body, mouth))
    return pairs


def rim_position(frame, transform, body, mouth):
    # Interior depth belongs to the inner wall or bottom. Measure the material
    # immediately outside the opening and project the inner edge at rim height.
    if not full_mask(mouth.mask):
        return None
    binary = mouth.mask.astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = max(contours, key=cv2.contourArea)
    if cv2.contourArea(boundary) < .90*binary.sum():
        return None
    x0, y0, w, h = cv2.boundingRect(boundary)
    radius = int(np.clip(round(min(w,h)*.08), 3, 9))
    ring = cv2.dilate(binary, np.ones((2*radius+1,)*2, np.uint8)).astype(bool)
    ring &= body.mask & ~mouth.mask
    depth = frame.depth
    v, u = np.where(ring & np.isfinite(depth) & (depth > .08) & (depth < 1.))
    if len(u) < 60:
        return None
    k = frame.metadata['intrinsics']
    def rays(x, y):
        return np.c_[(x-k['ppx'])/k['fx'], (y-k['ppy'])/k['fy'], np.ones(len(x))] @ transform[:3,:3].T
    camera = transform[:3,3]
    z = camera[2] + depth[v,u]*rays(u,v)[:,2]
    height = np.percentile(z, 70)
    support = abs(z-height) <= .005
    if support.sum() < max(60, .48*len(z)):
        return None
    # Reject a single small patch of depth on an otherwise missing boundary.
    angles = np.arctan2(v[support]-y0-h/2, u[support]-x0-w/2)
    sectors = np.histogram(angles, bins=8, range=(-np.pi,np.pi))[0]
    if np.count_nonzero(sectors >= 6) < 3:
        return None
    top = float(np.median(z[support]))
    directions = rays(*boundary[:,0,:].T)
    if np.any(abs(directions[:,2]) < .05):
        return None
    distance = (top-camera[2])/directions[:,2]
    if not np.all((distance > .08) & (distance < 1)):
        return None
    xy = (camera + directions*distance[:,None])[:,:2].astype(np.float32)
    outline = cv2.approxPolyDP(xy, .0008, True).reshape(-1,2)
    moment = cv2.moments(outline)
    if len(outline) < 3 or moment['m00'] <= 0:
        return None
    center = [moment['m10']/moment['m00'], moment['m01']/moment['m00']]
    radius_m = cv2.pointPolygonTest(outline, tuple(center), True)
    if radius_m <= .005:
        return None
    result = dict(center=[*center,top], top_z=top, opening_xy=outline.tolist(),
                  inner_rim=True, center_clearance_m=float(radius_m))
    return result, int(support.sum()), min(float(body.score),float(mouth.score)), body


def placement(sam, frame, transform, bodies, observed_outline, *, sources=(), anchor=None):
    """Resolve placement before ranking grasps and re-use the same rule with a load."""
    if not bodies:
        return None, [], []
    shared = any(np.count_nonzero(b.mask & s.mask) > .70*min(b.mask.sum(),s.mask.sum())
                 for b in bodies for s in sources)
    require_rim = anchor is not None and anchor.get('inner_rim',False)
    match = None if require_rim else measure_region(frame,transform,bodies,observed_outline,anchor)
    if match and not shared and not any(not full_mask(b.mask) for b in bodies):
        return match, bodies, []
    mouths = sam.segment(frame.rgb, text='opening', min_score=.6)
    pairs = mouth_pairs(bodies,mouths)
    if not pairs:
        return match, bodies, []
    candidates = []
    for body, mouth in pairs:
        item = rim_position(frame,transform,body,mouth)
        if item and same_region(anchor,item[0]):
            gap = 0. if anchor is None else np.linalg.norm(np.subtract(anchor['center'][:2],item[0]['center'][:2]))
            candidates.append((gap,-item[2],item,mouth))
    if not candidates:
        return None, [b for b,_ in pairs], [m for _,m in pairs]
    _,_,item,mouth = min(candidates, key=lambda row:row[:2])
    return item, [item[3]], [mouth]
