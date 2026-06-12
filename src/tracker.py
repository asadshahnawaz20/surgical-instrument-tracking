import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter


def iou_batch(bb_test, bb_gt):
    bb_gt   = np.expand_dims(bb_gt,   0)
    bb_test = np.expand_dims(bb_test, 1)
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w   = np.maximum(0., xx2 - xx1)
    h   = np.maximum(0., yy2 - yy1)
    inter = w * h
    area_test = (bb_test[...,2]-bb_test[...,0])*(bb_test[...,3]-bb_test[...,1])
    area_gt   = (bb_gt[...,2]-bb_gt[...,0])*(bb_gt[...,3]-bb_gt[...,1])
    return inter / np.maximum(area_test + area_gt - inter, 1e-6)


def mask_to_boxes(mask, min_area=200):
    """Convert binary mask to [x1,y1,x2,y2,score] boxes via connected components."""
    import cv2
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8)
    boxes = []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x1 = stats[label, cv2.CC_STAT_LEFT]
        y1 = stats[label, cv2.CC_STAT_TOP]
        w  = stats[label, cv2.CC_STAT_WIDTH]
        h  = stats[label, cv2.CC_STAT_HEIGHT]
        score = float(area) / (mask.shape[0] * mask.shape[1])
        boxes.append([x1, y1, x1+w, y1+h, score])
    return np.array(boxes, dtype=np.float32) if boxes \
           else np.empty((0, 5), dtype=np.float32)


class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.eye(7)
        for i in range(4): self.kf.F[i, i+3] = 1
        self.kf.H = np.eye(4, 7)
        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P         *= 10.
        self.kf.Q[-1,-1]  *= 0.01
        self.kf.Q[4:,4:]  *= 0.01
        cx = (bbox[0]+bbox[2])/2; cy = (bbox[1]+bbox[3])/2
        w  = bbox[2]-bbox[0];     h  = bbox[3]-bbox[1]
        self.kf.x[:4] = np.array([[cx],[cy],[w*h],[w/max(h,1e-6)]])
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.hits = self.hit_streak = self.age = self.time_since_update = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1; self.hit_streak += 1
        cx=(bbox[0]+bbox[2])/2; cy=(bbox[1]+bbox[3])/2
        w=bbox[2]-bbox[0];      h=bbox[3]-bbox[1]
        self.kf.update(np.array([[cx],[cy],[w*h],[w/max(h,1e-6)]]))

    def predict(self):
        if self.kf.x[6]+self.kf.x[2] <= 0: self.kf.x[6] = 0.
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0: self.hit_streak = 0
        self.time_since_update += 1
        z = self.kf.x.flatten()
        w = np.sqrt(max(z[2]*z[3], 0))
        h = z[2]/w if w > 0 else 0
        return np.array([[z[0]-w/2, z[1]-h/2, z[0]+w/2, z[1]+h/2]])

    def get_state(self):
        z = self.kf.x.flatten()
        w = np.sqrt(max(z[2]*z[3], 0))
        h = z[2]/w if w > 0 else 0
        return np.array([[z[0]-w/2, z[1]-h/2, z[0]+w/2, z[1]+h/2]])


class SORTTracker:
    """SORT: Simple Online and Realtime Tracking."""

    def __init__(self, max_age=5, min_hits=2, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0

    def update(self, detections):
        self.frame_count += 1
        predicted = []
        to_del = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            if np.any(np.isnan(pos)): to_del.append(t)
            else: predicted.append(pos)
        for t in reversed(to_del): self.trackers.pop(t)
        predicted = np.array(predicted)

        matched, unmatched_dets, _ = self._associate(detections, predicted)
        for d, t in matched:
            self.trackers[t].update(detections[d, :4])
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[d, :4]))
        self.trackers = [t for t in self.trackers
                         if t.time_since_update <= self.max_age]

        results = []
        for trk in self.trackers:
            if trk.time_since_update < 1 and \
               (trk.hit_streak >= self.min_hits or
                self.frame_count <= self.min_hits):
                box = trk.get_state()[0]
                results.append([*box, trk.id])
        return np.array(results, dtype=np.float32) \
               if results else np.empty((0, 5))

    def _associate(self, dets, trks):
        if len(trks) == 0:
            return [], list(range(len(dets))), []
        if len(dets) == 0:
            return [], [], list(range(len(trks)))
        iou_mat = iou_batch(dets[:, :4], trks)
        row, col = linear_sum_assignment(-iou_mat)
        matched, unmatched_dets, unmatched_trks = [], [], []
        for d in range(len(dets)):
            if d not in row: unmatched_dets.append(d)
        for t in range(len(trks)):
            if t not in col: unmatched_trks.append(t)
        for r, c in zip(row, col):
            if iou_mat[r, c] >= self.iou_threshold: matched.append([r, c])
            else:
                unmatched_dets.append(r)
                unmatched_trks.append(c)
        return matched, unmatched_dets, unmatched_trks