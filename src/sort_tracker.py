import numpy as np
from filterpy.kalman import KalmanFilter

def iou(bb_test, bb_gt):
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)

    wh = w * h
    return wh / ((bb_test[2]-bb_test[0])*(bb_test[3]-bb_test[1])
                 + (bb_gt[2]-bb_gt[0])*(bb_gt[3]-bb_gt[1]) - wh)


class KalmanBoxTracker:

    count = 0

    def __init__(self, bbox):

        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        self.kf.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1]
        ])

        self.kf.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0]
        ])

        self.kf.R[2:,2:] *= 10.
        self.kf.P[4:,4:] *= 1000.
        self.kf.P *= 10.

        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01

        self.kf.x[:4] = bbox.reshape((4,1))

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1

        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):

        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1

        self.kf.update(bbox)

    def predict(self):

        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1
        self.history.append(self.kf.x)

        return self.history[-1]

    def get_state(self):

        return self.kf.x[:4].reshape((4,))


class Sort:

    def __init__(self, max_age=10, min_hits=1, iou_threshold=0.3):

        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.trackers = []
        self.frame_count = 0

    def update(self, dets=np.empty((0,5))):

        self.frame_count += 1

        ret = []
        to_del = []
        trks = np.zeros((len(self.trackers), 5))

        for t, trk in enumerate(trks):

            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]

            if np.any(np.isnan(pos)):
                to_del.append(t)

        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))

        for t in reversed(to_del):
            self.trackers.pop(t)

        matched = []
        unmatched_dets = list(range(len(dets)))
        unmatched_trks = list(range(len(trks)))

        for d, det in enumerate(dets):
            best_iou = 0
            best_t = -1

            for t, trk in enumerate(trks):

                i = iou(det, trk)

                if i > best_iou:
                    best_iou = i
                    best_t = t

            if best_iou > self.iou_threshold:
                matched.append((d, best_t))

                if d in unmatched_dets:
                    unmatched_dets.remove(d)

                if best_t in unmatched_trks:
                    unmatched_trks.remove(best_t)

            else:
                unmatched_dets.append(d)

        for t, trk in enumerate(trks):
            if t not in unmatched_trks:
                trk = trk.predict()
                ret.append(np.concatenate((trk, [trk.id])).reshape(1,-1)) 

        return np.concatenate(ret)  
