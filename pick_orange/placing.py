"""Put a held orange down on a free spot of the plate, using only the front image, the joints and the commands so far.

look()  finds the plate and the oranges by colour while the hand is away from the plate. The front camera sits a little
        differently in every episode, so the image is first aligned to a reference image by the table's wood grain. One
        fixed map then turns pixels into table positions. The last good view is kept.
act()   if something is held and the answer opens the gripper within the next 25 rows, checks the planned opening point.
        Inside the plate and clear of the other oranges, the answer is left alone. Otherwise it is replaced by: up, over
        the nearest free spot, down, open, up. The policy continues from there.

Simulator only: data/place_map.npz (pixel -> table, and the key points of the reference image) was fitted on simulator
images. A real camera needs its own calibration, and the colour limits, plate height and orange size measured again.
Distances are in cm.
"""

from __future__ import annotations

import cv2
import numpy as np

from pick_orange.kinematics import DATA, Kinematics
from pick_orange.teacher import HOLD, HORIZON, RELEASE_STEP, RELEASE_TO

PLATE_Z = 92.0               # height of the plate's origin
NEAR = 18.0                  # only openings this close to the plate centre are placements
AWAY = 13.0                  # the hand must be this far from the plate centre for a view to count
KEEP_R, KEEP_GAP = 7.0, 4.0  # left alone: this close to the centre and this far from every orange
FREE_R, FREE_GAP = 5.0, 5.5  # a chosen spot: the same two distances
Z_OVER, Z_DOWN = 10.0, 6.0   # grasp point above PLATE_Z while crossing the plate and when opening
V_MOVE, V_DOWN = 0.33, 0.25  # per row (20 and 15 cm/s)
LIMIT = 97.0                 # joint range used, of +-100
SETTLE, RETREAT = 5, 16      # rows the arm waits before the gripper opens, and rows it takes to go back up

K3, K9, K15 = (np.ones((n, n), np.uint8) for n in (3, 9, 15))


def masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """oranges, plate (white and blue), robot (yellow)"""
    hsv = cv2.cvtColor(cv2.medianBlur(bgr, 5), cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(int) for i in range(3))
    orange = cv2.morphologyEx(((h < 17) & (s > 185) & (v > 70)).astype(np.uint8), cv2.MORPH_CLOSE, K9)
    plate = (((s < 60) & (v > 100)) | ((h > 90) & (h < 135) & (s > 50))).astype(np.uint8)
    plate[:110] = 0  # above the table
    plate = cv2.morphologyEx(cv2.morphologyEx(plate, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K15)
    return orange, plate, ((h >= 18) & (h < 36) & (s > 130)).astype(np.uint8)


def table_features(bgr: np.ndarray):
    """ORB key points of the bare table"""
    cover = cv2.dilate(np.clip(sum(masks(bgr)), 0, 1), np.ones((31, 31), np.uint8))
    bare = 255 * (1 - cover)
    bare[:40] = 0
    return cv2.ORB_create(3000, fastThreshold=5).detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bare)


def find_objects(bgr: np.ndarray):
    """pixel centres of the plate (None if it is not visible) and of the oranges"""
    orange, plate, _ = masks(bgr)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(plate)
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 4000:
        return None, []
    largest = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    edge = np.concatenate(cv2.findContours(largest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    hull = cv2.convexHull(edge)
    if len(hull) < 5:  # no ellipse can be fitted: whatever it is, not the plate
        return None, []
    oranges = []
    n, labels, stats, centres = cv2.connectedComponentsWithStats(orange)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 250:
            continue
        k = max(1, round(area / 1500))  # touching oranges make one blob
        if k == 1:
            oranges.append(centres[i])
        else:
            pixels = np.float32(np.argwhere(labels == i)[:, ::-1])
            cv2.setRNGSeed(0)
            oranges += list(cv2.kmeans(pixels, k, None, (3, 20, .1), 3, cv2.KMEANS_PP_CENTERS)[2])
    return cv2.fitEllipse(hull)[0], oranges


def project(homography: np.ndarray, points) -> np.ndarray:
    points = np.float64(points).reshape(1, -1, 2)
    return cv2.perspectiveTransform(points, homography)[0] if points.shape[1] else np.zeros((0, 2))


class PlateView:
    """front image -> positions of the plate centre and of the oranges in the plate, or None"""

    def __init__(self) -> None:
        z = np.load(DATA / "place_map.npz")
        self.points, self.descriptors, self.plate_map, self.orange_map = z["pts"], z["desc"], z["plate_map"], z["orange_map"]

    def __call__(self, rgb: np.ndarray):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        centre, oranges = find_objects(bgr)
        points, descriptors = table_features(bgr)
        if centre is None or descriptors is None:
            return None
        pairs = [p for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors, self.descriptors, k=2) if len(p) == 2]
        good = [a for a, b in pairs if a.distance < .75 * b.distance]
        if len(good) < 20:
            return None
        to_reference, inliers = cv2.findHomography(np.float32([points[g.queryIdx].pt for g in good]),
                                                   np.float32([self.points[g.trainIdx] for g in good]), cv2.RANSAC, 2.0)
        if to_reference is None or inliers.sum() < 15:
            return None
        plate = project(self.plate_map, project(to_reference, centre))[0]
        oranges = project(self.orange_map, project(to_reference, oranges))
        return plate, oranges[np.linalg.norm(oranges - plate, axis=1) < 11]


def free_spot(planned: np.ndarray, plate: np.ndarray, oranges: np.ndarray) -> np.ndarray:
    """the free spot nearest to the planned point; if there is none, the one with the widest gap"""
    g = np.arange(-FREE_R, FREE_R + .01, .5)
    spots = plate + np.array([(x, y) for x in g for y in g if x * x + y * y <= FREE_R ** 2])
    gap = np.linalg.norm(spots[:, None] - oranges[None], axis=2).min(1) if len(oranges) else np.full(len(spots), 99.)
    free = spots[gap >= FREE_GAP]
    return free[np.argmin(np.linalg.norm(free - planned, axis=1))] if len(free) else spots[int(np.argmax(gap))]


class FreeSpot:
    def __init__(self, kinematics: Kinematics) -> None:
        self.kinematics, self.view = kinematics, PlateView()
        self.reset()

    def reset(self) -> None:
        self.seen, self.path = None, np.zeros((0, 6))  # last good view; rows still to be sent

    def point(self, joints: np.ndarray) -> np.ndarray:
        return 100 * self.kinematics.grasp_point(joints)[0]

    def solve(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        """joints near `start` that put the grasp point at `goal` (wrist roll kept), None if out of reach"""
        q = np.array(start[:5], float)
        for _ in range(60):
            p = self.point(q)
            error = goal - p
            if np.linalg.norm(error) < .05:
                return q
            J = np.array([(self.point(q + .5 * np.eye(5)[j]) - p) / .5 for j in range(4)]).T
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), error)
            q[:4] = np.clip(q[:4] + np.clip(step, -8, 8), -LIMIT, LIMIT)
        return None

    def look(self, joints: np.ndarray, front: np.ndarray) -> None:
        view = self.view(front)
        if view is not None and np.linalg.norm(self.point(joints)[:2] - view[0]) > AWAY:
            self.seen = view

    def act(self, chunk: np.ndarray, joints: np.ndarray, last: np.ndarray | None) -> tuple[np.ndarray, dict | None]:
        """chunk: the answer about to be sent, last: the last command before this query. Returns the answer to send and,
        when a placement was checked, a record of it."""
        record = None
        if not len(self.path):
            record = self._plan(np.asarray(chunk, float), joints, last)
        if not len(self.path):
            return chunk, record
        now, self.path = self.path[:HORIZON], self.path[HORIZON:]
        sent = np.array(chunk)
        sent[:HORIZON], sent[HORIZON:] = now, now[-1]  # only the first HORIZON rows are executed
        return sent, record

    def _plan(self, chunk: np.ndarray, joints: np.ndarray, last: np.ndarray | None) -> dict | None:
        if last is None or self.seen is None or joints[5] - last[5] <= HOLD:
            return None
        opens = np.flatnonzero(chunk[:HORIZON, 5] > joints[5] - HOLD)  # the command no longer squeezes what is held
        if not len(opens):
            return None
        plate, oranges = self.seen
        row = chunk[opens[0]]
        planned = self.point(row)
        distance = float(np.linalg.norm(planned[:2] - plate))
        if distance > NEAR:
            return None
        gap = float(np.linalg.norm(oranges - planned[:2], axis=1).min()) if len(oranges) else 99.
        record = dict(from_centre=round(distance, 1), to_orange=round(gap, 1))
        if distance <= KEEP_R and gap >= KEEP_GAP:
            return record | dict(result="kept")

        goal = free_spot(planned[:2], plate, oranges)
        start, here, over = np.array(last[:5], float), self.point(last), PLATE_Z + Z_OVER
        up = self.solve(start, np.r_[here[:2], max(here[2], over)])  # straight up first, so that nothing is pushed
        above, down = (self.solve(row, np.r_[goal, z]) for z in (over, PLATE_Z + Z_DOWN))
        if up is None or above is None or down is None:
            return record | dict(result="out of reach")
        path, q = [], start
        for target, speed in ((up, V_DOWN), (above, V_MOVE), (down, V_DOWN)):
            n = int(np.ceil(np.linalg.norm(self.point(target) - self.point(q)) / speed))
            path += [q + (target - q) * (i + 1) / n for i in range(n)]
            q = target
        path += [down] * SETTLE
        grip = [float(last[5])] * len(path)
        n = int(np.ceil((RELEASE_TO - last[5]) / RELEASE_STEP))
        path += [down] * n
        grip += [min(last[5] + RELEASE_STEP * (i + 1), RELEASE_TO) for i in range(n)]
        n = RETREAT + (-(len(path) + RETREAT)) % HORIZON  # filled up to whole answers
        path += [down + (above - down) * min(1., (i + 1) / RETREAT) for i in range(n)]
        grip += [RELEASE_TO] * n
        self.path = np.c_[np.array(path), grip]
        return record | dict(result="moved", goal=goal.round(1).tolist())
