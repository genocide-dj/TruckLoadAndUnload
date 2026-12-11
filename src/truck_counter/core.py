from dataclasses import dataclass, field
import math
import sqlite3
import json
import hashlib

@dataclass
class Detection:
    box: tuple
    score: float
    label: str = 'box'

    @property
    def point(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * h
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return overlap / max(aa + bb - overlap, 1e-9)

@dataclass
class Track:
    id: int
    detection: Detection
    last_frame: int
    hits: int = 1
    velocity: tuple = (0., 0.)
    observed: bool = True

class Tracker:
    """Small greedy motion/IoU tracker. Not ByteTrack or cross-camera identity."""
    def __init__(self, max_distance=35, max_gap=3, min_hits=2):
        self.max_distance, self.max_gap, self.min_hits = max_distance, max_gap, min_hits
        self.tracks = {}
        self.next_id = 1
        self.last_frame = -1

    def update(self, detections, frame):
        if frame <= self.last_frame:
            raise ValueError('Frames must be strictly increasing')
        self.last_frame = frame
        self.tracks = {k:t for k,t in self.tracks.items() if frame-t.last_frame <= self.max_gap}
        costs = []
        for tid, t in self.tracks.items():
            t.observed = False
            dt = frame-t.last_frame
            px, py = t.detection.point
            predicted = (px+t.velocity[0]*dt, py+t.velocity[1]*dt)
            for j, d in enumerate(detections):
                if d.label != t.detection.label: continue
                distance = math.dist(predicted, d.point)
                old_area = max(1, (t.detection.box[2]-t.detection.box[0])*(t.detection.box[3]-t.detection.box[1]))
                new_area = max(1, (d.box[2]-d.box[0])*(d.box[3]-d.box[1]))
                if distance <= self.max_distance and .25 <= new_area/old_area <= 4:
                    costs.append((distance/self.max_distance + .3*(1-iou(t.detection.box,d.box)), tid, j))
        used_tracks, used_detections = set(), set()
        for _, tid, j in sorted(costs):
            if tid in used_tracks or j in used_detections: continue
            t, d = self.tracks[tid], detections[j]
            dt = frame-t.last_frame
            t.velocity = tuple((b-a)/dt for a,b in zip(t.detection.point,d.point))
            t.detection, t.last_frame, t.observed = d, frame, True
            t.hits += 1
            used_tracks.add(tid);used_detections.add(j)
        for j,d in enumerate(detections):
            if j in used_detections: continue
            self.tracks[self.next_id] = Track(self.next_id,d,frame)
            self.next_id += 1
        return [t for t in self.tracks.values() if t.observed and t.hits >= self.min_hits]

@dataclass
class CrossingState:
    side: int = 0
    anchor: tuple = None
    last_frame: int = -1
    pending_side: int = 0
    pending_count: int = 0
    crossing_frame: int = -1
    sequence: int = 0

class Counter:
    """Directional finite-gate crossings using observed lower-center points."""
    def __init__(self, a, b, unload_sign=1, deadband=3., confirmation=2, max_gap=3):
        if a == b: raise ValueError('Gate endpoints must differ')
        if unload_sign not in (-1,1):raise ValueError('unload_sign must be -1 or 1')
        self.a,self.b = tuple(a),tuple(b)
        self.sign,self.deadband,self.confirmation,self.max_gap = unload_sign,deadband,confirmation,max_gap
        self.states = {}

    def distance(self, p):
        a,b=self.a,self.b
        return ((b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]))/math.dist(a,b)

    def intersects_gate(self, previous, current):
        d0,d1 = self.distance(previous),self.distance(current)
        if d0*d1 >= 0:return False
        fraction = d0/(d0-d1)
        p = tuple(a+fraction*(b-a) for a,b in zip(previous,current))
        ax,ay=self.a; bx,by=self.b
        projection=((p[0]-ax)*(bx-ax)+(p[1]-ay)*(by-ay))/((bx-ax)**2+(by-ay)**2)
        return 0 <= projection <= 1

    def update(self, tracks, frame):
        events=[]
        self.states={k:s for k,s in self.states.items() if frame-s.last_frame <= self.max_gap}
        for track in tracks:
            if not track.observed:continue
            p=track.detection.point
            s=self.states.setdefault(track.id,CrossingState())
            s.last_frame=frame
            distance=self.distance(p)
            side=1 if distance>self.deadband else -1 if distance < -self.deadband else 0
            if side==0:
                s.pending_side=0;s.pending_count=0
                continue
            if s.side==0:
                s.side,s.anchor=side,p
                continue
            if side==s.side:
                s.anchor=p;s.pending_side=0;s.pending_count=0
                continue
            if s.pending_side!=side:
                if not self.intersects_gate(s.anchor,p):
                    s.side,s.anchor=side,p;s.pending_side=0;s.pending_count=0
                    continue
                s.pending_side=side;s.pending_count=1;s.crossing_frame=frame
            else:s.pending_count+=1
            if s.pending_count>=self.confirmation:
                s.sequence+=1
                events.append(dict(track_id=track.id,sequence=s.sequence,label=track.detection.label,
                    direction='unload' if side==self.sign else 'load',frame=s.crossing_frame,
                    decision_frame=frame,quantity=1,score=track.detection.score,
                    status='machine_candidate',anchor='box_lower_center'))
                s.side,s.anchor=side,p;s.pending_side=0;s.pending_count=0
        return events

class Ledger:
    def __init__(self,path):
        self.connection=sqlite3.connect(path)
        self.connection.execute('CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, run_key TEXT NOT NULL, payload TEXT NOT NULL)')
        self.connection.commit()

    def append(self,run_key,event):
        identity=f"{run_key}:{event['track_id']}:{event['sequence']}:{event['direction']}"
        event=dict(event,event_id=hashlib.sha256(identity.encode()).hexdigest()[:24],run_key=run_key)
        with self.connection:
            cursor=self.connection.execute('INSERT OR IGNORE INTO events VALUES (?,?,?)',
                (event['event_id'],run_key,json.dumps(event,sort_keys=True)))
        return event,cursor.rowcount==1

    def close(self):self.connection.close()
