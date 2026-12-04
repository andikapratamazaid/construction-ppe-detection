"""
SafeSite Vision - PPE compliance & risk-scoring engine.

Pure-Python module (standard library only). It consumes object detections
produced by the YOLOv8 model (classes: person, helmet, no-helmet, vest,
no-vest), associates PPE items to individual workers, classifies each
worker's compliance status, applies danger-zone escalation, and computes
a compliance rate and a risk index for the image.

Severity model (per worker):
    compliant  risk   0  helmet and vest both confirmed
    minor      risk  30  helmet confirmed, vest missing / not confirmed
    major      risk  70  helmet missing (no-helmet detected, or no helmet
                         could be associated with the worker)
    critical   risk 100  any violation while the worker stands inside a
                         user-defined danger zone

Association rules (spatial, deliberately simple and auditable):
  * A helmet belongs to a worker if the helmet box centre lies inside the
    worker box horizontally and within the top 40% of the worker box
    vertically (the head region).
  * A no-helmet box belongs to a worker the same way (it annotates a bare
    head, so it also sits in the head region).
  * A vest belongs to a worker if the vest box centre lies inside the
    worker box and below the head region.
  * A no-vest box in this dataset annotates the torso of a worker who is
    not wearing a vest, so it belongs to the worker whose box it overlaps
    most (IoU > 0.3 or centre containment).

Danger zones are polygons in image pixel coordinates. A worker is inside
a zone when the bottom-centre point of the person box (the feet) falls
inside the polygon (ray-casting test).
"""

from __future__ import annotations

from dataclasses import dataclass, field

RISK_SCORES = {"compliant": 0, "minor": 30, "major": 70, "critical": 100}


@dataclass
class Detection:
    cls: str
    conf: float
    xyxy: tuple  # (x1, y1, x2, y2) in pixels

    @property
    def cx(self) -> float:
        return (self.xyxy[0] + self.xyxy[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.xyxy[1] + self.xyxy[3]) / 2.0

    @property
    def w(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def h(self) -> float:
        return self.xyxy[3] - self.xyxy[1]


@dataclass
class WorkerAssessment:
    worker_id: int
    person: Detection
    has_helmet: bool
    helmet_evidence: str  # "helmet" | "no-helmet" | "none"
    has_vest: bool
    vest_evidence: str  # "vest" | "no-vest" | "none"
    in_danger_zone: bool
    status: str  # compliant | minor | major | critical
    risk: int


@dataclass
class ImageAssessment:
    workers: list = field(default_factory=list)
    compliance_rate: float = 0.0  # percent of workers fully compliant
    risk_index: float = 0.0  # mean per-worker risk, 0..100
    n_workers: int = 0
    n_violations: int = 0
    n_critical: int = 0

    def to_dict(self) -> dict:
        return {
            "n_workers": self.n_workers,
            "n_violations": self.n_violations,
            "n_critical": self.n_critical,
            "compliance_rate": round(self.compliance_rate, 2),
            "risk_index": round(self.risk_index, 2),
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "status": w.status,
                    "risk": w.risk,
                    "has_helmet": w.has_helmet,
                    "helmet_evidence": w.helmet_evidence,
                    "has_vest": w.has_vest,
                    "vest_evidence": w.vest_evidence,
                    "in_danger_zone": w.in_danger_zone,
                    "person_box": [round(v, 1) for v in w.person.xyxy],
                    "person_conf": round(w.person.conf, 3),
                }
                for w in self.workers
            ],
        }


def _iou(a: Detection, b: Detection) -> float:
    x1 = max(a.xyxy[0], b.xyxy[0])
    y1 = max(a.xyxy[1], b.xyxy[1])
    x2 = min(a.xyxy[2], b.xyxy[2])
    y2 = min(a.xyxy[3], b.xyxy[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _in_head_region(item: Detection, person: Detection) -> bool:
    """Item centre inside person's x-range and top 40% of person's height."""
    if not (person.xyxy[0] - 0.05 * person.w <= item.cx <= person.xyxy[2] + 0.05 * person.w):
        return False
    head_bottom = person.xyxy[1] + 0.40 * person.h
    return person.xyxy[1] - 0.05 * person.h <= item.cy <= head_bottom


def _in_torso_region(item: Detection, person: Detection) -> bool:
    if not (person.xyxy[0] <= item.cx <= person.xyxy[2]):
        return False
    torso_top = person.xyxy[1] + 0.25 * person.h
    return torso_top <= item.cy <= person.xyxy[3]


def point_in_polygon(x: float, y: float, polygon: list) -> bool:
    """Ray-casting point-in-polygon. polygon = [(x, y), ...]."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_at_y = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_at_y:
                inside = not inside
    return inside


def assess_image(detections: list, danger_zones: list | None = None) -> ImageAssessment:
    """Assess PPE compliance for one image from a list of Detection objects."""
    danger_zones = danger_zones or []
    persons = [d for d in detections if d.cls == "person"]
    helmets = [d for d in detections if d.cls == "helmet"]
    no_helmets = [d for d in detections if d.cls == "no-helmet"]
    vests = [d for d in detections if d.cls == "vest"]
    no_vests = [d for d in detections if d.cls == "no-vest"]

    workers: list[WorkerAssessment] = []
    for idx, person in enumerate(persons):
        # --- helmet evidence ---
        helmet_hit = any(_in_head_region(h, person) for h in helmets)
        no_helmet_hit = any(_in_head_region(h, person) for h in no_helmets)
        if no_helmet_hit:
            has_helmet, helmet_evidence = False, "no-helmet"
        elif helmet_hit:
            has_helmet, helmet_evidence = True, "helmet"
        else:
            has_helmet, helmet_evidence = False, "none"

        # --- vest evidence ---
        vest_hit = any(_in_torso_region(v, person) for v in vests)
        no_vest_hit = any(
            _iou(nv, person) > 0.3 or (person.xyxy[0] <= nv.cx <= person.xyxy[2] and person.xyxy[1] <= nv.cy <= person.xyxy[3])
            for nv in no_vests
        )
        if no_vest_hit and not vest_hit:
            has_vest, vest_evidence = False, "no-vest"
        elif vest_hit:
            has_vest, vest_evidence = True, "vest"
        else:
            has_vest, vest_evidence = False, "none"

        # --- danger zone (feet = bottom-centre of person box) ---
        feet_x, feet_y = person.cx, person.xyxy[3]
        in_zone = any(point_in_polygon(feet_x, feet_y, poly) for poly in danger_zones)

        # --- status ---
        if has_helmet and has_vest:
            status = "compliant"
        elif not has_helmet:
            status = "major"
        else:
            status = "minor"
        if status != "compliant" and in_zone:
            status = "critical"

        workers.append(
            WorkerAssessment(
                worker_id=idx + 1,
                person=person,
                has_helmet=has_helmet,
                helmet_evidence=helmet_evidence,
                has_vest=has_vest,
                vest_evidence=vest_evidence,
                in_danger_zone=in_zone,
                status=status,
                risk=RISK_SCORES[status],
            )
        )

    n = len(workers)
    n_viol = sum(1 for w in workers if w.status != "compliant")
    n_crit = sum(1 for w in workers if w.status == "critical")
    compliance = 100.0 * (n - n_viol) / n if n else 0.0
    risk_index = sum(w.risk for w in workers) / n if n else 0.0
    return ImageAssessment(
        workers=workers,
        compliance_rate=compliance,
        risk_index=risk_index,
        n_workers=n,
        n_violations=n_viol,
        n_critical=n_crit,
    )
