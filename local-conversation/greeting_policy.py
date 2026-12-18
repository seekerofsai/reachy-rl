"""Short-lived face tracks for arrival and approach greetings, without identity recognition."""

from dataclasses import dataclass
import math


Box = tuple[float, float, float, float]


@dataclass
class GreetingConfig:
    enabled: bool = True
    cooldown_seconds: float = 60.0
    startup_quiet_seconds: float = 30.0
    confirm_seconds: float = 1.5
    absence_seconds: float = 8.0
    minimum_face_height: float = 0.10
    approach_face_height: float = 0.18
    approach_growth: float = 1.5
    retreat_seconds: float = 5.0
    event_lifetime_seconds: float = 12.0
    confidence: float = 0.85
    sample_seconds: float = 0.5

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        for name in ("cooldown_seconds", "startup_quiet_seconds", "confirm_seconds", "absence_seconds",
                     "retreat_seconds", "event_lifetime_seconds", "sample_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0 < self.minimum_face_height < self.approach_face_height < 1:
            raise ValueError("Face height thresholds must be ordered fractions of the image")
        if not 0 < self.confidence <= 1 or not 1 < self.approach_growth <= 4:
            raise ValueError("Invalid detector confidence or approach growth")


@dataclass
class Track:
    number: int
    box: Box
    first_seen: float
    last_seen: float
    reference_height: float
    greeted: bool = False
    approach_armed: bool = False
    far_since: float | None = None
    near_since: float | None = None
    samples: int = 1


@dataclass(frozen=True)
class GreetingEvent:
    track: int
    reason: str
    created: float


def match_distance(first: Box, second: Box) -> float:
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    if min(h1, h2) <= 0 or max(h1, h2) / min(h1, h2) > 3:
        return math.inf
    distance = math.hypot(x1 + w1 / 2 - x2 - w2 / 2, y1 + h1 / 2 - y2 - h2 / 2)
    limit = max(0.08, 0.6 * max(w1 + h1, w2 + h2))
    return distance if distance < limit else math.inf


class GreetingPolicy:
    def __init__(self, config: GreetingConfig, started: float):
        self.config = config
        self.started = started
        self.tracks: dict[int, Track] = {}
        self.sequence = 0
        self.last_sent = -math.inf
        self.pending: GreetingEvent | None = None

    def update(self, boxes: list[Box], now: float) -> GreetingEvent | None:
        config = self.config
        self.tracks = {key: track for key, track in self.tracks.items()
                       if now - track.last_seen < config.absence_seconds}
        # Globally closest pairs avoid assigning two faces to one track.
        pairs = sorted((match_distance(track.box, box), key, index)
                       for key, track in self.tracks.items() for index, box in enumerate(boxes))
        matched_tracks: set[int] = set()
        matched_boxes: set[int] = set()
        for distance, key, index in pairs:
            if math.isinf(distance) or key in matched_tracks or index in matched_boxes:
                continue
            track = self.tracks[key]
            if now - track.last_seen > 2:
                track.first_seen = now
                track.samples = 0
            track.box = boxes[index]
            track.last_seen = now
            track.samples += 1
            matched_tracks.add(key)
            matched_boxes.add(index)
        for index, box in enumerate(boxes):
            if index not in matched_boxes:
                self.sequence += 1
                self.tracks[self.sequence] = Track(self.sequence, box, now, now, box[3])
                matched_tracks.add(self.sequence)

        warmup = now - self.started < config.startup_quiet_seconds
        for key in sorted(matched_tracks):
            track = self.tracks[key]
            height = track.box[3]
            if height < config.approach_face_height * 0.7:
                if track.far_since is None:
                    track.far_since = now
                if now - track.far_since >= config.retreat_seconds:
                    track.approach_armed = True
                    track.reference_height = min(track.reference_height, height)
                track.near_since = None
            else:
                track.far_since = None
            stable = track.samples >= 3 and now - track.first_seen >= config.confirm_seconds
            if warmup:
                # The conversation's startup greeting already welcomes people in view.
                track.greeted = True
                continue
            reason = None
            if stable and not track.greeted and height >= config.minimum_face_height:
                reason = "arrival"
            elif (stable and track.approach_armed and height >= config.approach_face_height
                  and height >= track.reference_height * config.approach_growth):
                if track.near_since is None:
                    track.near_since = now
                elif now - track.near_since >= 1:
                    reason = "approach"
            else:
                track.near_since = None
            if reason:
                track.greeted = True
                track.approach_armed = False
                track.near_since = None
                if self.pending is None and now - self.last_sent >= config.cooldown_seconds:
                    self.pending = GreetingEvent(key, reason, now)

        if self.pending:
            track = self.tracks.get(self.pending.track)
            if (track is None or now - track.last_seen > 1.5
                    or now - self.pending.created > config.event_lifetime_seconds):
                self.pending = None
        return self.pending

    def sent(self, now: float) -> None:
        self.last_sent = now
        self.pending = None
