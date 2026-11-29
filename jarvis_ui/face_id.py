"""
Face identity, blink liveness and facial-expression recognition. Everything is consent-based: only people who say
"Aurora, remember my face as <name>" are ever recognised, and everything stays in face_data/.
Emotion tracking is opt-in and nothing about it is ever written to disk.

IDENTITY has two engines, chosen automatically:
  deep     YuNet detector + SFace embeddings (OpenCV, two small ONNX models downloaded once into face_models/).
           Faces are aligned from 5 landmarks, matched by cosine similarity against each person's gallery, and a
           match must beat the runner-up by a margin. High-confidence matches slowly add new samples so
           recognition adapts to lighting and glasses. Enrollment rejects blurry and near-duplicate captures.
  classic  Haar detection + LBPH. Used until the models are ready, if they can't be downloaded, and for people
           enrolled before the deep engine existed.

MULTIPLE PEOPLE: every detected face is followed as its own track (IoU matching between detections). Votes, the
confirmed name and blink history belong to the track, so two people in view never influence each other.

LIVENESS (passive, blink based): the Face Landmarker's eye-blink scores are watched per track. With
require_liveness on, a recognised name is only reported once that same face has blinked recently; verify_live()
is a short "blink twice" challenge. This stops a still photo or a face on a screen from being greeted as you. It does
NOT stop a video replay or a deepfake, so nothing security-sensitive (unlocking, payments, sending mail) should rely on
face recognition alone: that needs depth/IR hardware or a second factor. Nothing in Aurora uses it for authorisation.

EMOTION: the same Landmarker's blendshapes (52 facial-muscle scores) become happy / sad / angry / surprised /
fearful / disgusted / neutral, with smoothing, a per-face resting baseline and hysteresis. It reads the EXPRESSION
on a face, which is not a reliable measure of what a person actually feels.

THREADING: voice commands, model loading and the main render loop all touch this module. FaceID guards its shared
state (tracks, galleries, models, enrollment) with one re-entrant lock; EmotionRecognizer has its own small lock.
OpenCV inference (detect / recognise) is only ever called from the main loop.

STORAGE LIMITS: each person keeps PNGs from at most MAX_ENROLLMENTS enrollment sessions (older ones are deleted when
you re-enroll and at startup) and at most MAX_GALLERY embeddings; interrupted model downloads are cleaned up.

Public API used by main.py / voice_assistant.py:
  FaceID.load_models_async()                   background download/load of the models
  FaceID.detect_faces(gray, frame=None)        [(x, y, w, h)], largest first; also updates the face tracks
  FaceID.recognize(gray, box, frame=None)      (name or None, distance), votes kept per tracked face
  FaceID.observe(frame)                        once per frame: expression + blink analysis
  FaceID.start_enrollment / feed_enrollment(gray, faces, frame=None) / forget
  FaceID.verify_live(name=None) / is_live(name) / require_liveness
  FaceID.emotion                               EmotionRecognizer: enabled, sample(seconds), describe()
Pass the UN-annotated BGR camera frame as `frame`.

Tuning files next to api_key.txt (optional): face_threshold.txt (LBPH, lower = stricter, default 80) and
face_similarity.txt (deep engine cosine similarity, higher = stricter, default 0.40).
"""
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.request
from collections import Counter, deque

import cv2
import numpy as np

from jarvis_ui.memory_store import memory_path

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_DIR = memory_path("face_data", BASE)
SAMPLES_DIR = os.path.join(DATA_DIR, "samples")
PEOPLE_PATH = os.path.join(DATA_DIR, "people.json")
THRESHOLD_FILE = os.path.join(BASE, "face_threshold.txt")
SIMILARITY_FILE = os.path.join(BASE, "face_similarity.txt")
MODELS_DIR = os.path.join(BASE, "face_models")
MODEL_FILES = {
    "yunet": ("face_detection_yunet_2023mar.onnx",
              "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "sface": ("face_recognition_sface_2021dec.onnx",
              "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"),
    "landmarker": ("face_landmarker.task",
                   "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"),
}

# ---- identity tunables ---------------------------------------------------------------
FACE_SIZE = 160
DEFAULT_THRESHOLD = 80.0              # LBPH distance limit
DEFAULT_SIMILARITY = 0.40             # SFace cosine similarity needed (the library's own recommendation is 0.363)
MIN_MARGIN = 0.04                     # best person must beat the runner-up by this much
VOTE_WINDOW, VOTE_MIN_WINS = 4, 2
ENROLL_SAMPLES, ENROLL_DELAY, ENROLL_TIMEOUT = 36, 2.5, 30.0
MIN_DEEP_SAMPLES = 8                  # fewer good embeddings than this and enrollment stays classic-only
MIN_SHARPNESS = 25.0                  # variance of the Laplacian on the face crop
ENROLL_DIVERSITY = 0.97               # skip a capture this similar to one already stored (forces pose variety)
MAX_GALLERY = 120
LEARN_SIMILARITY, LEARN_INTERVAL = 0.62, 30.0
MIN_FACE_PIXELS = 40
MAX_ENROLLMENTS = 2                   # enrollment sessions of PNG samples kept per person
TRACK_IOU, TRACK_TTL = 0.3, 1.5       # face tracks: overlap needed to be "the same face", seconds before one is dropped

# ---- liveness tunables ---------------------------------------------------------------
BLINK_INTERVAL = 0.05                 # analysis rate while watching for blinks (a blink lasts ~0.1-0.3 s)
BLINK_CLOSE, BLINK_OPEN, BLINK_MAX = 0.5, 0.35, 0.8
LIVENESS_WINDOW = 15.0                # a blink this recent counts as "live"

# ---- emotion tunables ----------------------------------------------------------------
EMOTION_INTERVAL = 0.2
EMOTION_TAU = 0.35                    # smoothing time constant (seconds), independent of the analysis rate
EMOTION_HOLD_SECONDS = 0.6            # a new label must persist this long before it replaces the current one
BASELINE_TAU, BASELINE_WEIGHT = 15.0, 0.8
NO_FACE_RESET = 1.5
LOW_LIGHT_MEAN = 80
EMOTION_THRESHOLDS = {"happy": 0.35, "sad": 0.30, "angry": 0.28, "surprised": 0.45, "fearful": 0.40, "disgusted": 0.30}
EMOTION_DISCLAIMER = "That's only a read of your expression, not of how you actually feel."

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# ============================================================================ shared helpers
def _download(url, dest, min_bytes=100_000):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "aurora-face/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        if os.path.getsize(tmp) < min_bytes:
            raise RuntimeError("download was too small to be a model")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)                                       # never leave a partial download behind


def ensure_model(key):
    """Path of a model in face_models/, downloading it the first time."""
    name, url = MODEL_FILES[key]
    path = os.path.join(MODELS_DIR, name)
    if not os.path.exists(path):
        _download(url, path)
    return path


def prep(gray, box):
    """Trimmed, resized, contrast-normalised face crop (or None)."""
    x, y, w, h = (int(v) for v in box)
    m = int(0.08 * w)
    crop = gray[max(0, y + m // 2):min(gray.shape[0], y + h - m // 2), max(0, x + m):min(gray.shape[1], x + w - m)]
    if crop.size == 0:
        return None
    return _clahe.apply(cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA))


def _read_gray(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)     # unicode-path safe


def _write_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)


def _sharpness(gray, box):
    x, y, w, h = (int(v) for v in box)
    crop = gray[max(0, y):y + h, max(0, x):x + w]
    return float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else 0.0


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _avg(b, *names):
    return sum(b.get(n, 0.0) for n in names) / len(names)


# ============================================================================ expression scoring
def score_expressions(b):
    """MediaPipe blendshape dict -> raw score per emotion (0 and up). Pure function: easy to test and to tune."""
    smile = _avg(b, "mouthSmileLeft", "mouthSmileRight")
    cheek = _avg(b, "cheekSquintLeft", "cheekSquintRight")
    frown = _avg(b, "mouthFrownLeft", "mouthFrownRight")
    brow_down = _avg(b, "browDownLeft", "browDownRight")
    brow_in = b.get("browInnerUp", 0.0)
    brow_out = _avg(b, "browOuterUpLeft", "browOuterUpRight")
    eye_wide = _avg(b, "eyeWideLeft", "eyeWideRight")
    squint = _avg(b, "eyeSquintLeft", "eyeSquintRight")
    sneer = _avg(b, "noseSneerLeft", "noseSneerRight")
    press = _avg(b, "mouthPressLeft", "mouthPressRight")
    stretch = _avg(b, "mouthStretchLeft", "mouthStretchRight")
    upper_up = _avg(b, "mouthUpperUpLeft", "mouthUpperUpRight")
    lower_down = _avg(b, "mouthLowerDownLeft", "mouthLowerDownRight")
    jaw = b.get("jawOpen", 0.0)
    shrug = b.get("mouthShrugLower", 0.0)
    raw = {
        "happy": 1.1 * smile + 0.3 * cheek,
        "sad": 0.8 * frown + 0.6 * brow_in + 0.3 * shrug - smile,
        "angry": 0.9 * brow_down + 0.3 * sneer + 0.5 * press + 0.3 * squint - 0.5 * brow_in,
        "surprised": 0.5 * eye_wide + 0.5 * brow_out + 0.5 * jaw + 0.2 * brow_in - 0.6 * brow_down - 0.3 * stretch,
        "fearful": 0.5 * eye_wide + 0.6 * brow_in + 0.6 * stretch + 0.1 * jaw - 0.5 * brow_down,
        "disgusted": sneer + 0.5 * upper_up + 0.2 * lower_down - 0.5 * smile,
    }
    return {k: max(0.0, v) for k, v in raw.items()}


class EmotionRecognizer:
    """Runs MediaPipe's Face Landmarker on the camera frame. Two consumers share each pass: the expression label
    (opt-in, off by default; sample() switches it on briefly for a one-off question) and FaceID's blink liveness
    (need_blinks). Nothing is stored or saved."""

    def __init__(self, on_log=None):
        self._log = on_log or (lambda m: None)
        self._lock = threading.Lock()
        self.enabled = False
        self.need_blinks = False                 # set by FaceID when liveness is wanted
        self.interval = EMOTION_INTERVAL
        self.label, self.confidence = "unknown", 0.0
        self.on_change = None                    # callable(label, confidence), optional
        self.history = deque(maxlen=600)         # (time, label) on every change, in memory only
        self.observations, self.pass_id = [], 0  # [(box, blendshape dict)] of the latest pass, per face
        self._lm, self._mp, self._ts = None, None, 0
        self._last = self._last_face = self._until = self._last_apply = 0.0
        self._smooth, self._base = {}, {}
        self._cand, self._cand_since = "neutral", 0.0
        self._warned = self._disclaimed = False

    # ---- state -----------------------------------------------------------------------
    @property
    def available(self):
        return self._lm is not None

    @property
    def active(self):
        return self.enabled or time.time() < self._until

    def sample(self, seconds=2.0):
        """Analyse for the next few seconds even when tracking is off (used for one-off questions)."""
        self._until = time.time() + seconds

    def load(self):
        """Blocking: downloads (first time) and opens the Face Landmarker. Safe to call from a worker thread."""
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model("landmarker")), running_mode=RunningMode.VIDEO,
                num_faces=3, output_face_blendshapes=True, min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5, min_tracking_confidence=0.5)
            landmarker = FaceLandmarker.create_from_options(options)
            self._mp, self._lm = mp, landmarker           # assigned last: update() only runs once both exist
            self._log("EMOTION: expression and blink analysis ready")
        except Exception as e:
            self._log(f"EMOTION: unavailable ({type(e).__name__}: {str(e)[:80]})")

    # ---- per-frame ---------------------------------------------------------------------
    @staticmethod
    def _brighten(rgb):
        if rgb[::8, ::8].mean() >= LOW_LIGHT_MEAN:
            return rgb
        l, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
        return cv2.cvtColor(cv2.merge((_clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)

    def update(self, frame, focus=None, now=None):
        """Call every frame (main thread) with the raw BGR frame. Self-throttled. `focus` = box of the face whose
        expression to report. Returns (label, confidence)."""
        now = now or time.time()
        wanted = self.enabled or now < self._until
        if frame is None or self._lm is None or not (wanted or self.need_blinks):
            return self.label, self.confidence
        if now - self._last < (BLINK_INTERVAL if self.need_blinks else self.interval):
            return self.label, self.confidence
        self._last = now
        try:
            rgb = self._brighten(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            self._ts = max(self._ts + 1, int(time.monotonic() * 1000))
            result = self._lm.detect_for_video(image, self._ts)
        except Exception as e:
            if not self._warned:
                self._warned = True
                self._log(f"EMOTION: analysis failed ({type(e).__name__}: {str(e)[:80]})")
            return self.label, self.confidence
        h, w = frame.shape[:2]
        obs = []
        for lms, shapes in zip(result.face_landmarks or [], result.face_blendshapes or []):
            xs, ys = [p.x for p in lms], [p.y for p in lms]
            box = (int(min(xs) * w), int(min(ys) * h), int((max(xs) - min(xs)) * w), int((max(ys) - min(ys)) * h))
            obs.append((box, {c.category_name: float(c.score) for c in shapes}))
        self.observations = obs
        self.pass_id += 1
        if not wanted:
            return self.label, self.confidence
        if not obs:
            if now - self._last_face > NO_FACE_RESET:
                with self._lock:
                    self._smooth.clear()
                    self.label, self.confidence, self._cand, self._last_apply = "unknown", 0.0, "neutral", 0.0
            return self.label, self.confidence
        self._last_face = now
        pick = max(obs, key=lambda o: _iou(o[0], focus)) if focus else obs[0]
        self._apply(score_expressions(pick[1]), now)
        return self.label, self.confidence

    def _apply(self, scores, now):
        dt = now - self._last_apply if self._last_apply else self.interval
        self._last_apply = now
        a, ba = 1 - math.exp(-dt / EMOTION_TAU), 1 - math.exp(-dt / BASELINE_TAU)
        changed = None
        with self._lock:
            for k, v in scores.items():
                eff = max(0.0, v - BASELINE_WEIGHT * self._base.get(k, 0.0))      # remove this face's resting bias
                self._smooth[k] = a * eff + (1 - a) * self._smooth.get(k, eff)
            ratio, top = max((self._smooth[k] / EMOTION_THRESHOLDS[k], k) for k in EMOTION_THRESHOLDS)
            if ratio >= 1.0:
                best, conf = top, min(1.0, 0.5 + 0.25 * (ratio - 1.0))
            else:
                best, conf = "neutral", max(0.4, 1.0 - ratio)
                for k, v in scores.items():                                       # learn the resting scores
                    self._base[k] = self._base.get(k, v) + ba * (v - self._base.get(k, v))
            if best != self._cand:
                self._cand, self._cand_since = best, now
            if best == self.label:
                self.confidence = conf
            elif now - self._cand_since >= EMOTION_HOLD_SECONDS:
                self.label, self.confidence = best, conf
                self.history.append((now, best))
                changed = (best, conf)
        if changed:
            self._log(f"EMOTION: {changed[0]} ({changed[1] * 100:.0f}%)")
            if self.on_change:
                try:
                    self.on_change(*changed)
                except Exception:
                    pass

    # ---- spoken summaries -----------------------------------------------------------------
    def describe(self):
        with self._lock:
            label, conf = self.label, self.confidence
            first, self._disclaimed = not self._disclaimed, True
        if label == "unknown":
            return "I can't see your face right now. Face the camera and try again."
        text = "You look fairly neutral." if label == "neutral" else f"You look {label}. I'm about {round(conf * 100)} percent sure."
        return text + (" " + EMOTION_DISCLAIMER if first else "")

    def dominant(self, seconds=300):
        """Time-weighted most common label over the last `seconds`, or None."""
        with self._lock:
            events = [(t, l) for t, l in self.history if l != "unknown"]
        now, totals = time.time(), Counter()
        for i, (t, label) in enumerate(events):
            end = events[i + 1][0] if i + 1 < len(events) else now
            lo = max(t, now - seconds)
            if end > lo:
                totals[label] += end - lo
        return totals.most_common(1)[0][0] if totals else None

    def history_summary(self, seconds=300):
        label = self.dominant(seconds)
        return (f"Over the last few minutes you've mostly looked {label}." if label
                else "I haven't seen enough of your expression yet. Say emotion detection on first.")


# ============================================================================ identity
class _Track:
    """One face being followed across frames. Votes, the confirmed name and blinks belong to the track."""
    __slots__ = ("id", "box", "last_seen", "votes", "dists", "name", "blinks", "blink_count", "closed_at")

    def __init__(self, tid, box, now):
        self.id, self.box, self.last_seen, self.name = tid, tuple(box), now, None
        self.votes, self.dists = deque(maxlen=VOTE_WINDOW), deque(maxlen=VOTE_WINDOW)
        self.blinks, self.blink_count, self.closed_at = deque(maxlen=20), 0, None


class FaceID:
    def __init__(self, on_log=None):
        self._log = on_log or (lambda m: None)
        self._lock = threading.RLock()
        os.makedirs(SAMPLES_DIR, exist_ok=True)
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.detection_available = not self.detector.empty()
        self.available = hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create")
        if not self.detection_available:
            self._log("FACE: could not load the face detector - OpenCV install conflict. Run: pip uninstall "
                      "opencv-python opencv-python-headless opencv-contrib-python -y && pip install opencv-contrib-python")
        if not self.available:
            self._log("FACE: cv2.face missing - run: pip install opencv-contrib-python (and uninstall plain opencv-python)")

        self.threshold = self._load_number(THRESHOLD_FILE, DEFAULT_THRESHOLD)
        self.similarity = self._load_number(SIMILARITY_FILE, DEFAULT_SIMILARITY)
        self.recognizer, self._labels = None, {}
        self.last_distance = None
        self.confirmed_name = None                # most recent confirmed match from any face (see also tracks)
        self._enroll = None
        self._yunet = self._sface = None          # deep engine, set by load_models_async()
        self._rows = {}                           # last YuNet detections keyed by their returned box
        self._tracks, self._box_track, self._next_tid, self._primary_box = {}, {}, 1, None
        self.gallery = {}                         # name -> normalised SFace embeddings (n x 128)
        self._last_learn = 0.0
        self.require_liveness = False
        self._challenge_until, self._seen_pass, self._last_block_log = 0.0, 0, 0.0
        self.emotion = EmotionRecognizer(on_log=lambda m: self._log(m))
        self.people = self._load_people()
        pruned = sum(self._prune_samples(n) for n in list(self.people))
        if pruned:
            self._log(f"FACE: removed {pruned} old enrollment samples (keeping the newest {MAX_ENROLLMENTS} sessions per person)")
        self._load_gallery()
        if self.available:
            self._retrain()

    # ---- storage --------------------------------------------------------------
    def _load_threshold(self):
        return self._load_number(THRESHOLD_FILE, DEFAULT_THRESHOLD)

    @staticmethod
    def _load_number(path, default):
        try:
            return float(open(path).read().strip())
        except Exception:
            return default

    @staticmethod
    def _dirname(name):
        return re.sub(r"[^\w\-]", "_", name)

    def _dir(self, name):
        return os.path.join(SAMPLES_DIR, self._dirname(name))

    def _load_people(self):
        try:
            meta = json.load(open(PEOPLE_PATH, encoding="utf-8"))
        except Exception:
            meta = {}
        people = {}
        for d in sorted(os.listdir(SAMPLES_DIR)):
            if os.path.isdir(os.path.join(SAMPLES_DIR, d)) and any(f.endswith(".png") for f in os.listdir(os.path.join(SAMPLES_DIR, d))):
                name = next((n for n in meta if self._dirname(n) == d), d)
                info = {"theme_index": meta.get(name, {}).get("theme_index", len(people) % 4)}
                if "base" in meta.get(name, {}):
                    info["base"] = meta[name]["base"]
                people[name] = info
        return people

    def _save_people(self):
        with self._lock:
            data = json.dumps(self.people, indent=2)
        with open(PEOPLE_PATH, "w", encoding="utf-8") as f:
            f.write(data)

    def _prune_samples(self, name):
        """Deletes the PNGs of all but the newest MAX_ENROLLMENTS sessions (file names start with the session stamp)."""
        d = self._dir(name)
        try:
            files = [f for f in os.listdir(d) if f.endswith(".png")]
        except OSError:
            return 0
        sessions = sorted({f.split("_")[0] for f in files})
        old, removed = set(sessions[:-MAX_ENROLLMENTS]), 0
        for f in files:
            if f.split("_")[0] in old:
                try:
                    os.remove(os.path.join(d, f))
                    removed += 1
                except OSError:
                    pass
        return removed

    def _load_gallery(self):
        gallery = {}
        for name in list(self.people):
            path = os.path.join(self._dir(name), "embeddings.npy")
            if not os.path.exists(path):
                continue
            try:
                with open(path, "rb") as f:
                    arr = np.load(f).astype(np.float32)
                if arr.ndim == 2 and arr.shape[1] == 128 and len(arr):
                    gallery[name] = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
            except Exception as e:
                self._log(f"FACE: could not read stored embeddings for {name} ({type(e).__name__})")
        with self._lock:
            self.gallery = gallery

    def _save_gallery(self, name):
        with self._lock:
            arr = self.gallery[name].copy()
        os.makedirs(self._dir(name), exist_ok=True)
        with open(os.path.join(self._dir(name), "embeddings.npy"), "wb") as f:
            np.save(f, arr)

    def _retrain(self):
        """Trains a new LBPH model off to the side and swaps it in, so recognition never pauses while it trains."""
        with self._lock:
            names = sorted(self.people)
        imgs, labels, label_map = [], [], {}
        for label, name in enumerate(names):
            label_map[label] = name
            d = self._dir(name)
            for fn in (os.listdir(d) if os.path.isdir(d) else []):
                if fn.endswith(".png"):
                    im = _read_gray(os.path.join(d, fn))
                    if im is not None and im.shape == (FACE_SIZE, FACE_SIZE):
                        imgs.append(im)
                        labels.append(label)
        rec = None
        if imgs and self.available:
            rec = cv2.face.LBPHFaceRecognizer_create()
            rec.train(imgs, np.array(labels, dtype=np.int32))
        with self._lock:
            self.recognizer, self._labels = rec, label_map
            self._reset_votes()
        if rec is not None:
            self._log(f"FACE: trained on {len(imgs)} samples of {len(names)} people (threshold {self.threshold:.0f})")

    # ---- deep engine -------------------------------------------------------------------
    def load_models_async(self):
        """Downloads (first run only) and opens the deep models off the main thread. Falls back to classic mode."""
        threading.Thread(target=self._load_models, daemon=True).start()

    def _load_models(self):
        try:
            for leftover in os.listdir(MODELS_DIR) if os.path.isdir(MODELS_DIR) else []:
                if leftover.endswith(".part"):
                    os.remove(os.path.join(MODELS_DIR, leftover))
            yunet = cv2.FaceDetectorYN.create(ensure_model("yunet"), "", (320, 320), 0.8, 0.3, 500)
            sface = cv2.FaceRecognizerSF.create(ensure_model("sface"), "")
            with self._lock:
                self._yunet, self._sface = yunet, sface
                self._reset_votes()
            self._log("FACE: deep recognition ready (YuNet + SFace)")
        except Exception as e:
            self._log(f"FACE: deep recognition unavailable, staying in classic mode ({type(e).__name__}: {str(e)[:80]})")
        self.emotion.load()

    @property
    def deep_ready(self):
        return self._yunet is not None and self._sface is not None

    @property
    def mode(self):
        return "deep (SFace)" if self.deep_ready else "classic (LBPH)"

    @property
    def limit(self):
        """The match limit of the engine in use, on the same 0-100 'distance' scale that recognize() returns."""
        return (1.0 - self.similarity) * 100.0 if self.deep_ready and self.gallery else self.threshold

    def _embed(self, frame, box):
        row = self._rows.get(tuple(box))
        if row is None or not self.deep_ready:
            return None
        try:
            feat = self._sface.feature(self._sface.alignCrop(frame, row)).flatten().astype(np.float32)
        except cv2.error:
            return None
        n = float(np.linalg.norm(feat))
        return feat / n if n > 1e-9 else None

    def _match_gallery(self, emb):
        """-> (best name, its similarity, lead over the runner-up). Similarity = mean of a person's top 3 samples."""
        scores = {n: float(np.sort(g @ emb)[::-1][:3].mean()) for n, g in list(self.gallery.items()) if len(g)}
        if not scores:
            return None, 0.0, 0.0
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        runner = ranked[1][1] if len(ranked) > 1 else -1.0
        return ranked[0][0], ranked[0][1], ranked[0][1] - runner

    def _maybe_learn(self, name, emb, sim):
        """Very confident matches add a sample (rate limited, near-duplicates skipped) so it adapts to lighting."""
        now = time.time()
        if sim < LEARN_SIMILARITY or now - self._last_learn < LEARN_INTERVAL:
            return
        g = self.gallery[name]
        if float((g @ emb).max()) > 0.97:
            return
        base = min(len(g), self.people.get(name, {}).get("base", ENROLL_SAMPLES))   # enrollment samples are never evicted
        learned = np.vstack([g[base:], emb[None]])[-(MAX_GALLERY - base):]
        self.gallery[name] = np.vstack([g[:base], learned])
        self._last_learn = now
        try:
            self._save_gallery(name)
        except OSError:
            pass

    # ---- face tracks ----------------------------------------------------------------
    def _update_tracks(self, boxes, now):
        """Matches this frame's boxes to existing tracks (best IoU first), starts tracks for new faces, drops stale ones."""
        for tid in [i for i, t in self._tracks.items() if now - t.last_seen > TRACK_TTL]:
            del self._tracks[tid]
        pairs = sorted(((_iou(t.box, b), t.id, i) for t in self._tracks.values() for i, b in enumerate(boxes)), reverse=True)
        used_t, used_b, mapping = set(), set(), {}
        for score, tid, i in pairs:
            if score < TRACK_IOU:
                break
            if tid in used_t or i in used_b:
                continue
            used_t.add(tid)
            used_b.add(i)
            t = self._tracks[tid]
            t.box, t.last_seen = tuple(boxes[i]), now
            mapping[tuple(boxes[i])] = t
        for i, b in enumerate(boxes):
            if i not in used_b:
                t = _Track(self._next_tid, b, now)
                self._next_tid += 1
                self._tracks[t.id] = t
                mapping[tuple(b)] = t
        self._box_track = mapping

    def _track_for(self, box, now):
        t = self._box_track.get(tuple(box))
        if t is None or t.id not in self._tracks:                # a box that didn't come from the last detection
            for tid in [i for i, x in self._tracks.items() if now - x.last_seen > TRACK_TTL]:
                del self._tracks[tid]
            t = max(self._tracks.values(), key=lambda x: _iou(x.box, box), default=None)
            if t is None or _iou(t.box, box) < TRACK_IOU:
                t = _Track(self._next_tid, box, now)
                self._next_tid += 1
                self._tracks[t.id] = t
        t.box, t.last_seen = tuple(box), now
        return t

    def _match_track(self, box, min_iou=0.25):
        best = max(self._tracks.values(), key=lambda t: _iou(t.box, box), default=None)
        return best if best is not None and _iou(best.box, box) >= min_iou else None

    # ---- detection ----------------------------------------------------------------
    def detect_faces(self, gray, frame=None):
        """[(x, y, w, h)], largest first. Uses YuNet on the colour frame when the deep engine is ready, else Haar."""
        with self._lock:
            now, boxes, mapping = time.time(), None, {}
            if frame is not None and self.deep_ready:
                try:
                    h, w = frame.shape[:2]
                    self._yunet.setInputSize((w, h))
                    _, rows = self._yunet.detect(frame)
                    boxes = []
                    for r in sorted(rows if rows is not None else [], key=lambda r: -float(r[2]) * float(r[3])):
                        x, y = max(0, int(r[0])), max(0, int(r[1]))
                        box = (x, y, min(int(r[2]), w - x), min(int(r[3]), h - y))
                        if box[2] >= MIN_FACE_PIXELS and box[3] >= MIN_FACE_PIXELS:
                            boxes.append(box)
                            mapping[box] = r
                except cv2.error:
                    boxes, mapping = None, {}                     # fall through to Haar
            if boxes is None:
                boxes = []
                if self.detection_available:
                    found = self.detector.detectMultiScale(cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
                    boxes = sorted((tuple(int(v) for v in f) for f in found), key=lambda f: -f[2] * f[3])
            self._rows = mapping
            self._update_tracks(boxes, now)
            self._primary_box = boxes[0] if boxes else None
            return boxes

    # ---- enrollment (explicit consent) -----------------------------------------------
    @property
    def enrolling(self):
        return self._enroll is not None

    def start_enrollment(self, name):
        if not (self.available and self.detection_available):
            return False
        with self._lock:
            self._enroll = {"name": name, "t0": time.time(), "last": 0.0, "imgs": [], "embs": []}
        return True

    def feed_enrollment(self, gray, faces, frame=None):
        """Call every frame while enrolling. None = still collecting, else (ok, name, message)."""
        with self._lock:
            e, now = self._enroll, time.time()
            if e is None:
                return None
            if now - e["t0"] > ENROLL_TIMEOUT:
                self._enroll = None
                return False, e["name"], "I couldn't get a clear look at your face. Face the camera in good light and try again."
            if now - e["t0"] < ENROLL_DELAY or not faces or now - e["last"] < 0.15:
                return None
            img = prep(gray, faces[0])
            if img is None:
                return None
            e["last"] = now
            e["imgs"].append(img)
            if frame is not None and self.deep_ready:
                emb = self._embed(frame, faces[0])
                stored = e.setdefault("embs", [])
                if emb is not None and _sharpness(gray, faces[0]) >= MIN_SHARPNESS and \
                        not (stored and float((np.vstack(stored) @ emb).max()) > ENROLL_DIVERSITY):
                    stored.append(emb)
            if len(e["imgs"]) < ENROLL_SAMPLES:
                return None
            self._enroll = None
        try:
            return self._finish_enrollment(e)
        except Exception as ex:
            self._log(f"FACE: enrollment failed ({ex})")
            return False, e["name"], "Something went wrong saving your face. Say 'check face recognition' for details."

    def _finish_enrollment(self, e):
        name, d, stamp = e["name"], self._dir(e["name"]), int(time.time())
        os.makedirs(d, exist_ok=True)
        for i, img in enumerate(e["imgs"]):
            for v, variant in enumerate((img, cv2.convertScaleAbs(img, alpha=0.85, beta=-10),
                                         cv2.convertScaleAbs(img, alpha=1.15, beta=10))):
                _write_png(os.path.join(d, f"{stamp}_{i:02d}_{v}.png"), variant)
        removed = self._prune_samples(name)                                  # re-enrolling must not grow storage forever
        embs = e.get("embs") or []
        with self._lock:
            info = self.people.setdefault(name, {"theme_index": len(self.people) % 4})
            if len(embs) >= MIN_DEEP_SAMPLES:
                new = np.vstack(embs).astype(np.float32)
                old = self.gallery.get(name)
                kept = old[:info.get("base", 0)][-ENROLL_SAMPLES:] if old is not None else new[:0]   # previous enrollment, not drift
                self.gallery[name] = np.vstack([kept, new])[-MAX_GALLERY:]
                info["base"] = len(self.gallery[name])
        if len(embs) >= MIN_DEEP_SAMPLES:
            self._save_gallery(name)
        self._save_people()
        self._retrain()
        self._log(f"FACE: enrolled '{name}' ({len(e['imgs'])} captures, {len(embs)} deep samples"
                  + (f", removed {removed} old samples" if removed else "") + ")")
        return True, name, ""

    def forget(self, name):
        with self._lock:
            key = next((n for n in self.people if n.lower() == name.lower()), None)
            if not key:
                return False
            del self.people[key]
            self.gallery.pop(key, None)
            for t in self._tracks.values():
                if t.name == key:
                    t.name = None
                    t.votes.clear()
                    t.dists.clear()
        shutil.rmtree(self._dir(key), ignore_errors=True)
        self._save_people()
        self._retrain()
        return True

    # ---- recognition ----------------------------------------------------------------
    def _reset_votes(self):
        with self._lock:
            for t in self._tracks.values():
                t.votes.clear()
                t.dists.clear()
                t.name = None
            self.confirmed_name = None

    def _lbph(self, gray, box):
        if not self.recognizer:
            return None, None
        img = prep(gray, box)
        if img is None:
            return None, None
        try:
            label, dist = self.recognizer.predict(img)
        except cv2.error:
            return None, None
        return (self._labels.get(label) if dist <= self.threshold else None), dist

    def _identify(self, gray, box, frame):
        """One reading from the best available engine -> (name or None, distance or None)."""
        if frame is not None and self.deep_ready and self.gallery:
            emb = self._embed(frame, box)
            if emb is not None:
                name, sim, margin = self._match_gallery(emb)
                dist = (1.0 - sim) * 100.0
                if name and sim >= self.similarity and margin >= MIN_MARGIN:
                    self._maybe_learn(name, emb, sim)
                    return name, dist
                legacy = [n for n in self.people if n not in self.gallery]      # enrolled before the deep engine existed
                if legacy:
                    lname, ldist = self._lbph(gray, box)
                    if lname in legacy:
                        return lname, ldist
                return None, dist
        return self._lbph(gray, box)

    def recognize(self, gray, box, frame=None):
        """(name, avg_distance) for ONE face. Votes live on that face's track, so people never share a vote queue.
        A name is reported once it wins VOTE_MIN_WINS of the track's last VOTE_WINDOW readings (and, when
        require_liveness is on, that face has blinked recently)."""
        with self._lock:
            name, dist = self._identify(gray, box, frame)
            if dist is None:
                return None, None
            now = time.time()
            t = self._track_for(box, now)
            self.last_distance = dist
            t.votes.append(name)
            t.dists.append(dist)
            counts = Counter(v for v in t.votes if v)
            best, wins = counts.most_common(1)[0] if counts else (None, 0)
            avg = sum(t.dists) / len(t.dists)
            if best and wins >= VOTE_MIN_WINS:
                if self.require_liveness and not self._live(t, now):
                    t.name = None
                    if now - self._last_block_log > 10:
                        self._last_block_log = now
                        self._log(f"FACE: {best} matched but no blink seen yet (photo or screen?) - not accepting")
                    return None, avg
                t.name = self.confirmed_name = best
                return best, avg
            t.name = None
            return None, avg

    def get_theme_index(self, name):
        info = self.people.get(name)
        return info["theme_index"] if info else None

    # ---- liveness (passive blink check) ------------------------------------------------
    @property
    def liveness_available(self):
        return self.emotion.available

    def _live(self, t, now):
        """Fail closed: no landmark analysis available means nothing can be called live."""
        return self.emotion.available and bool(t.blinks) and now - t.blinks[-1] <= LIVENESS_WINDOW

    def is_live(self, name, window=LIVENESS_WINDOW):
        """True if a face currently confirmed as `name` has blinked within `window` seconds."""
        with self._lock:
            now = time.time()
            return self.emotion.available and any(
                t.name == name and t.blinks and now - t.blinks[-1] <= window for t in self._tracks.values())

    def observe(self, frame, now=None):
        """Once per frame from the main loop: runs the shared landmark analysis (expression + blinks) and gives each
        tracked face its own blink history."""
        now = now or time.time()
        with self._lock:
            self.emotion.need_blinks = self.require_liveness or now < self._challenge_until
            focus = self._primary_box
        self.emotion.update(frame, focus=focus, now=now)
        if not self.emotion.need_blinks or self.emotion.pass_id == self._seen_pass:
            return
        self._seen_pass = self.emotion.pass_id
        with self._lock:
            for box, blend in self.emotion.observations:
                t = self._match_track(box)
                if t is not None:
                    self._feed_blink(t, _avg(blend, "eyeBlinkLeft", "eyeBlinkRight"), now)

    @staticmethod
    def _feed_blink(t, closure, now):
        if t.closed_at is None:
            if closure >= BLINK_CLOSE:
                t.closed_at = now
        elif closure <= BLINK_OPEN:
            if now - t.closed_at <= BLINK_MAX:
                t.blinks.append(now)
                t.blink_count += 1
            t.closed_at = None
        elif now - t.closed_at > BLINK_MAX:
            t.closed_at = None                               # eyes held shut or squinting: not a blink

    def verify_live(self, name=None, timeout=6.0, blinks=2):
        """Blocking blink challenge (call from the voice thread). With `name`, the face must be the confirmed
        match for that person; otherwise the largest face. True once it blinks `blinks` times within `timeout`."""
        start = time.time()
        with self._lock:
            if not self.emotion.available:
                return False
            self._challenge_until = start + timeout + 1.0
            t = next((x for x in self._tracks.values() if x.name == name), None) if name else \
                (self._box_track.get(self._primary_box) if self._primary_box else None)
            if t is None:
                return False
            tid, n0 = t.id, t.blink_count
        try:
            while time.time() - start < timeout:
                time.sleep(0.1)
                with self._lock:
                    cur = self._tracks.get(tid)
                    if cur is None:
                        return False
                    if cur.blink_count - n0 >= blinks:
                        return True
            return False
        finally:
            with self._lock:
                self._challenge_until = 0.0
