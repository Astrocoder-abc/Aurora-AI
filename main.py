"""
Aurora - voice + gesture holographic dashboard.  python main.py
F11 fullscreen | ESC or 'q' (debug window) quits.
Say "Aurora ..." (see README / jarvis_ui/voice_assistant.py for the full command list).
Gestures: move hand = rotate, twist = roll, fist+pull = zoom, point = select orbit, pinch = reshape/pan,
peace = snapshot, thumbs down = reset, OK = play/pause, rock sign + up/down = volume,
swipe = theme/brightness, two hands = zoom/roll.
"""
import os
import sys
import time

import threading

from jarvis_ui.boot_sequence import BootSequence

# Imported by load_modules() on a worker thread while the splash plays.
cv2 = Hologram = VoiceAssistant = NullVoice = FaceID = BackgroundTracker = None
ambient_intelligence = None
system_control = addons = dashboard_modes = system_monitor = task_engine = self_diagnostics = procedural_construction = construction_generator = None

GESTURE_TO_STATE = {"open_palm": "listening", "fist": "speaking"}
SNAPSHOT_DIR = "snapshots"
DETECT_EVERY = 3            # run face detection every Nth frame (big FPS win, recognition is 2 Hz anyway)
RECOGNITION_INTERVAL = 0.5
FORGET_AFTER = 20.0         # seconds without a match before the same person is greeted again


def save_snapshot(frame):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    path = os.path.join(SNAPSHOT_DIR, f"jarvis_{int(time.time())}.png")
    cv2.imwrite(path, frame)
    print(f"Snapshot saved: {path}")


class BootLog:
    """Buffers log lines until the hologram exists, then forwards them to its event log."""

    def __init__(self):
        self.buf, self.sink = [], None

    def __call__(self, text):
        if self.sink:
            self.sink(text)
        else:
            self.buf.append(text)

    def attach(self, sink):
        self.sink = sink
        for text in self.buf:
            sink(text)
        self.buf.clear()


def create_voice(face_id, log):
    """Builds the voice assistant without a hologram (attach_voice completes it once the window exists)."""
    try:
        return VoiceAssistant(None, face_id, on_log=log)
    except Exception:
        import traceback
        print("VoiceAssistant setup failed, continuing without voice:", flush=True)
        traceback.print_exc()
        return NullVoice()


def attach_voice(voice, face_id, hologram):
    voice.hologram = hologram
    face_id._log = hologram.log_event
    try:
        from jarvis_ui import aurora_plus       # cowork, network hub, offline mode, file search
        aurora_plus.install(voice, hologram)
    except Exception:
        import traceback
        print("Aurora Plus unavailable, continuing without it:", flush=True)
        traceback.print_exc()
    voice.start()


def load_modules(splash, state):
    """Worker thread: heavy imports, hand tracker, face recognition and voice, reported to the splash log."""
    global cv2, Hologram, VoiceAssistant, NullVoice, FaceID, BackgroundTracker
    global system_control, addons, dashboard_modes, system_monitor, task_engine, self_diagnostics, procedural_construction
    global construction_generator
    global ambient_intelligence
    try:
        splash.note("loading core libraries")
        import cv2
        from jarvis_ui.hologram import Hologram
        from jarvis_ui.voice_assistant import VoiceAssistant, NullVoice
        from jarvis_ui.face_id import FaceID
        from jarvis_ui import system_control, addons, dashboard_modes, system_monitor, task_engine, self_diagnostics, procedural_construction
        from jarvis_ui import construction_generator
        from jarvis_ui import ambient_intelligence
        from jarvis_ui.hand_tracker import BackgroundTracker
        log = state["log"] = BootLog()
        splash.note("loading gesture tracking engine")
        state["tracker"] = BackgroundTracker(addons.TipHandTracker(camera_index=0))
        splash.note("loading face recognition")
        state["face_id"] = FaceID(on_log=log)
        splash.note("booting voice pipeline")
        state["voice"] = create_voice(state["face_id"], log)
    except BaseException as e:
        state["error"] = e


def main():
    splash = BootSequence()                 # opens first, before anything heavy is imported
    state = {}
    worker = threading.Thread(target=load_modules, args=(splash, state), daemon=True)
    worker.start()
    splash.run(lambda: not worker.is_alive())
    splash.close()
    if splash.quit:
        os._exit(0)
    if "error" in state:
        raise state["error"]
    tracker, face_id, voice = state["tracker"], state["face_id"], state["voice"]
    hologram = Hologram()                   # the main window opens only now
    state["log"].attach(hologram.log_event)
    attach_voice(voice, face_id, hologram)
    face_id.load_models_async()             # deep recognition + expression models (downloads once)
    drawer = addons.GestureDrawer(hologram, speak=voice.speak_now, on_log=hologram.log_event)
    hologram.drawer, voice.drawer = drawer, drawer
    addons.install(hologram, drawer)
    procedural_construction.install(hologram)
    construction_generator.install(hologram, voice)
    dashboard_modes.install(hologram, voice)
    system_monitor.start(hologram, voice)
    governor = system_monitor.PerformanceGovernor(hologram, tracker, voice)
    governor.start()
    task_engine.install(hologram, voice)
    self_diagnostics.install(hologram, voice)
    ambient_intelligence.install(hologram, voice)    # after task_engine/self_diagnostics: it wraps their hooks

    last_debug_frame, prev_time, frame_i = None, time.time(), 0
    volume_prev_pitch = None
    faces, last_check, last_seen, last_dbg, recognized = [], 0.0, {}, 0.0, set()

    try:
        while True:
            now = time.time()
            dt = max(1e-4, now - prev_time)
            prev_time = now

            hologram.process_events()
            if hologram.should_quit:
                break

            result, debug_frame = tracker.read()
            drawer.update(result.hands[0] if result.detected else None)

            if debug_frame is not None:
                last_debug_frame = debug_frame
                raw = getattr(tracker, "raw_frame", None)
                voice.latest_frame = raw if raw is not None else debug_frame
                frame_i += 1
                src = voice.latest_frame
                gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
                if frame_i % governor.detect_every == 0 or face_id.enrolling:
                    faces = face_id.detect_faces(gray, src)

                if hologram.mode == "telemetry":
                    reader = getattr(voice, "active_reader", voice.telemetry)
                    hologram.update_telemetry(reader.latest, reader.connected and not reader.is_stale())
                voice.game_session.set_fps(hologram._fps)
                if voice.experiment.active:
                    voice.experiment.maybe_log_sensor(voice.telemetry.latest)

                # ---- face enrollment (explicit request only) ----
                if voice.pending_enrollment_name and not face_id.enrolling:
                    name, voice.pending_enrollment_name = voice.pending_enrollment_name, None
                    if not face_id.start_enrollment(name):
                        hologram.log_event("FACE: enrollment unavailable")
                        voice.speak_now("Face recognition isn't available on this system. Say 'check face recognition' for details.")
                if face_id.enrolling:
                    res = face_id.feed_enrollment(gray, faces, src)
                    if res:
                        ok, name, msg = res
                        hologram.log_event(f"FACE: enrollment {'ok' if ok else 'failed'}")
                        voice.speak_now(f"Got it, I'll recognize you as {name} from now on." if ok else msg)
                # ---- recognition (throttled) ----
                elif faces and now - last_check > governor.recognition_interval:
                    last_check = now
                    for box in faces[:3]:
                        name, dist = face_id.recognize(gray, box, src)
                        if name:
                            last_seen[name] = now
                            if name not in recognized:
                                recognized.add(name)
                                idx = face_id.get_theme_index(name)
                                if idx is not None and len(recognized) == 1:
                                    hologram.set_theme_index(idx)
                                hologram.log_event(f"FACE: recognized {name}")
                                voice.speak_now(f"Welcome back, {name}.")
                        elif dist is not None and face_id.people and now - last_dbg > 5:
                            last_dbg = now
                            hologram.log_event(f"FACE: no match (distance {dist:.0f}, limit {face_id.limit:.0f})")
                for gone in [n for n in recognized if now - last_seen.get(n, 0.0) > FORGET_AFTER]:
                    recognized.discard(gone)
                face_id.observe(src)                # expression + blink analysis (self-throttled)

            if result.detected:
                p = result.hands[0]
                if drawer.active:       # hold rotation steady while drawing
                    hologram.update(hologram.rotation_y / 90, hologram.rotation_x / 60, 0.0, target_dt=dt)
                else:
                    hologram.update(p.yaw_norm, p.pitch_norm, p.pinch_amount, target_dt=dt)
                gesture_state, pinch_pulse = GESTURE_TO_STATE.get(p.gesture, "idle"), p.pinch_amount

                if p.gesture == "pinch":
                    if hologram.selected_index is not None:
                        hologram.edit_selected_orbit(p.pitch_norm, p.yaw_norm, dt)
                    elif result.pan_delta != (0.0, 0.0):
                        hologram.apply_pan_delta(*result.pan_delta)

                if p.gesture == "rock_sign":       # hand up = louder
                    if volume_prev_pitch is not None:
                        delta = volume_prev_pitch - p.pitch_norm
                        if abs(delta) > 0.003:
                            v = system_control.adjust_volume_percent(round(delta * 150))
                            if v is not None:
                                hologram.log_event(f"VOLUME: {v}%")
                    volume_prev_pitch = p.pitch_norm
                else:
                    volume_prev_pitch = None
            else:
                hologram.update(0, 0, 0.0, target_dt=dt)
                gesture_state, pinch_pulse, volume_prev_pitch = "idle", 0.0, None

            hologram.set_state(voice.state if voice.state != "idle" else gesture_state)

            if result.zoom_delta:
                hologram.apply_zoom_delta(result.zoom_delta)
            if result.roll_delta:
                hologram.apply_roll_delta(result.roll_delta)
            pres = getattr(getattr(hologram, "modes", None), "presentation", None)
            if result.swipe in ("left", "right") and pres is not None and pres.active:
                pres.step_async(1 if result.swipe == "left" else -1)     # swipe left = next slide while presenting
            elif result.swipe == "left":
                hologram.cycle_theme(-1)
            elif result.swipe == "right":
                hologram.cycle_theme(1)
            elif result.swipe == "up":
                hologram.adjust_brightness(0.15)
            elif result.swipe == "down":
                hologram.adjust_brightness(-0.15)

            for _, gesture in result.events:
                if gesture == "point" and not drawer.active:
                    hologram.select_next_orbit()
                    hologram.trigger_flash("point", 0.6)
                    hologram.log_event(f"SELECT -> {'orbit %d' % (hologram.selected_index + 1) if hologram.selected_index is not None else 'none'}")
                elif gesture == "peace" and last_debug_frame is not None:
                    save_snapshot(last_debug_frame)
                    hologram.trigger_flash("peace")
                    hologram.log_event("SNAPSHOT captured")
                elif gesture == "thumbs_down":
                    hologram.trigger_flash("thumbs_down")
                    hologram.reset_orbits()
                    hologram.log_event("RESET orbits")
                elif gesture == "ok_sign":
                    system_control.media_play_pause()
                    hologram.trigger_flash("ok_sign")
                    hologram.log_event("MEDIA: play/pause (gesture)")
                elif gesture == "thumbs_up" and getattr(hologram, "construction", None) and hologram.construction.gesture_select_next():
                    hologram.trigger_flash("thumbs_up")
                    hologram.log_event(f"SELECT -> part {hologram.construction.selected_part or 'none'}")
                elif gesture in ("thumbs_up", "rock_sign", "throw"):
                    hologram.trigger_flash(gesture)
                    hologram.log_event(f"{gesture.upper()} detected")

            sel = (f"Editing orbit {hologram.selected_index + 1}/{len(hologram.orbits)}"
                   if hologram.selected_index is not None else "No orbit selected (point to select)")
            hud = [f"Zoom {hologram.zoom:.2f}  FPS {hologram._fps:.0f}", sel, f"Voice: {'ready' if voice.enabled else 'off'}"]
            hud += [f"H{i + 1} ({h.handedness[:1]}): {h.gesture} x{h.finger_count}" for i, h in enumerate(result.hands)]
            if face_id.emotion.active:
                hud.append(f"Mood: {face_id.emotion.label} {face_id.emotion.confidence * 100:.0f}%")
            hologram.set_hud_lines(hud)

            hologram.render(pinch_amount=pinch_pulse)
            if debug_frame is not None:
                cv2.imshow("Aurora - hand tracking debug", debug_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback
        print("MAIN LOOP CRASHED:", flush=True)
        traceback.print_exc()
        input("Press Enter to close...")
    finally:
        voice.stop()
        tracker.close()
        hologram.close()
        cv2.destroyAllWindows()
        sys.exit(0)


if __name__ == "__main__":
    main()
