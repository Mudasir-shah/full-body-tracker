"""Run the Full-Body Tracker desktop app."""

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .face import FACE_POINTS
from .parts import PART_NAMES, SKELETON_VIEW, find_part
from .recording import DemoFrame, DemoRecorder
from .stream import TrackingSession
from .tracking import LANDMARK_NAMES
from .views import CENTER, DARK, FONT, LEFT, RIGHT, camera_overlay, draw_3d, focus_overlay
from .vlm import VLM_MODEL, VLM_PORT, describe_frame, tracked_regions


BG = "#101721"
PANEL = "#182432"
TEXT = "#eef5fb"
MUTED = "#a6b8cb"
LINE = "#304054"
MINT = "#87e9cf"
ALERT = "#ffbf93"


def label(parent, text="", *, size=10, color=TEXT, bg=PANEL, bold=False, **kwargs):
    weight = "bold" if bold else "normal"
    return tk.Label(parent, text=text, font=(FONT, size, weight), fg=color, bg=bg, **kwargs)


def button(parent, text, command, *, primary=False):
    bg, fg, active = (MINT, DARK, "#acfae4") if primary else ("#263748", TEXT, "#354a60")
    return tk.Button(
        parent, text=text, command=command, font=(FONT, 10, "bold"),
        background=bg, foreground=fg, activebackground=active, activeforeground=fg,
        disabledforeground="#90a4b7", relief=tk.FLAT, borderwidth=0,
        padx=13, pady=7, cursor="hand2", highlightthickness=1, highlightbackground=bg,
        highlightcolor=MINT,
    )


def toggle(parent, text, variable, command, bg=BG):
    return tk.Checkbutton(
        parent, text=text, variable=variable, command=command,
        bg=bg, fg=TEXT, activebackground=bg, activeforeground=TEXT,
        selectcolor=PANEL, font=(FONT, 10), highlightthickness=1, highlightbackground=bg,
        highlightcolor=MINT, cursor="hand2", padx=4, pady=3,
    )


class TrackerApp:
    def __init__(self, root, model_dir, camera_index=0, fast=False, vlm_port=VLM_PORT):
        self.root = root
        self.model_dir = model_dir
        self.fast = fast
        self.vlm_port = vlm_port
        self.vlm_busy = False
        self.vlm_results = Queue(maxsize=1)
        self.vlm_text = None
        self.session = None
        self.recorder = None
        self.frame = None
        self.display_image = None
        self.detail_image = None
        self.redraw = True
        self.close_deadline = None
        self.yaw, self.pitch = 0.0, 13.0
        self.drag_origin = None
        self.camera_index = tk.StringVar(value=str(camera_index))
        self.mirror = tk.BooleanVar(value=True)
        self.names = tk.BooleanVar(value=True)
        self.fingers = tk.BooleanVar(value=True)
        self.dense_face = tk.BooleanVar(value=False)
        self.selected_part = tk.StringVar(value=SKELETON_VIEW)
        self.detail_status = tk.StringVar(value="Drag to rotate  ·  Estimated depth")
        self.joint_count = tk.StringVar(value="—")
        self.hand_count = tk.StringVar(value="—")
        self.face_count = tk.StringVar(value="—")
        self.gesture = tk.StringVar(value="—")
        self.update_rate = tk.StringVar(value="—")
        self.inference_time = tk.StringVar(value="—")
        self.hint = tk.StringVar(value="Stand facing the camera with your head, hands, and feet in view.")

        self.root.title("Full-Body Tracker")
        self.root.configure(bg=BG)
        self.root.minsize(980, 620)
        width = min(1300, self.root.winfo_screenwidth() - 40)
        height = min(800, self.root.winfo_screenheight() - 75)
        self.root.geometry(f"{max(980, width)}x{max(620, height)}")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda _event: self.stop())
        self.build()
        self.poll()

    def build(self):
        shell = tk.Frame(self.root, bg=BG, padx=22, pady=17)
        shell.pack(fill=tk.BOTH, expand=True)
        shell.grid_columnconfigure(0, weight=1)
        shell.grid_rowconfigure(2, weight=1)

        header = tk.Frame(shell, bg=BG)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        label(header, "Full-Body Tracker", size=23, bg=BG, bold=True).pack(side=tk.LEFT)
        self.status = label(header, "Camera idle", size=11, color=MUTED, bg=BG, bold=True)
        self.status.pack(side=tk.RIGHT, pady=8)

        toolbar = tk.Frame(shell, bg=BG)
        toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        self.start_button = button(toolbar, "Start camera", self.toggle_source, primary=True)
        self.start_button.pack(side=tk.LEFT, padx=(0, 12))

        label(toolbar, "Camera", bg=BG, color=MUTED).pack(side=tk.LEFT, padx=(0, 6))
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Camera.TCombobox", fieldbackground=PANEL, background=PANEL,
            foreground=TEXT, arrowcolor=TEXT, selectbackground=PANEL,
            selectforeground=TEXT, bordercolor=LINE, padding=4,
        )
        style.map("Camera.TCombobox", fieldbackground=[("readonly", PANEL)])
        camera_numbers = sorted({*range(10), int(self.camera_index.get())})
        self.camera_select = ttk.Combobox(
            toolbar, values=camera_numbers, textvariable=self.camera_index,
            width=3, state="readonly", style="Camera.TCombobox",
        )
        self.camera_select.pack(side=tk.LEFT, padx=(0, 12))
        self.open_button = button(toolbar, "Open video", self.open_video)
        self.open_button.pack(side=tk.LEFT)
        self.record_button = button(toolbar, "Record demo", self.toggle_recording)
        self.record_button.configure(state=tk.DISABLED)
        self.record_button.pack(side=tk.LEFT, padx=(12, 0))
        self.describe_button = button(toolbar, "Describe frame", self.describe_snapshot)
        self.describe_button.configure(state=tk.DISABLED)
        self.describe_button.pack(side=tk.LEFT, padx=(10, 0))

        toggle(toolbar, "Finger detail", self.fingers, self.set_fingers).pack(side=tk.RIGHT)
        toggle(toolbar, "Part labels", self.names, self.invalidate).pack(side=tk.RIGHT, padx=7)
        toggle(toolbar, "Mirror", self.mirror, self.invalidate).pack(side=tk.RIGHT)

        panels = tk.Frame(shell, bg=BG)
        panels.grid(row=2, column=0, sticky="nsew")
        panels.grid_rowconfigure(0, weight=1)
        panels.grid_columnconfigure(0, weight=3, uniform="panels")
        panels.grid_columnconfigure(1, weight=1, minsize=300, uniform="panels")

        camera_panel = self.panel(panels)
        camera_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        camera_bar = tk.Frame(camera_panel, bg=PANEL, padx=12, pady=8)
        camera_bar.pack(fill=tk.X)
        self.camera_title = label(camera_bar, "Camera view", bold=True)
        self.camera_title.pack(side=tk.LEFT)
        label(camera_bar, "Right", color=RIGHT, size=9).pack(side=tk.RIGHT)
        label(camera_bar, "Left", color=LEFT, size=9).pack(side=tk.RIGHT, padx=(0, 11))
        label(camera_bar, "Center", color=CENTER, size=9).pack(side=tk.RIGHT, padx=(0, 11))
        toggle(camera_bar, "Face mesh", self.dense_face, self.invalidate, bg=PANEL).pack(side=tk.RIGHT, padx=(0, 10))
        self.camera_view = tk.Canvas(camera_panel, background=DARK, highlightthickness=0, width=1, height=1)
        self.camera_view.pack(fill=tk.BOTH, expand=True)
        self.camera_view.bind("<Configure>", self.invalidate)

        sidebar = tk.Frame(panels, bg=BG)
        sidebar.grid(row=0, column=1, sticky="nsew")
        view_panel = self.panel(sidebar)
        view_panel.pack(fill=tk.BOTH, expand=True)
        view_bar = tk.Frame(view_panel, bg=PANEL, padx=11, pady=5)
        view_bar.pack(fill=tk.X)
        self.part_select = ttk.Combobox(
            view_bar, textvariable=self.selected_part, values=PART_NAMES, width=18,
            state="readonly", style="Camera.TCombobox",
        )
        self.part_select.pack(side=tk.LEFT, padx=(0, 5))
        self.part_select.bind("<<ComboboxSelected>>", self.invalidate)
        button(view_bar, "Reset view", self.reset_view).pack(side=tk.RIGHT)
        self.skeleton_view = tk.Canvas(view_panel, background=DARK, highlightthickness=0, width=1, height=1)
        self.skeleton_view.pack(fill=tk.BOTH, expand=True)
        self.skeleton_view.bind("<Configure>", self.invalidate)
        self.skeleton_view.bind("<ButtonPress-1>", self.start_drag)
        self.skeleton_view.bind("<B1-Motion>", self.rotate_view)
        label(view_panel, textvariable=self.detail_status, color=MUTED, size=9, pady=7).pack(fill=tk.X)

        metrics = self.panel(sidebar)
        metrics.pack(fill=tk.X, pady=(12, 0))
        stats = tk.Frame(metrics, bg=PANEL, padx=12, pady=8)
        stats.pack(fill=tk.X)
        stats.grid_columnconfigure(1, weight=1)
        for row, (text, variable) in enumerate((
            ("Body points visible", self.joint_count),
            ("Face points visible", self.face_count),
            ("Hands tracked", self.hand_count),
            ("Pose recognized", self.gesture),
            ("Updates per second", self.update_rate),
            ("Inference time", self.inference_time),
        )):
            label(stats, text, color=MUTED).grid(row=row, column=0, sticky="w", pady=4)
            label(stats, textvariable=variable, bold=True).grid(row=row, column=1, sticky="e", pady=4)

        label(shell, textvariable=self.hint, bg=BG, color=MUTED, anchor="w", justify="left",
              wraplength=910, pady=5).grid(row=3, column=0, sticky="ew", pady=(8, 0))

    @staticmethod
    def panel(parent):
        return tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=LINE)

    def invalidate(self, _event=None):
        self.redraw = True

    def reset_view(self):
        self.selected_part.set(SKELETON_VIEW)
        self.yaw, self.pitch = 0.0, 13.0
        self.invalidate()

    def start_drag(self, event):
        self.drag_origin = event.x, event.y, self.yaw, self.pitch

    def rotate_view(self, event):
        if self.selected_part.get() != SKELETON_VIEW:
            return
        x, y, yaw, pitch = self.drag_origin
        self.yaw = (yaw + 0.8 * (event.x - x)) % 360
        self.pitch = max(-65, min(65, pitch + 0.7 * (event.y - y)))
        self.invalidate()

    def set_fingers(self):
        if self.session is not None:
            self.session.set_finger_detail(self.fingers.get())
        detection = self.frame.detection if self.frame is not None else None
        self.show_hand_count(detection)
        self.invalidate()

    def show_hand_count(self, detection):
        value = f"{len(detection.hands)} / 2" if detection is not None else "—"
        self.hand_count.set(value if self.fingers.get() else "Off")

    def toggle_source(self):
        if self.session is None:
            self.start(int(self.camera_index.get()))
        else:
            self.stop()

    def open_video(self):
        path = filedialog.askopenfilename(
            title="Open a video", filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.webm"), ("All files", "*.*")]
        )
        if path:
            self.start(Path(path))

    def start(self, source):
        self.clear_frame()
        session = TrackingSession(source, self.model_dir, finger_detail=self.fingers.get(), fast=self.fast)
        self.session = session
        self.mirror.set(session.camera)
        self.camera_title.configure(text="Camera view" if session.camera else "Video view")
        self.start_button.configure(text="Stop camera" if session.camera else "Stop video")
        self.open_button.configure(state=tk.DISABLED)
        self.camera_select.configure(state=tk.DISABLED)
        self.status.configure(text=session.status, fg=MUTED)
        self.hint.set("Keep your head, hands, and feet in view. Try raising both arms, a T-pose, or a squat.")
        session.start()

    def stop(self):
        self.stop_recording()
        if self.session is None:
            return
        self.session.stop()
        self.start_button.configure(state=tk.DISABLED)
        self.status.configure(text="Stopping", fg=MUTED)

    def demo_frame(self):
        return DemoFrame(self.frame, self.mirror.get(), self.names.get(), self.fingers.get(),
                         self.yaw, self.pitch, self.dense_face.get(), self.selected_part.get())

    def describe_snapshot(self):
        if self.frame is None or self.vlm_busy:
            return
        frame = self.frame
        selected = self.selected_part.get()
        regions = tracked_regions(frame.detection, self.fingers.get())
        self.vlm_busy = True
        self.describe_button.configure(state=tk.DISABLED)

        panel = tk.Toplevel(self.root)
        panel.title("Frame description")
        panel.configure(bg=PANEL, padx=16, pady=14)
        label(panel, f"Local model  ·  {VLM_MODEL}", bold=True, anchor="w").pack(fill=tk.X)
        label(panel, f"Tracked regions  ·  {', '.join(regions) or 'None'}",
              wraplength=510, justify="left", anchor="w", color=MUTED, pady=9).pack(fill=tk.X)
        self.vlm_text = tk.Text(panel, width=64, height=7, wrap="word", padx=10, pady=9,
                                fg=TEXT, bg=DARK, relief=tk.FLAT, font=(FONT, 11))
        self.vlm_text.pack(fill=tk.BOTH, expand=True)
        self.set_description("Describing this frame…")
        button(panel, "Close", panel.destroy).pack(anchor="e", pady=(9, 0))

        def request():
            try:
                summary = describe_frame(frame.image, regions, frame.detection.gesture, selected, self.vlm_port)
            except Exception as error:
                summary = str(error)
            self.vlm_results.put(summary)

        Thread(target=request, name="frame-description", daemon=True).start()

    def set_description(self, value):
        if self.vlm_text is not None and self.vlm_text.winfo_exists():
            self.vlm_text.configure(state=tk.NORMAL)
            self.vlm_text.delete("1.0", tk.END)
            self.vlm_text.insert("1.0", value)
            self.vlm_text.configure(state=tk.DISABLED)

    def poll_description(self):
        try:
            summary = self.vlm_results.get_nowait()
        except Empty:
            pass
        else:
            self.vlm_busy = False
            self.set_description(summary)
        self.describe_button.configure(state=tk.NORMAL if self.frame is not None and not self.vlm_busy else tk.DISABLED)

    def toggle_recording(self):
        if self.recorder is not None:
            self.stop_recording()
        elif self.session is not None and self.frame is not None:
            name = filedialog.asksaveasfilename(
                parent=self.root, title="Save demo video", initialfile="FullBodyTrackerDemo.mp4",
                filetypes=[("MP4 video", "*.mp4")], defaultextension=".mp4",
            )
            if name and self.session is not None and self.frame is not None:
                path = Path(name)
                if path.suffix.lower() != ".mp4":
                    messagebox.showerror("Use an MP4 filename", "Save the demo with the .mp4 extension.",
                                         parent=self.root)
                    return
                self.recorder = DemoRecorder(path, self.demo_frame())
                self.recorder.start()
                self.record_button.configure(text="Stop recording")

    def stop_recording(self):
        if self.recorder is not None:
            self.recorder.stop()
            self.record_button.configure(text="Saving demo…", state=tk.DISABLED)

    def poll_recording(self):
        recorder = self.recorder
        if recorder is not None and recorder.done.is_set():
            self.recorder = None
            self.record_button.configure(text="Record demo")
            if self.close_deadline is None:
                if recorder.error:
                    messagebox.showerror("Demo could not save", recorder.error, parent=self.root)
                else:
                    messagebox.showinfo("Demo saved", str(recorder.path), parent=self.root)
        if self.recorder is None:
            active = self.session is not None and not self.session.stopping.is_set()
            self.record_button.configure(state=tk.NORMAL if active and self.frame is not None else tk.DISABLED)

    def clear_frame(self):
        self.frame = None
        self.joint_count.set("—")
        self.face_count.set("—")
        self.show_hand_count(None)
        self.gesture.set("—")
        self.update_rate.set("—")
        self.inference_time.set("—")
        self.invalidate()

    def poll(self):
        if self.session is not None:
            session = self.session
            packet = session.pop_latest()
            if packet is not None and not session.stopping.is_set():
                self.frame = packet
                self.show_metrics(packet)
                self.invalidate()
            if session.done.is_set():
                self.finish_session(session)
            elif self.frame is None and not session.stopping.is_set():
                self.status.configure(text=session.status, fg=MUTED)
        if self.redraw:
            self.redraw = False
            self.paint()
        self.poll_recording()
        self.poll_description()
        self.root.after(16, self.poll)

    def finish_session(self, session):
        self.stop_recording()
        self.session = None
        self.start_button.configure(text="Start camera", state=tk.NORMAL)
        self.open_button.configure(state=tk.NORMAL)
        self.camera_select.configure(state="readonly")
        if session.error:
            self.clear_frame()
            self.status.configure(text="Unable to track this source", fg=ALERT)
            self.hint.set(session.error)
        elif session.stopping.is_set():
            self.clear_frame()
            self.status.configure(text="Stopped", fg=MUTED)
            self.hint.set("Start the camera or open a video to track your movement.")
        else:
            self.status.configure(text=session.status, fg=MUTED)
            self.hint.set("Video finished. The last tracked frame stays available for inspection.")

    def show_metrics(self, packet):
        detection = packet.detection
        body = detection.body
        self.joint_count.set(f"{int(body.visible.sum()) if body else 0} / {len(LANDMARK_NAMES)}")
        self.face_count.set(f"{int(detection.face.visible.sum()) if detection.face else 0} / {FACE_POINTS}")
        self.show_hand_count(detection)
        self.gesture.set(detection.gesture or "—")
        self.update_rate.set(f"{packet.updates_per_second:.1f}" if packet.updates_per_second else "—")
        self.inference_time.set(f"{packet.processed_ms:.0f} ms")
        if body is None and detection.face is not None:
            self.status.configure(text="Tracking face", fg=MINT)
            hint = "Select an eye, iris, or another region in the inspector for a close-up."
        elif body is None and detection.hands and self.fingers.get():
            self.status.configure(text="Tracking hands", fg=MINT)
            hint = "Step back until your head and feet are visible to add full-body tracking."
        elif body is None:
            self.status.configure(text="Looking for a person", fg=MUTED)
            hint = "Face the camera in good light. Step back until your head and feet fit in the frame."
        elif body.full_body_visible:
            self.status.configure(text="Tracking full body", fg=MINT)
            hint = "Hold a T-pose, raise both arms, or try a squat to see the pose label."
        else:
            self.status.configure(text="Tracking partial body", fg=ALERT)
            hint = "Step back or tilt the camera to bring your head, hands, and feet into view."
        if detection.hand_error and self.fingers.get():
            hint = "A hand tracking model could not load. Restart to check the model files."
        if detection.face_error:
            hint = "The face model could not load. Restart to check the model files."
        self.hint.set(hint)

    def paint(self):
        view = self.camera_view
        width, height = view.winfo_width(), view.winfo_height()
        view.delete("display")
        if self.frame is None:
            self.display_image = None
            view.create_text(width / 2, height / 2, text="Start the camera to see your joints",
                             font=(FONT, 13), fill=MUTED, tags="display")
            body = None
        else:
            overlay = camera_overlay(
                self.frame.image, self.frame.detection, width, height,
                self.mirror.get(), self.names.get(), self.fingers.get(),
                self.dense_face.get(), self.selected_part.get(),
            )
            self.display_image = ImageTk.PhotoImage(Image.fromarray(overlay))
            view.create_image(width / 2, height / 2, image=self.display_image, tags="display")
            body = self.frame.detection.body
            if self.recorder is not None and not self.recorder.stopping.is_set():
                self.recorder.present(self.demo_frame())
        self.paint_detail(body)

    def paint_detail(self, body):
        view = self.skeleton_view
        view.delete("detail")
        selected = self.selected_part.get()
        if selected == SKELETON_VIEW:
            self.detail_image = None
            self.detail_status.set("Drag to rotate  ·  Estimated depth")
            draw_3d(view, body, self.yaw, self.pitch)
            return
        view.delete("projection")
        part = find_part(self.frame.detection, selected, self.fingers.get()) if self.frame is not None else None
        width, height = view.winfo_width(), view.winfo_height()
        if part is None:
            self.detail_image = None
            self.detail_status.set("Waiting for a visible region")
            view.create_text(width / 2, height / 2, text=f"{selected} is out of tracking view",
                             font=(FONT, 10), fill=MUTED, tags="detail", width=max(1, width - 20))
            return
        crop = focus_overlay(self.frame.image, part, selected, width, height, self.mirror.get())
        self.detail_image = ImageTk.PhotoImage(Image.fromarray(crop))
        view.create_image(width / 2, height / 2, image=self.detail_image, tags="detail")
        count = len(part.points)
        self.detail_status.set(f"{selected}  ·  {count} tracked {'point' if count == 1 else 'points'}")

    def close(self):
        camera_busy = self.session is not None and not self.session.done.is_set()
        saving = self.recorder is not None and not self.recorder.done.is_set()
        if not camera_busy and not saving:
            self.root.destroy()
            return
        if self.close_deadline is None:
            self.close_deadline = monotonic() + 3
            self.stop()
        if saving or monotonic() < self.close_deadline:
            self.root.after(50, self.close)
        else:
            self.root.destroy()


def run_window(model_dir, camera_index, video, fast=False, vlm_port=VLM_PORT):
    root = tk.Tk()
    app = TrackerApp(root, model_dir, camera_index=camera_index, fast=fast, vlm_port=vlm_port)
    if video is not None:
        root.after_idle(lambda: app.start(video))
    root.mainloop()
