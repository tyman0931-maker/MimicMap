import asyncio
import hashlib
import logging
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from mimicmap.logging_setup import (
    configure_logging,
    configure_tracking_logging,
    log_callback_exception,
    log_tracking_frame,
)
from mimicmap.runtime_paths import resource_path

LOG_PATH = configure_logging()

from mimicmap.engine import Engine
from mimicmap.custom_parameters import (
    CUSTOM_SIGNAL_NAMES,
    compute_custom_outputs,
    normalize_custom_parameters,
)
from mimicmap.camera_devices import camera_choice_labels, enumerate_camera_devices
from mimicmap.gui_settings import load_settings, save_settings
from mimicmap.hybrid import HybridFusionSource
from mimicmap.sources import MediaPipeSource, VoiceTracker, VOICE_PARAMETER_IDS
from mimicmap.vts import DEFAULT_PARAMETER_IDS, VTSClient


ROOT = resource_path("mimicmap")

COLORS = {
    "background": "#111318",
    "surface": "#1A1D24",
    "surface_hover": "#252A35",
    "border": "#303541",
    "text": "#F2F4F8",
    "muted": "#A1A8B5",
    "accent": "#8B7CFF",
    "accent_active": "#7566E8",
    "danger": "#D75B70",
    "preview": "#090A0D",
}


def parameter_test_id(name):
    normalized = "".join(character for character in name if character.isalnum())
    base = f"MMTest{normalized}"
    if len(base) <= 32:
        return base
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{base[:23]}{digest}"


def _saved_text(settings, name, default):
    value = settings.get(name, default)
    if isinstance(value, (str, int, float)):
        return str(value)
    return default


def _saved_level(settings, name, default=50, maximum=100):
    if not isinstance(settings, dict):
        return default
    try:
        value = round(float(settings.get(name, default)))
    except (TypeError, ValueError):
        return default
    return max(0, min(maximum, value))


class Launcher:
    def __init__(self):
        try:
            settings = load_settings()
        except (OSError, ValueError) as exc:
            print(f"Не удалось загрузить настройки MimicMap: {exc}")
            settings = {}

        self.worker = None
        self.stop_event = threading.Event()
        self.preview_updates = queue.Queue(maxsize=2)
        self.camera_scan_results = queue.Queue()
        self.camera_scan_in_progress = False
        self.camera_scan_stop = threading.Event()
        self.camera_choices = {}
        self.camera_last_scan_error = None
        self.diagnostics_window = None
        self.diagnostics_canvas = None
        self.diagnostics_open = False
        self.fusion_flow_window = None
        self.fusion_flow_canvas = None
        self.fusion_flow_lock = threading.Lock()
        self.fusion_flow_metrics = None
        self.fusion_flow_updated_at = None
        self.calibrate_button = None
        self.fusion_calibration_hint = None
        self.latest_preview = (None, None)
        self.ui_callbacks = queue.Queue()
        self.sensitivity_lock = threading.Lock()
        self.tracker_status_lock = threading.Lock()
        self.tracker_status_signature = None
        self.tracker_status_state = "stopped"
        self.tracker_status_message = "●  ОСТАНОВЛЕНО"
        self.tracker_status_style = "Status.TLabel"
        self.tracking_started_at = None
        self.osf_last_online_at = None
        self.last_calibration_percent = None
        saved_sensitivities = settings.get("sensitivities")
        sensitivity_defaults = {
            "blink": 50,
            "eye_open": 50,
            "mouth_open": 50,
            "smile": 50,
            "brows": 50,
            "brow_deadzone": 12,
            "brow_smoothing": 65,
            "brow_left_gain": 100,
            "brow_right_gain": 100,
            "tongue_threshold": 62,
            "tongue_min_duration": 1000,
        }
        self.sensitivities = {
            name: _saved_level(
                saved_sensitivities,
                name,
                default,
                maximum=(
                    300 if name in ("brow_left_gain", "brow_right_gain")
                    else 3000 if name == "tongue_min_duration"
                    else 95 if name == "tongue_threshold"
                    else 100
                ),
            )
            for name, default in sensitivity_defaults.items()
        }
        self.sensitivities["brow_deadzone"] = min(
            30, self.sensitivities["brow_deadzone"]
        )
        self.sensitivities["brow_smoothing"] = min(
            90, self.sensitivities["brow_smoothing"]
        )
        profile_engine = Engine.from_file(ROOT / "profile.json")
        self.profile_parameter_ids = [rule.id for rule in profile_engine.rules]
        self.profile_parameter_ranges = {
            rule.id: tuple(rule.out_range) for rule in profile_engine.rules
        }
        custom_parameter_error = None
        try:
            self.custom_parameters = normalize_custom_parameters(
                settings.get("custom_parameters", []),
                reserved_ids=self.profile_parameter_ids,
            )
        except ValueError as exc:
            self.custom_parameters = []
            custom_parameter_error = str(exc)
        self.output_parameter_ids = (
            self.profile_parameter_ids + [item["id"] for item in self.custom_parameters]
        )
        saved_live2d_ids = settings.get("known_live2d_parameter_ids", [])
        if not isinstance(saved_live2d_ids, list):
            saved_live2d_ids = []
        self.known_vts_parameter_ids = sorted({
            item.strip()
            for item in saved_live2d_ids
            if isinstance(item, str)
            and item.strip()
            and item.strip() not in self.profile_parameter_ids
        })
        saved_parameter_sensitivities = settings.get("parameter_sensitivities")
        self.parameter_sensitivities = {
            name: _saved_level(saved_parameter_sensitivities, name)
            for name in self.profile_parameter_ids
        }
        self.latest_parameter_values = {}
        self.parameter_values_lock = threading.Lock()
        self.sensitivity_vars = {}
        self.sensitivity_labels = {}
        self.brow_settings_window = None
        self.tongue_settings_window = None
        self.parameter_sensitivity_vars = {}
        self.parameter_sensitivity_labels = {}
        self.parameter_sensitivity_window = None
        self.parameter_values_window = None
        self.parameter_values_tree = None
        self.parameter_test_window = None
        self.parameter_test_vars = {}
        self.parameter_test_labels = {}
        self.parameter_test_values = {}
        self.parameter_test_values_lock = threading.Lock()
        self.parameter_test_queue = queue.Queue()
        self.parameter_test_stop_event = threading.Event()
        self.parameter_test_worker = None
        self.parameter_test_ranges = {}
        self.parameter_test_defaults = {}
        self.parameter_test_rows_frame = None
        self.parameter_test_target_ids = {}
        self.parameter_test_overrides = {}
        self.parameter_test_reset_values = {}
        self.custom_parameter_window = None
        self.custom_parameter_rows = []
        self.parameter_id_refresh_thread = None
        self.root = tk.Tk()
        self.root.iconbitmap(default=str(ROOT / "feather.ico"))
        self.root.title("MimicMap")
        self.root.resizable(True, True)
        self.root.report_callback_exception = log_callback_exception
        self.configure_theme()
        self.root.geometry("1380x900")
        self.root.minsize(1120, 760)

        source = _saved_text(settings, "source", "mediapipe")
        if source == "pc-tracker":
            source = "mediapipe"
        if source not in ("mediapipe", "hybrid"):
            source = "mediapipe"
        self.source = tk.StringVar(value=source)
        self.camera = tk.StringVar(value=_saved_text(settings, "camera", "0"))
        self.vts_port = tk.StringVar(value=_saved_text(settings, "vts_port", "8001"))
        self.fps = tk.StringVar(value=_saved_text(settings, "fps", "30"))
        self.openseeface_dir = tk.StringVar(
            value=_saved_text(settings, "openseeface_dir", "")
        )
        self.openseeface_python = tk.StringVar(
            value=_saved_text(settings, "openseeface_python", "")
        )
        saved_preview = settings.get("preview", True)
        self.preview = tk.BooleanVar(
            value=saved_preview if isinstance(saved_preview, bool) else True
        )
        saved_log_mode = _saved_text(settings, "tracking_log_mode", "full")
        self.tracking_log_mode = (
            saved_log_mode if saved_log_mode in ("full", "errors") else "full"
        )
        self.full_tracking_log = tk.BooleanVar(
            value=self.tracking_log_mode == "full"
        )

        frame = ttk.Frame(self.root, padding=(22, 18))
        frame.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(1, weight=1)

        header = ttk.Frame(frame)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        ttk.Label(header, text="MIMICMAP", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="FACE TRACKING  /  LIVE2D CONTROL",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))
        ttk.Button(
            header,
            text="Поток Fusion",
            style="Secondary.TButton",
            command=self.open_fusion_flow,
        ).pack(side="right", anchor="n", padx=(8, 0))
        ttk.Button(
            header,
            text="Показатели",
            style="Secondary.TButton",
            command=self.open_diagnostics,
        ).pack(side="right", anchor="n")

        preview_panel = ttk.Frame(frame)
        preview_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        preview_panel.columnconfigure(0, weight=1)
        preview_panel.rowconfigure(0, weight=1)

        controls_panel = ttk.Frame(frame)
        controls_panel.grid(row=1, column=1, sticky="nsew")
        controls_panel.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            preview_panel,
            width=640,
            height=360,
            background=COLORS["preview"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
        )
        self.canvas.grid(row=0, column=0, sticky="nsew", pady=(0, 14))
        self._draw_preview_metrics()

        sensitivity_frame = ttk.LabelFrame(
            controls_panel, text="  ЧУВСТВИТЕЛЬНОСТЬ  ", padding=(14, 12)
        )
        sensitivity_frame.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        sensitivity_frame.columnconfigure(1, weight=1)
        ttk.Button(
            sensitivity_frame,
            text="Сбросить",
            style="Secondary.TButton",
            command=self.reset_sensitivities,
        ).grid(row=0, column=2, sticky="e", pady=(0, 6))
        ttk.Button(
            sensitivity_frame,
            text="Брови",
            style="Secondary.TButton",
            command=self.open_brow_settings,
        ).grid(row=0, column=0, sticky="w", pady=(0, 6), padx=(0, 4))
        ttk.Button(
            sensitivity_frame,
            text="Язык",
            style="Secondary.TButton",
            command=self.open_tongue_settings,
        ).grid(row=0, column=0, sticky="w", pady=(0, 6), padx=(55, 4))
        ttk.Button(
            sensitivity_frame,
            text="Параметры модели",
            style="Secondary.TButton",
            command=self.open_parameter_sensitivities,
        ).grid(row=0, column=1, sticky="w", pady=(0, 6), padx=(4, 0))

        slider_names = (
            ("blink", "Чувствительность моргания"),
            ("eye_open", "Чувствительность открытия глаз"),
            ("mouth_open", "Чувствительность открытия рта"),
            ("smile", "Чувствительность улыбки"),
        )
        for row, (key, label) in enumerate(slider_names, start=1):
            ttk.Label(sensitivity_frame, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 14), pady=4
            )
            level = self.sensitivities[key]
            value = tk.DoubleVar(value=level)
            self.sensitivity_vars[key] = value
            scale_maximum = {
                "brow_deadzone": 30,
                "brow_smoothing": 90,
                "brow_right_gain": 300,
            }.get(key, 100)
            ttk.Scale(
                sensitivity_frame,
                from_=0,
                to=scale_maximum,
                variable=value,
                command=lambda level, name=key: self.update_sensitivity(name, level),
            ).grid(row=row, column=1, sticky="ew", pady=4)
            label_value = tk.StringVar(value=str(level))
            self.sensitivity_labels[key] = label_value
            ttk.Label(sensitivity_frame, textvariable=label_value, width=4).grid(
                row=row, column=2, sticky="e", padx=(8, 0)
            )
        ttk.Button(
            sensitivity_frame,
            text="ID и значения",
            style="Secondary.TButton",
            command=self.open_parameter_values,
        ).grid(
            row=len(slider_names) + 2,
            column=0,
            columnspan=1,
            sticky="ew",
            padx=(0, 4),
            pady=(10, 0),
        )
        ttk.Button(
            sensitivity_frame,
            text="Тестировать параметры рига",
            style="Secondary.TButton",
            command=self.open_parameter_test,
        ).grid(
            row=len(slider_names) + 3,
            column=1,
            columnspan=3,
            sticky="ew",
            padx=(4, 0),
            pady=(10, 0),
        )
        ttk.Button(
            sensitivity_frame,
            text="Свои параметры",
            style="Secondary.TButton",
            command=self.open_custom_parameters,
        ).grid(
            row=len(slider_names) + 1,
            column=2,
            sticky="ew",
            padx=(4, 0),
            pady=(10, 0),
        )

        settings_frame = ttk.LabelFrame(
            controls_panel, text="  ИСТОЧНИКИ И ПОДКЛЮЧЕНИЕ  ", padding=(14, 10)
        )
        settings_frame.grid(row=1, column=0, sticky="ew")
        settings_frame.columnconfigure(1, weight=1)
        ttk.Label(settings_frame, text="Режим").grid(row=0, column=0, sticky="w", pady=5)
        self.source_selector = ttk.Combobox(
            settings_frame,
            textvariable=self.source,
            values=("mediapipe", "hybrid"),
            state="readonly",
        )
        self.source_selector.grid(row=0, column=1, columnspan=2, sticky="ew", pady=5)

        ttk.Label(settings_frame, text="Камера").grid(row=1, column=0, sticky="w", pady=5)
        self.camera_label = tk.StringVar(value="Поиск камер…")
        self.camera_selector = ttk.Combobox(
            settings_frame,
            textvariable=self.camera_label,
            state="readonly",
        )
        self.camera_selector.grid(
            row=1, column=1, sticky="ew", pady=5
        )
        self.camera_selector.bind(
            "<<ComboboxSelected>>", self.select_camera_device
        )
        self.camera_scan_status = tk.StringVar(value="Обнаружение устройств…")
        ttk.Label(
            settings_frame, textvariable=self.camera_scan_status,
            style="Subtitle.TLabel",
        ).grid(row=1, column=2, sticky="w", padx=(8, 0), pady=5)
        self.root.after(0, self.refresh_camera_devices)

        ttk.Label(settings_frame, text="Порт VTube Studio").grid(
            row=2, column=0, sticky="w", pady=5
        )
        ttk.Entry(settings_frame, textvariable=self.vts_port, width=10).grid(
            row=2, column=1, sticky="w", pady=5
        )

        ttk.Label(settings_frame, text="Частота (FPS)").grid(
            row=3, column=0, sticky="w", pady=5
        )
        ttk.Spinbox(settings_frame, textvariable=self.fps, from_=1, to=60, width=8).grid(
            row=3, column=1, sticky="w", pady=5
        )

        self.openseeface_dir_label = ttk.Label(
            settings_frame, text="Папка OpenSeeFace"
        )
        self.openseeface_dir_label.grid(
            row=4, column=0, sticky="w", pady=5
        )
        self.openseeface_dir_entry = ttk.Entry(
            settings_frame, textvariable=self.openseeface_dir
        )
        self.openseeface_dir_entry.grid(
            row=4, column=1, sticky="ew", pady=5
        )
        self.openseeface_dir_button = ttk.Button(
            settings_frame, text="Обзор", style="Secondary.TButton",
            command=self.choose_openseeface_dir
        )
        self.openseeface_dir_button.grid(row=4, column=2, padx=(8, 0), pady=5)

        self.openseeface_python_label = ttk.Label(
            settings_frame, text="Python OpenSeeFace"
        )
        self.openseeface_python_label.grid(
            row=5, column=0, sticky="w", pady=5
        )
        self.openseeface_python_entry = ttk.Entry(
            settings_frame, textvariable=self.openseeface_python
        )
        self.openseeface_python_entry.grid(
            row=5, column=1, sticky="ew", pady=5
        )
        self.openseeface_python_button = ttk.Button(
            settings_frame, text="Обзор", style="Secondary.TButton",
            command=self.choose_openseeface_python
        )
        self.openseeface_python_button.grid(
            row=5, column=2, padx=(8, 0), pady=5
        )
        if getattr(sys, "frozen", False):
            self.openseeface_dir_label.configure(text="OpenSeeFace")
            self.openseeface_dir.set("Встроен в MimicMap.exe")
            self.openseeface_dir_entry.configure(state="disabled")
            self.openseeface_dir_button.configure(state="disabled")
            self.openseeface_python_label.configure(text="Среда Python")
            self.openseeface_python.set("Не требуется")
            self.openseeface_python_entry.configure(state="disabled")
            self.openseeface_python_button.configure(state="disabled")

        ttk.Checkbutton(
            settings_frame,
            text="Обновлять показатели (без видео с камеры)",
            variable=self.preview,
        ).grid(
            row=6, column=0, columnspan=3, sticky="w", pady=(7, 3)
        )
        ttk.Checkbutton(
            settings_frame,
            text="Полный лог (выкл. — только ошибки)",
            variable=self.full_tracking_log,
            command=self.update_tracking_log_mode,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(3, 0))

        self.status = ttk.Label(
            preview_panel, text="●  ОСТАНОВЛЕНО", style="Status.TLabel"
        )
        self.status.grid(row=1, column=0, sticky="w", pady=(0, 5))

        action_frame = ttk.Frame(preview_panel)
        action_frame.grid(row=2, column=0, sticky="ew")
        action_frame.columnconfigure(0, weight=1)
        action_frame.columnconfigure(1, weight=1)
        self.start_button = ttk.Button(
            action_frame, text="▶  Запустить трекинг",
            style="Accent.TButton", command=self.start
        )
        self.start_button.grid(row=0, column=0, sticky="ew", padx=(0, 5), pady=4)
        self.stop_button = ttk.Button(
            action_frame, text="■  Остановить",
            style="Secondary.TButton", command=self.stop, state="disabled"
        )
        self.stop_button.grid(row=0, column=1, sticky="ew", padx=(5, 0), pady=4)

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(30, self.update_preview)
        if custom_parameter_error:
            messagebox.showwarning(
                "MimicMap", f"Сохранённые свои параметры некорректны:\n{custom_parameter_error}"
            )

    def configure_theme(self):
        self.root.configure(background=COLORS["background"])
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure(
            ".",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=("Segoe UI", 10),
        )
        style.configure("TFrame", background=COLORS["background"])
        style.configure("TLabel", background=COLORS["background"], foreground=COLORS["text"])
        style.configure(
            "Title.TLabel",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=("Segoe UI Semibold", 23),
        )
        style.configure(
            "Subtitle.TLabel",
            background=COLORS["background"],
            foreground=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        )
        style.configure(
            "Status.TLabel",
            background=COLORS["background"],
            foreground=COLORS["muted"],
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "StatusLive.TLabel",
            background=COLORS["background"],
            foreground="#5AD6A0",
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "StatusError.TLabel",
            background=COLORS["background"],
            foreground="#FF7285",
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "StatusWarning.TLabel",
            background=COLORS["background"],
            foreground="#FFC66D",
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "StatusCalibrating.TLabel",
            background=COLORS["background"],
            foreground=COLORS["accent"],
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "TLabelframe",
            background=COLORS["background"],
            bordercolor=COLORS["border"],
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "TLabelframe.Label",
            background=COLORS["background"],
            foreground=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        )
        style.configure(
            "TButton",
            background=COLORS["surface_hover"],
            foreground=COLORS["text"],
            bordercolor=COLORS["border"],
            padding=(12, 8),
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TButton",
            background=[
                ("disabled", COLORS["surface"]),
                ("pressed", COLORS["border"]),
                ("active", COLORS["border"]),
            ],
            foreground=[("disabled", COLORS["muted"])],
        )
        style.configure(
            "Secondary.TButton",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            bordercolor=COLORS["border"],
        )
        style.map(
            "Secondary.TButton",
            background=[
                ("disabled", COLORS["surface"]),
                ("pressed", COLORS["border"]),
                ("active", COLORS["surface_hover"]),
            ],
        )
        style.configure(
            "Accent.TButton",
            background=COLORS["accent"],
            foreground="#FFFFFF",
            bordercolor=COLORS["accent"],
            padding=(14, 10),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "Accent.TButton",
            background=[
                ("disabled", COLORS["surface"]),
                ("pressed", COLORS["accent_active"]),
                ("active", COLORS["accent_active"]),
            ],
        )
        style.configure(
            "TEntry",
            fieldbackground=COLORS["surface"],
            foreground=COLORS["text"],
            insertcolor=COLORS["text"],
            bordercolor=COLORS["border"],
            padding=(8, 6),
        )
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["surface"],
            background=COLORS["surface"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["muted"],
            bordercolor=COLORS["border"],
            padding=(8, 6),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["surface"])],
            foreground=[("readonly", COLORS["text"])],
            selectbackground=[("readonly", COLORS["surface"])],
            selectforeground=[("readonly", COLORS["text"])],
        )
        style.configure(
            "TSpinbox",
            fieldbackground=COLORS["surface"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["muted"],
            bordercolor=COLORS["border"],
            padding=(7, 5),
        )
        style.configure(
            "TScale",
            background=COLORS["background"],
            troughcolor=COLORS["surface"],
            bordercolor=COLORS["background"],
            lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"],
        )
        style.configure(
            "TCheckbutton",
            background=COLORS["background"],
            foreground=COLORS["text"],
            indicatorcolor=COLORS["surface"],
            padding=(2, 4),
        )
        style.map(
            "TCheckbutton",
            background=[("active", COLORS["background"])],
            indicatorcolor=[
                ("selected", COLORS["accent"]),
                ("active", COLORS["surface_hover"]),
            ],
        )
        style.configure(
            "Treeview",
            background=COLORS["surface"],
            fieldbackground=COLORS["surface"],
            foreground=COLORS["text"],
            rowheight=27,
            bordercolor=COLORS["border"],
        )
        style.configure(
            "Treeview.Heading",
            background=COLORS["surface_hover"],
            foreground=COLORS["text"],
            font=("Segoe UI", 9, "bold"),
            padding=(8, 7),
        )
        style.map(
            "Treeview",
            background=[("selected", COLORS["accent_active"])],
            foreground=[("selected", "#FFFFFF")],
        )
        style.configure(
            "Vertical.TScrollbar",
            background=COLORS["surface"],
            troughcolor=COLORS["background"],
            bordercolor=COLORS["background"],
            arrowcolor=COLORS["muted"],
        )

    def open_diagnostics(self):
        if self.diagnostics_window is not None:
            try:
                self.diagnostics_window.lift()
                return
            except tk.TclError:
                self.diagnostics_window = None
                self.diagnostics_canvas = None
                self.diagnostics_open = False

        window = tk.Toplevel(self.root)
        window.title("Показатели трекинга")
        window.geometry("760x420")
        window.minsize(680, 360)
        window.configure(background=COLORS["background"])
        window.protocol("WM_DELETE_WINDOW", self.close_diagnostics)
        self.diagnostics_window = window
        self.diagnostics_open = True
        self.diagnostics_canvas = tk.Canvas(
            window,
            width=720,
            height=360,
            background=COLORS["preview"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
        )
        self.diagnostics_canvas.pack(fill="both", expand=True, padx=12, pady=12)
        self._draw_preview_metrics(*self.latest_preview, canvas=self.diagnostics_canvas)

    def open_fusion_flow(self):
        if self.fusion_flow_window is not None:
            try:
                self.fusion_flow_window.lift()
                return
            except tk.TclError:
                self.fusion_flow_window = None
                self.fusion_flow_canvas = None
                self.calibrate_button = None
                self.fusion_calibration_hint = None

        window = tk.Toplevel(self.root)
        window.title("Головы → Fusion")
        window.geometry("1000x740")
        window.minsize(940, 680)
        window.configure(background=COLORS["background"])
        window.protocol("WM_DELETE_WINDOW", self.close_fusion_flow)
        self.fusion_flow_window = window
        controls = ttk.Frame(window, padding=(12, 12, 12, 0))
        controls.pack(fill="x")
        self.calibrate_button = ttk.Button(
            controls,
            text="Перекалибровать источники",
            style="Secondary.TButton",
            command=self.calibrate,
            state=(
                "normal"
                if self.worker is not None and self.source.get() == "hybrid"
                else "disabled"
            ),
        )
        self.calibrate_button.pack(side="left")
        self.fusion_calibration_hint = tk.StringVar(
            value="Смотри прямо и расслабь лицо; затем плавно двигай головой и взглядом."
        )
        ttk.Label(
            controls,
            textvariable=self.fusion_calibration_hint,
            style="Subtitle.TLabel",
        ).pack(side="left", padx=(12, 0))
        self.fusion_flow_canvas = tk.Canvas(
            window,
            background=COLORS["preview"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
        )
        self.fusion_flow_canvas.pack(fill="both", expand=True, padx=12, pady=12)
        self._refresh_fusion_flow()

    def close_fusion_flow(self):
        window = self.fusion_flow_window
        self.fusion_flow_window = None
        self.fusion_flow_canvas = None
        self.calibrate_button = None
        self.fusion_calibration_hint = None
        if window is not None:
            try:
                window.destroy()
            except tk.TclError:
                pass

    def update_fusion_flow_metrics(self, metrics):
        with self.fusion_flow_lock:
            self.fusion_flow_metrics = dict(metrics) if metrics is not None else None
            self.fusion_flow_updated_at = time.monotonic()

    def _refresh_fusion_flow(self):
        canvas = self.fusion_flow_canvas
        if canvas is None:
            return
        with self.fusion_flow_lock:
            metrics = (
                dict(self.fusion_flow_metrics)
                if self.fusion_flow_metrics is not None else None
            )
            updated_at = self.fusion_flow_updated_at
        if self.worker is None:
            state = "stopped"
        elif metrics is None:
            state = "unsupported"
        elif metrics.get("mode") != "hybrid":
            state = "unsupported"
        elif updated_at is None or time.monotonic() - updated_at > 1.0:
            state = "stale"
        else:
            state = "live"
        self._draw_fusion_flow(canvas, metrics, state)
        if self.fusion_flow_window is not None:
            self.root.after(250, self._refresh_fusion_flow)

    def _draw_fusion_flow(self, canvas, metrics, state):
        canvas.delete("all")
        canvas.create_text(
            24, 20, anchor="nw", text="ПОТОК СИГНАЛОВ → FUSION",
            fill=COLORS["accent"], font=("Segoe UI", 13, "bold"),
        )
        explanation = {
            "stopped": "Запусти трекинг в режиме Hybrid, чтобы увидеть потоки в реальном времени.",
            "unsupported": (
                "Потоки Fusion доступны в режиме Hybrid; калибровки источников показаны ниже."
            ),
            "stale": "Данные не обновлялись больше секунды — поток мог остановиться.",
            "live": "Задержка инференса/пакета и состояние сигнала обновляются в реальном времени.",
        }[state]
        canvas.create_text(
            24, 48, anchor="nw", text=explanation,
            fill=COLORS["muted"], font=("Segoe UI", 10),
        )

        entries = (
            ("mediapipe", "MediaPipe", "Fusion"),
            ("openseeface", "OpenSeeFace", "Fusion"),
            ("osf_gaze", "Зрачки · OpenSeeFace", "Fusion"),
            ("tongue", "Mouth ROI · Color", "VTube Studio"),
        )
        colors = {
            "active": "#44D18A",
            "calibrating": "#F0B44D",
            "no_face": "#F0B44D",
            "no_signal": "#E45B70",
            "no_model": "#E45B70",
            "offline": "#E45B70",
            "error": "#E45B70",
            "stopped": COLORS["muted"],
            "unsupported": COLORS["muted"],
            "stale": COLORS["muted"],
        }
        status_text = {
            "active": "РАБОТАЕТ",
            "calibrating": "СИГНАЛ ЕСТЬ · FUSION КАЛИБРУЕТ",
            "no_face": "ЛИЦО НЕ НАЙДЕНО",
            "no_signal": "НЕТ СИГНАЛА ЗРАЧКА",
            "no_model": "ONNX-МОДЕЛЬ НЕ НАЙДЕНА",
            "offline": "НЕТ СВЕЖИХ ПАКЕТОВ",
            "error": "ОШИБКА ИСТОЧНИКА",
            "stopped": "ТРЕКИНГ ОСТАНОВЛЕН",
            "unsupported": "НУЖЕН РЕЖИМ HYBRID",
            "stale": "НЕТ СВЕЖИХ ДАННЫХ",
        }

        def display_state(metric):
            return state if state != "live" else metric.get("status", "offline")

        fusion_box = (475, 185, 650, 310)
        output_box = (785, 205, 955, 285)
        rows = (105, 185, 265, 345)
        for index, (key, _, target) in enumerate(entries):
            metric = metrics.get(key, {}) if metrics else {}
            source_state = display_state(metric)
            color = colors.get(source_state, COLORS["muted"])
            y = rows[index]
            end_x = fusion_box[0] if target == "Fusion" else output_box[0]
            end_y = (
                fusion_box[1] + 30 + index * 20
                if target == "Fusion"
                else output_box[1] + 45
            )
            start_x = 270
            start_y = y + 26
            if target == "Fusion":
                canvas.create_line(
                    start_x, start_y, end_x, end_y,
                    fill=color, width=3, arrow=tk.LAST,
                    arrowshape=(12, 14, 5),
                )
            else:
                canvas.create_line(
                    start_x, start_y, 700, start_y, 700, end_y, end_x, end_y,
                    fill=color, width=3, arrow=tk.LAST,
                    arrowshape=(12, 14, 5),
                )

        for index, (key, label, _) in enumerate(entries):
            metric = metrics.get(key, {}) if metrics else {}
            source_state = display_state(metric)
            color = colors.get(source_state, COLORS["muted"])
            y = rows[index]
            canvas.create_rectangle(
                24, y, 270, y + 54, fill=COLORS["surface"],
                outline=COLORS["border"], width=1,
            )
            canvas.create_text(
                36, y + 8, anchor="nw", text=label,
                fill=COLORS["text"], font=("Segoe UI", 10, "bold"),
            )
            canvas.create_text(
                36, y + 31, anchor="nw",
                text=status_text.get(source_state, "ОЖИДАНИЕ"),
                fill=color, font=("Segoe UI", 8, "bold"),
            )
            if key == "mediapipe":
                detail = self._format_flow_ms("Инференс", metric.get("ms"))
            elif key == "openseeface":
                detail = (
                    f"Fusion lag {metric.get('lag_ms', 0.0):.0f} ms"
                    f" · пакет "
                    f"{self._format_flow_ms('', metric.get('age_ms'))}"
                )
            elif key == "osf_gaze":
                detail = (
                    f"Качество {metric.get('quality', 0.0):.2f}"
                    f" · {self._format_flow_ms('расчёт', metric.get('ms'))}"
                )
            else:
                detail = (
                    f"score={metric.get('confidence', 0.0):.2f}"
                    f" · {self._format_flow_ms('анализ', metric.get('ms'))}"
                )
            canvas.create_text(
                286, y + 4, anchor="nw", text=detail,
                fill=COLORS["muted"], font=("Consolas", 9),
            )

        canvas.create_rectangle(
            *fusion_box, fill=COLORS["surface"], outline=COLORS["accent"], width=2,
        )
        canvas.create_text(
            (fusion_box[0] + fusion_box[2]) / 2, fusion_box[1] + 28,
            text="FUSION", fill=COLORS["accent"],
            font=("Segoe UI", 14, "bold"),
        )
        fusion_metric = metrics.get("fusion", {}) if metrics else {}
        fusion_status = (
            "ОБЪЕДИНЯЕТ СИГНАЛЫ"
            if state == "live" and fusion_metric.get("status") == "active"
            else "ОЖИДАЕТ КАДР"
        )
        canvas.create_text(
            (fusion_box[0] + fusion_box[2]) / 2, fusion_box[1] + 57,
            text=fusion_status, fill=COLORS["text"],
            font=("Segoe UI", 9),
        )
        canvas.create_text(
            (fusion_box[0] + fusion_box[2]) / 2, fusion_box[1] + 86,
            text=self._format_flow_ms("расчёт", fusion_metric.get("ms")),
            fill=COLORS["muted"], font=("Consolas", 9),
        )
        canvas.create_line(
            fusion_box[2], 247, output_box[0], 247,
            fill=COLORS["accent"], width=3, arrow=tk.LAST,
            arrowshape=(12, 14, 5),
        )
        canvas.create_rectangle(
            *output_box, fill=COLORS["surface"], outline=COLORS["border"], width=1,
        )
        canvas.create_text(
            (output_box[0] + output_box[2]) / 2, output_box[1] + 27,
            text="VTube Studio", fill=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
        )
        canvas.create_text(
            (output_box[0] + output_box[2]) / 2, output_box[1] + 50,
            text="параметры модели", fill=COLORS["muted"],
            font=("Segoe UI", 8),
        )
        canvas.create_text(
            700, rows[3] + 41, anchor="w",
            text="ONNX → VTS напрямую, мимо Fusion",
            fill=COLORS["muted"], font=("Segoe UI", 8),
        )
        self._draw_calibration_status(canvas, metrics)

    def _draw_calibration_status(self, canvas, metrics):
        x1, y1, x2, y2 = 24, 422, 955, 650
        canvas.create_rectangle(
            x1, y1, x2, y2,
            fill=COLORS["surface"], outline=COLORS["border"], width=1,
        )
        canvas.create_text(
            x1 + 14, y1 + 10, anchor="nw",
            text="КАЛИБРОВКА ИСТОЧНИКОВ",
            fill=COLORS["accent"], font=("Segoe UI", 10, "bold"),
        )

        calibration = metrics.get("calibration", {}) if metrics else {}
        mediapipe = calibration.get("mediapipe", {})
        openseeface = calibration.get("openseeface", {})
        fusion = calibration.get("fusion", {})
        rows = (
            ("MediaPipe · нейтральное положение головы", mediapipe.get("head")),
            ("MediaPipe · база щёк", mediapipe.get("cheeks")),
            ("MediaPipe · рот закрыт", mediapipe.get("mouth")),
            ("OpenSeeFace · нейтральное положение головы", openseeface.get("head")),
            ("Fusion · оси головы OpenSeeFace", fusion.get("openseeface_head")),
            ("Fusion · направление взгляда OpenSeeFace", fusion.get("openseeface_gaze")),
        )
        for index, (label, item) in enumerate(rows):
            y = y1 + 39 + index * 27
            canvas.create_text(
                x1 + 14, y, anchor="nw", text=label,
                fill=COLORS["text"], font=("Segoe UI", 9),
            )
            bar_left, bar_right = x1 + 390, x2 - 105
            bar_top, bar_bottom = y + 3, y + 15
            canvas.create_rectangle(
                bar_left, bar_top, bar_right, bar_bottom,
                fill=COLORS["background"], outline=COLORS["border"],
            )
            if item is None:
                detail = "недоступно в этом режиме"
                color = COLORS["muted"]
                progress = 0.0
            else:
                progress = max(0.0, min(1.0, float(item.get("progress", 0.0))))
                ready = bool(item.get("ready"))
                color = "#44D18A" if ready else "#F0B44D"
                if "complete" in item and "total" in item:
                    detail = f"{item['complete']}/{item['total']} осей"
                else:
                    detail = "ГОТОВО" if ready else f"{progress:.0%}"
            if progress > 0.0:
                canvas.create_rectangle(
                    bar_left + 1,
                    bar_top + 1,
                    bar_left + 1 + (bar_right - bar_left - 2) * progress,
                    bar_bottom - 1,
                    fill=color,
                    outline="",
                )
            canvas.create_text(
                x2 - 14, y, anchor="ne", text=detail,
                fill=color, font=("Segoe UI", 8, "bold"),
            )
        canvas.create_text(
            x1 + 14, y2 - 6, anchor="sw",
            text="3D-модель OpenSeeFace подстраивается под лицо автоматически.",
            fill=COLORS["muted"], font=("Segoe UI", 8),
        )

    @staticmethod
    def _format_flow_ms(label, value):
        if value is None:
            return f"{label} —" if label else "—"
        return f"{label} {float(value):.1f} ms" if label else f"{float(value):.1f} ms"

    def close_diagnostics(self):
        window = self.diagnostics_window
        self.diagnostics_window = None
        self.diagnostics_canvas = None
        self.diagnostics_open = False
        if window is not None:
            try:
                window.destroy()
            except tk.TclError:
                pass

    def refresh_camera_devices(self):
        if self.camera_scan_stop.is_set():
            return
        if not self.camera_scan_in_progress:
            self.camera_scan_in_progress = True
            threading.Thread(
                target=self._scan_camera_devices,
                name="camera-device-scan",
                daemon=True,
            ).start()
        self.root.after(3000, self.refresh_camera_devices)

    def _scan_camera_devices(self):
        try:
            self.camera_scan_results.put((enumerate_camera_devices(), None))
        except Exception as exc:
            self.camera_scan_results.put((None, str(exc)))

    def _poll_camera_device_scan(self):
        try:
            devices, error = self.camera_scan_results.get_nowait()
        except queue.Empty:
            return
        self.camera_scan_in_progress = False
        if error is not None:
            if error != self.camera_last_scan_error:
                logging.getLogger("mimicmap.camera").warning(
                    "Не удалось обновить список камер: %s", error
                )
                self.camera_last_scan_error = error
            self.camera_scan_status.set(f"Ошибка поиска камер: {error}")
            return
        self.camera_last_scan_error = None

        try:
            selected_index = int(self.camera.get())
        except ValueError:
            selected_index = None
        choices = camera_choice_labels(devices, selected_index)
        self.camera_choices = choices
        self.camera_selector.configure(values=tuple(choices))
        selected_label = next(
            (label for label, index in choices.items() if index == selected_index),
            next(iter(choices)),
        )
        self.camera_label.set(selected_label)
        if devices:
            self.camera_scan_status.set(
                f"Обновлено · устройств: {len(devices)}"
            )
        else:
            self.camera_scan_status.set("Камеры не найдены")

    def select_camera_device(self, _event=None):
        camera_index = self.camera_choices.get(self.camera_label.get())
        if camera_index is not None:
            self.camera.set(str(camera_index))

    def choose_openseeface_dir(self):
        path = filedialog.askdirectory(title="Выбери папку OpenSeeFace с facetracker.py")
        if path:
            self.openseeface_dir.set(path)

    def choose_openseeface_python(self):
        path = filedialog.askopenfilename(
            title="Выбери Python с зависимостями OpenSeeFace",
            filetypes=(("Python", "python.exe"), ("Все файлы", "*.*")),
        )
        if path:
            self.openseeface_python.set(path)

    def update_sensitivity(self, name, value):
        maximum = {
            "brow_deadzone": 30,
            "brow_smoothing": 90,
            "brow_left_gain": 300,
            "brow_right_gain": 300,
            "tongue_threshold": 95,
            "tongue_min_duration": 3000,
        }.get(name, 100)
        level = max(0, min(maximum, round(float(value))))
        with self.sensitivity_lock:
            self.sensitivities[name] = level
        self.sensitivity_labels[name].set(str(level))
        if name in ("tongue_threshold", "tongue_min_duration"):
            self.apply_tongue_settings()

    def reset_sensitivities(self):
        defaults = {
            "blink": 50,
            "eye_open": 50,
            "mouth_open": 50,
            "smile": 50,
            "brows": 50,
            "brow_deadzone": 12,
            "brow_smoothing": 65,
            "brow_left_gain": 100,
            "brow_right_gain": 100,
            "tongue_threshold": 62,
            "tongue_min_duration": 1000,
        }
        with self.sensitivity_lock:
            self.sensitivities.update(defaults)
        for name, variable in self.sensitivity_vars.items():
            value = defaults[name]
            variable.set(value)
            self.sensitivity_labels[name].set(str(value))

    def open_brow_settings(self):
        if self.brow_settings_window is not None:
            self.brow_settings_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.configure(background=COLORS["background"])
        self.brow_settings_window = window
        window.title("Брови")
        window.geometry("560x440")
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self.close_brow_settings)

        container = ttk.Frame(window, padding=14)
        container.pack(fill="both", expand=True)
        ttk.Button(
            container,
            text="Сбросить брови",
            style="Secondary.TButton",
            command=self.reset_brow_sensitivities,
        ).pack(anchor="e", pady=(0, 8))

        rows = ttk.Frame(container)
        rows.pack(fill="both", expand=True)
        rows.columnconfigure(1, weight=1)
        slider_names = (
            ("brows", "Чувствительность движения бровей", 100),
            ("brow_deadzone", "Мёртвая зона бровей (%)", 30),
            ("brow_smoothing", "Сглаживание бровей (%)", 90),
            ("brow_left_gain", "Чувствительность левой брови (%)", 300),
            ("brow_right_gain", "Чувствительность правой брови (%)", 300),
        )
        for row, (key, label, maximum) in enumerate(slider_names):
            ttk.Label(rows, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 14), pady=8
            )
            value = tk.DoubleVar(value=self.sensitivities[key])
            self.sensitivity_vars[key] = value
            ttk.Scale(
                rows,
                from_=0,
                to=maximum,
                variable=value,
                command=lambda level, name=key: self.update_sensitivity(name, level),
            ).grid(row=row, column=1, sticky="ew", pady=8)
            label_value = tk.StringVar(value=str(self.sensitivities[key]))
            self.sensitivity_labels[key] = label_value
            ttk.Label(rows, textvariable=label_value, width=4).grid(
                row=row, column=2, sticky="e", padx=(8, 0)
            )

    def reset_brow_sensitivities(self):
        defaults = {
            "brows": 50,
            "brow_deadzone": 12,
            "brow_smoothing": 65,
            "brow_left_gain": 100,
            "brow_right_gain": 100,
        }
        with self.sensitivity_lock:
            self.sensitivities.update(defaults)
        for name, value in defaults.items():
            if name in self.sensitivity_vars:
                self.sensitivity_vars[name].set(value)
                self.sensitivity_labels[name].set(str(value))

    def close_brow_settings(self):
        if self.brow_settings_window is not None:
            self.brow_settings_window.destroy()
            self.brow_settings_window = None
        for name in (
            "brows",
            "brow_deadzone",
            "brow_smoothing",
            "brow_left_gain",
            "brow_right_gain",
        ):
            self.sensitivity_vars.pop(name, None)
            self.sensitivity_labels.pop(name, None)

    def open_tongue_settings(self):
        if self.tongue_settings_window is not None:
            self.tongue_settings_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.configure(background=COLORS["background"])
        self.tongue_settings_window = window
        window.title("Язык")
        window.geometry("560x230")
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self.close_tongue_settings)

        container = ttk.Frame(window, padding=14)
        container.pack(fill="both", expand=True)
        rows = (
            ("tongue_threshold", "Порог уверенности (%)", 95),
            ("tongue_min_duration", "Минимальная длительность сигнала (мс)", 3000),
        )
        for row, (key, label, maximum) in enumerate(rows):
            ttk.Label(container, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 14), pady=12
            )
            value = tk.DoubleVar(value=self.sensitivities[key])
            self.sensitivity_vars[key] = value
            ttk.Scale(
                container,
                from_=0,
                to=maximum,
                variable=value,
                command=lambda level, name=key: self.update_sensitivity(name, level),
            ).grid(row=row, column=1, sticky="ew", pady=12)
            label_value = tk.StringVar(value=str(self.sensitivities[key]))
            self.sensitivity_labels[key] = label_value
            ttk.Label(container, textvariable=label_value, width=6).grid(
                row=row, column=2, sticky="e", padx=(8, 0)
            )
        container.columnconfigure(1, weight=1)

    def close_tongue_settings(self):
        if self.tongue_settings_window is not None:
            self.tongue_settings_window.destroy()
            self.tongue_settings_window = None
        for name in ("tongue_threshold", "tongue_min_duration"):
            self.sensitivity_vars.pop(name, None)
            self.sensitivity_labels.pop(name, None)

    def apply_tongue_settings(self):
        threshold = self.sensitivities["tongue_threshold"] / 100.0
        minimum_duration = self.sensitivities["tongue_min_duration"] / 1000.0
        source = getattr(self, "source_instance", None)
        primary = getattr(source, "primary", source)
        tracker = getattr(primary, "_tongue_tracker", None)
        if tracker is not None:
            tracker.configure(
                threshold=threshold,
                minimum_duration=minimum_duration,
            )

    def update_parameter_sensitivity(self, name, value):
        level = max(0, min(100, round(float(value))))
        with self.sensitivity_lock:
            self.parameter_sensitivities[name] = level
        self.parameter_sensitivity_labels[name].set(str(level))

    def reset_parameter_sensitivities(self):
        with self.sensitivity_lock:
            for name in self.parameter_sensitivities:
                self.parameter_sensitivities[name] = 50
        for name, variable in self.parameter_sensitivity_vars.items():
            variable.set(50)
            self.parameter_sensitivity_labels[name].set("50")

    def open_parameter_sensitivities(self):
        if self.parameter_sensitivity_window is not None:
            self.parameter_sensitivity_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.configure(background=COLORS["background"])
        self.parameter_sensitivity_window = window
        window.title("Чувствительность параметров")
        window.geometry("480x520")
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self.close_parameter_sensitivities)

        container = ttk.Frame(window, padding=10)
        container.pack(fill="both", expand=True)
        ttk.Button(
            container, text="Сбросить все", command=self.reset_parameter_sensitivities
        ).pack(anchor="e", pady=(0, 8))

        list_frame = ttk.Frame(container)
        list_frame.pack(fill="both", expand=True)
        canvas = tk.Canvas(
            list_frame,
            highlightthickness=0,
            background=COLORS["background"],
        )
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        rows = ttk.Frame(canvas)
        rows.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=rows, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        rows.columnconfigure(1, weight=1)

        for row, name in enumerate(self.parameter_sensitivities):
            ttk.Label(rows, text=name).grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=3
            )
            value = tk.DoubleVar(value=self.parameter_sensitivities[name])
            self.parameter_sensitivity_vars[name] = value
            ttk.Scale(
                rows,
                from_=0,
                to=100,
                variable=value,
                command=lambda level, parameter=name: self.update_parameter_sensitivity(
                    parameter, level
                ),
            ).grid(row=row, column=1, sticky="ew", pady=3)
            label = tk.StringVar(value=str(self.parameter_sensitivities[name]))
            self.parameter_sensitivity_labels[name] = label
            ttk.Label(rows, textvariable=label, width=4).grid(
                row=row, column=2, sticky="e", padx=(8, 0), pady=3
            )

    def close_parameter_sensitivities(self):
        if self.parameter_sensitivity_window is not None:
            self.parameter_sensitivity_window.destroy()
            self.parameter_sensitivity_window = None
            self.parameter_sensitivity_vars.clear()
            self.parameter_sensitivity_labels.clear()

    def open_custom_parameters(self):
        if self.custom_parameter_window is not None:
            self.custom_parameter_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.configure(background=COLORS["background"])
        self.custom_parameter_window = window
        window.title("Свои параметры VTube Studio")
        window.geometry("860x600")
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self.close_custom_parameters)

        container = ttk.Frame(window, padding=10)
        container.pack(fill="both", expand=True)
        instruction = (
            "Останови трекинг, чтобы добавить или удалить параметры. "
            "Порог и сила реакции доступны на ходу."
            if self.worker is not None
            else "ID и сигнал применяются после перезапуска трекинга; порог и сила меняются на ходу."
        )
        ttk.Label(
            container,
            text=f"ID выбирается из параметров загруженного Live2D-рига или вводится вручную. {instruction}",
            wraplength=820,
        ).pack(anchor="w", pady=(0, 8))
        toolbar = ttk.Frame(container)
        toolbar.pack(fill="x", pady=(0, 8))
        self.custom_parameter_add_button = ttk.Button(
            toolbar, text="Добавить параметр", command=self.add_custom_parameter_row
        )
        self.custom_parameter_add_button.pack(side="left")
        self.refresh_parameter_ids_button = ttk.Button(
            toolbar,
            text="Обновить список ID из VTube Studio",
            command=self.refresh_vts_parameter_ids,
        )
        self.refresh_parameter_ids_button.pack(side="left", padx=(8, 0))

        list_frame = ttk.Frame(container)
        list_frame.pack(fill="both", expand=True)
        canvas = tk.Canvas(
            list_frame,
            highlightthickness=0,
            background=COLORS["background"],
        )
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        rows_frame = ttk.Frame(canvas)
        rows_frame.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=rows_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.custom_parameter_rows_frame = rows_frame
        self.custom_parameter_status = ttk.Label(container, text="")
        self.custom_parameter_status.pack(anchor="w", pady=(6, 0))
        if self.worker is not None:
            self.custom_parameter_status.configure(
                text="Трекинг запущен. Сначала останови его, чтобы добавить параметр."
            )

        for config in self.custom_parameters:
            self.add_custom_parameter_row(config)
        self.refresh_vts_parameter_ids()

    def add_custom_parameter_row(self, config=None):
        if self.custom_parameter_window is None:
            return
        if self.worker is not None:
            self.custom_parameter_status.configure(
                text="Сначала останови трекинг, чтобы добавить новый параметр."
            )
            return
        config = config or {
            "id": "",
            "signal": "cheekPuff",
            "threshold": 20,
            "strength": 100,
        }
        row_frame = ttk.LabelFrame(
            self.custom_parameter_rows_frame,
            text="Свой параметр",
            padding=8,
        )
        row_frame.pack(fill="x", expand=True, pady=4)
        row_index = len(self.custom_parameter_rows)
        id_var = tk.StringVar(value=config["id"])
        signal_var = tk.StringVar(value=config["signal"])
        threshold_var = tk.DoubleVar(value=config["threshold"])
        strength_var = tk.DoubleVar(value=config["strength"])

        ttk.Label(row_frame, text="ID:").grid(row=0, column=0, sticky="w")
        id_entry = ttk.Combobox(
            row_frame,
            textvariable=id_var,
            values=self.known_vts_parameter_ids,
            state="normal",
            width=28,
        )
        id_entry.grid(row=0, column=1, sticky="ew", padx=(4, 12))
        ttk.Label(row_frame, text="Сигнал:").grid(row=0, column=2, sticky="w")
        signal_box = ttk.Combobox(
            row_frame,
            textvariable=signal_var,
            values=CUSTOM_SIGNAL_NAMES,
            state="readonly",
            width=24,
        )
        signal_box.grid(row=0, column=3, sticky="ew", padx=(4, 12))
        remove_button = ttk.Button(
            row_frame,
            text="Удалить",
            command=lambda index=row_index: self.remove_custom_parameter_row(index),
        )
        remove_button.grid(row=0, column=4, sticky="e")

        ttk.Label(row_frame, text="Порог срабатывания").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        threshold_label = ttk.Label(row_frame, text=f"{round(config['threshold'])}%")
        threshold_label.grid(row=1, column=4, sticky="e")
        threshold_scale = ttk.Scale(
            row_frame,
            from_=0,
            to=95,
            variable=threshold_var,
            command=lambda value, label=threshold_label: self._update_custom_level_label(
                label, value, "%"
            ),
        )
        threshold_scale.grid(row=1, column=2, columnspan=2, sticky="ew", padx=4)

        ttk.Label(row_frame, text="Сила реакции").grid(
            row=2, column=0, columnspan=2, sticky="w"
        )
        strength_label = ttk.Label(row_frame, text=f"{round(config['strength'])}%")
        strength_label.grid(row=2, column=4, sticky="e")
        strength_scale = ttk.Scale(
            row_frame,
            from_=0,
            to=200,
            variable=strength_var,
            command=lambda value, label=strength_label: self._update_custom_level_label(
                label, value, "%"
            ),
        )
        strength_scale.grid(row=2, column=2, columnspan=2, sticky="ew", padx=4)
        row_frame.columnconfigure(3, weight=1)

        row = {
            "frame": row_frame,
            "id": id_var,
            "signal": signal_var,
            "threshold": threshold_var,
            "strength": strength_var,
            "widgets": (id_entry, signal_box, remove_button),
        }
        self.custom_parameter_rows.append(row)
        id_var.trace_add("write", lambda *_: self.sync_custom_parameters_from_ui())
        signal_box.bind(
            "<<ComboboxSelected>>",
            lambda event: self.sync_custom_parameters_from_ui(),
        )
        threshold_scale.configure(
            command=lambda value, label=threshold_label: self._custom_scale_changed(
                label, value
            )
        )
        strength_scale.configure(
            command=lambda value, label=strength_label: self._custom_scale_changed(
                label, value
            )
        )
        if self.worker is not None:
            for widget in (id_entry, signal_box, remove_button):
                widget.configure(state="disabled")
        self.sync_custom_parameters_from_ui()

    @staticmethod
    def _update_custom_level_label(label, value, suffix):
        label.configure(text=f"{round(float(value))}{suffix}")

    def _custom_scale_changed(self, label, value):
        self._update_custom_level_label(label, value, "%")
        self.sync_custom_parameters_from_ui()

    def remove_custom_parameter_row(self, index):
        if self.worker is not None:
            self.custom_parameter_status.configure(
                text="Сначала останови трекинг, чтобы удалить параметр."
            )
            return
        if not 0 <= index < len(self.custom_parameter_rows):
            return
        row = self.custom_parameter_rows.pop(index)
        row["frame"].destroy()
        for child_index, child in enumerate(self.custom_parameter_rows):
            for widget in child["widgets"]:
                if isinstance(widget, ttk.Button):
                    widget.configure(
                        command=lambda current=child_index: self.remove_custom_parameter_row(
                            current
                        )
                    )
        self.sync_custom_parameters_from_ui()

    def sync_custom_parameters_from_ui(self):
        if self.custom_parameter_window is None:
            return True
        parameters = []
        for row in self.custom_parameter_rows:
            parameter_id = row["id"].get().strip()
            if not parameter_id:
                continue
            parameters.append({
                "id": parameter_id,
                "signal": row["signal"].get(),
                "threshold": row["threshold"].get(),
                "strength": row["strength"].get(),
            })
        try:
            normalized = normalize_custom_parameters(
                parameters,
                reserved_ids=self.profile_parameter_ids,
            )
        except ValueError as exc:
            self.custom_parameter_status.configure(text=str(exc))
            return False
        with self.sensitivity_lock:
            self.custom_parameters = normalized
        self.output_parameter_ids = (
            self.profile_parameter_ids + [item["id"] for item in normalized]
        )
        self.refresh_parameter_value_rows()
        self.custom_parameter_status.configure(
            text="Настройки обновлены. Порог и сила применяются сразу."
        )
        return True

    def set_custom_parameter_structure_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        if self.custom_parameter_window is None:
            return
        if enabled:
            self.custom_parameter_status.configure(
                text="Трекинг остановлен. Можно добавлять и удалять параметры."
            )
        else:
            self.custom_parameter_status.configure(
                text="Трекинг запущен. Останови его, чтобы добавлять или удалять параметры."
            )
        for row in self.custom_parameter_rows:
            for index, widget in enumerate(row["widgets"]):
                widget_state = state
                if enabled and index == 1:
                    widget_state = "readonly"
                widget.configure(state=widget_state)

    def update_known_vts_parameter_ids(self, parameter_ids):
        known_ids = sorted({
            name for name in parameter_ids
            if isinstance(name, str)
            and name
            and name not in self.profile_parameter_ids
        })
        if known_ids == self.known_vts_parameter_ids:
            return
        self.known_vts_parameter_ids = known_ids
        for row in self.custom_parameter_rows:
            row["widgets"][0].configure(values=known_ids)
        self.persist_settings()

    def refresh_vts_parameter_ids(self):
        if self.worker is not None:
            self.custom_parameter_status.configure(
                text="Список ID уже загружен при запуске трекинга."
            )
            return
        current_thread = self.parameter_id_refresh_thread
        if current_thread is not None and current_thread.is_alive():
            return
        try:
            port = int(self.vts_port.get())
        except ValueError:
            self.custom_parameter_status.configure(
                text="Укажи числовой порт VTube Studio перед загрузкой ID."
            )
            return
        self.custom_parameter_status.configure(
            text="Загружаю ID параметров из VTube Studio…"
        )
        self.parameter_id_refresh_thread = threading.Thread(
            target=self._load_vts_parameter_ids,
            args=(port,),
            daemon=True,
        )
        self.parameter_id_refresh_thread.start()

    def _load_vts_parameter_ids(self, port):
        async def query():
            vts = VTSClient(f"ws://127.0.0.1:{port}")
            try:
                await vts.connect(retries=3, retry_delay=0.5)
                return await vts.get_live2d_parameter_names()
            finally:
                await vts.close()

        try:
            parameter_ids = asyncio.run(query())
        except Exception as exc:
            self._schedule_custom_parameter_ui(
                lambda message=str(exc): self._show_parameter_id_refresh_error(message)
            )
            return
        self._schedule_custom_parameter_ui(
            lambda names=tuple(parameter_ids): self._finish_vts_parameter_refresh(names)
        )

    def _schedule_custom_parameter_ui(self, callback):
        self.ui_callbacks.put(callback)

    def _finish_vts_parameter_refresh(self, parameter_ids):
        self.update_known_vts_parameter_ids(parameter_ids)
        if self.custom_parameter_window is None:
            return
        if parameter_ids:
            self.custom_parameter_status.configure(
                text=f"Загружено ID из VTube Studio: {len(self.known_vts_parameter_ids)}."
            )
        else:
            self.custom_parameter_status.configure(
                text="Live2D-риг не вернул ID параметров. Можно вписать ID вручную."
            )

    def _show_parameter_id_refresh_error(self, message):
        if self.custom_parameter_window is not None:
            self.custom_parameter_status.configure(
                text=f"Не удалось загрузить ID из VTube Studio: {message}"
            )

    def close_custom_parameters(self):
        if not self.sync_custom_parameters_from_ui():
            messagebox.showerror(
                "Свои параметры",
                "Исправь ID и настройки параметров перед закрытием этого окна.",
                parent=self.custom_parameter_window,
            )
            return
        self.persist_settings()
        self.custom_parameter_window.destroy()
        self.custom_parameter_window = None
        self.custom_parameter_rows = []

    def open_parameter_values(self):
        if self.parameter_values_window is not None:
            self.parameter_values_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.configure(background=COLORS["background"])
        self.parameter_values_window = window
        window.title("Параметры MimicMap → VTube Studio")
        window.geometry("560x600")
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self.close_parameter_values)

        container = ttk.Frame(window, padding=10)
        container.pack(fill="both", expand=True)
        ttk.Label(
            container, text="— означает, что ID не передавался в последнем пакете."
        ).pack(anchor="w", pady=(0, 8))
        tree_frame = ttk.Frame(container)
        tree_frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(
            tree_frame,
            columns=("parameter_id", "value"),
            show="headings",
            height=24,
        )
        tree.heading("parameter_id", text="ID параметра")
        tree.heading("value", text="Отправлено")
        tree.column("parameter_id", width=330, anchor="w")
        tree.column("value", width=100, anchor="e")
        scrollbar = ttk.Scrollbar(
            tree_frame, orient="vertical", command=tree.yview
        )
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.parameter_values_tree = tree

        for name in self.output_parameter_ids:
            tree.insert("", "end", iid=name, values=(name, "—"))
        self.refresh_parameter_values()
        window.update_idletasks()
        width = min(window.winfo_width(), window.winfo_screenwidth())
        height = min(window.winfo_height(), window.winfo_screenheight())
        x = (window.winfo_screenwidth() - width) // 2
        y = (window.winfo_screenheight() - height) // 2
        window.geometry(f"{width}x{height}+{x}+{y}")
        window.lift()
        window.focus_set()

    def refresh_parameter_values(self):
        tree = self.parameter_values_tree
        if self.parameter_values_window is None or tree is None:
            return
        self.refresh_parameter_value_rows()
        with self.parameter_values_lock:
            sent_values = dict(self.latest_parameter_values)
        for name in self.output_parameter_ids:
            value = sent_values.get(name)
            tree.set(name, "value", "—" if value is None else f"{value:.3f}")
        self.parameter_values_window.after(100, self.refresh_parameter_values)

    def refresh_parameter_value_rows(self):
        tree = self.parameter_values_tree
        if self.parameter_values_window is None or tree is None:
            return
        expected = set(self.output_parameter_ids)
        for item in tree.get_children():
            if item not in expected:
                tree.delete(item)
        for name in self.output_parameter_ids:
            if not tree.exists(name):
                tree.insert("", "end", iid=name, values=(name, "—"))

    def close_parameter_values(self):
        if self.parameter_values_window is not None:
            self.parameter_values_window.destroy()
            self.parameter_values_window = None
            self.parameter_values_tree = None

    def open_parameter_test(self):
        if self.parameter_test_window is not None:
            self.parameter_test_window.lift()
            return
        if (
            self.parameter_test_worker is not None
            and self.parameter_test_worker.is_alive()
        ):
            messagebox.showwarning(
                "Проверка параметров",
                "Предыдущая проверка ещё закрывается. Повтори попытку через секунду.",
                parent=self.root,
            )
            return
        window = tk.Toplevel(self.root)
        window.configure(background=COLORS["background"])
        self.parameter_test_window = window
        window.title("Проверка параметров Live2D")
        window.geometry("680x650")
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self.close_parameter_test)

        container = ttk.Frame(window, padding=10)
        container.pack(fill="both", expand=True)
        ttk.Label(
            container,
            text=(
                "Ползунки изменяют параметры загруженного Live2D-рига напрямую. "
                "При закрытии окна значения вернутся к штатным."
            ),
            wraplength=640,
        ).pack(anchor="w", pady=(0, 8))
        ttk.Button(
            container,
            text="Сбросить все",
            command=self.reset_parameter_test_values,
        ).pack(anchor="e", pady=(0, 8))

        list_frame = ttk.Frame(container)
        list_frame.pack(fill="both", expand=True)
        canvas = tk.Canvas(
            list_frame,
            highlightthickness=0,
            background=COLORS["background"],
        )
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        rows = ttk.Frame(canvas)
        rows.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=rows, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        rows.columnconfigure(1, weight=1)
        self.parameter_test_rows_frame = rows

        self.parameter_test_status = ttk.Label(
            container,
            text="Подключение к VTube Studio…",
        )
        self.parameter_test_status.pack(anchor="w", pady=(8, 0))

        try:
            vts_port = int(self.vts_port.get())
        except ValueError:
            messagebox.showerror(
                "Проверка параметров",
                "Порт VTube Studio должен быть числом.",
                parent=window,
            )
            self.close_parameter_test()
            return
        self.parameter_test_queue = queue.Queue()
        self.parameter_test_stop_event.clear()
        if self.worker is None:
            target = self.run_parameter_test
        else:
            target = self.load_parameter_test_parameters
        self.parameter_test_worker = threading.Thread(
            target=target,
            args=(vts_port,),
            daemon=True,
        )
        self.parameter_test_worker.start()

    def update_parameter_test_value(self, name, value):
        lo, hi = self._parameter_test_range(name)
        level = max(lo, min(hi, float(value)))
        with self.parameter_test_values_lock:
            self.parameter_test_values[name] = level
            self.parameter_test_overrides[name] = level
        self.parameter_test_labels[name].set(f"{level:.3f}")
        if self.worker is None:
            self.parameter_test_queue.put((name, level))

    def reset_parameter_test_values(self):
        for name, variable in self.parameter_test_vars.items():
            default = self.parameter_test_defaults.get(name, 0.0)
            variable.set(default)
            with self.parameter_test_values_lock:
                self.parameter_test_values[name] = default
                self.parameter_test_overrides.pop(name, None)
                self.parameter_test_reset_values[name] = default
            self.parameter_test_labels[name].set(f"{default:.3f}")
        if self.worker is None:
            self.parameter_test_queue.put((
                "__reset_all__",
                dict(self.parameter_test_defaults),
            ))

    def _parameter_test_range(self, name):
        return self.parameter_test_ranges.get(name, (0.0, 1.0))

    def build_parameter_test_rows(self, parameters):
        rows = self.parameter_test_rows_frame
        if rows is None or self.parameter_test_window is None:
            return
        for widget in rows.winfo_children():
            widget.destroy()
        self.parameter_test_vars.clear()
        self.parameter_test_labels.clear()
        self.parameter_test_ranges = {
            name: (details["min"], details["max"])
            for name, details in parameters.items()
        }
        self.parameter_test_defaults = {
            name: details["default"]
            for name, details in parameters.items()
        }
        self.parameter_test_target_ids = {
            name: parameter_test_id(name)
            for name in parameters
        }
        with self.parameter_test_values_lock:
            self.parameter_test_values = {
                name: details["value"]
                for name, details in parameters.items()
            }
        for row, (name, details) in enumerate(parameters.items()):
            lo, hi = self.parameter_test_ranges[name]
            value = details["value"]
            ttk.Label(rows, text=name).grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=3
            )
            variable = tk.DoubleVar(value=value)
            self.parameter_test_vars[name] = variable
            ttk.Scale(
                rows,
                from_=lo,
                to=hi,
                variable=variable,
                command=lambda level, parameter=name: (
                    self.update_parameter_test_value(parameter, level)
                ),
            ).grid(row=row, column=1, sticky="ew", pady=3)
            label = tk.StringVar(value=f"{value:.3f}")
            self.parameter_test_labels[name] = label
            ttk.Label(rows, textvariable=label, width=9).grid(
                row=row, column=2, sticky="e", padx=(8, 0), pady=3
            )
        self._set_parameter_test_status(
            f"Готово: создано {len(parameters)} custom tracking-параметров. "
            "Свяжи их с параметрами рига в VTube Studio."
        )

    def load_parameter_test_parameters(self, vts_port):
        async def load():
            vts = VTSClient(f"ws://127.0.0.1:{vts_port}")
            try:
                await vts.connect(retries=3, retry_delay=0.5)
                parameters = await vts.get_live2d_parameters()
                if not parameters:
                    raise RuntimeError(
                        "Текущий Live2D-риг не вернул параметры."
                    )
                target_ids = {
                    name: parameter_test_id(name)
                    for name in parameters
                }
                existing = await vts.get_existing_parameter_names()
                for name, details in parameters.items():
                    target_id = target_ids[name]
                    if target_id not in existing:
                        await vts.create_param(
                            target_id,
                            details["min"],
                            details["max"],
                            details["default"],
                        )
                self._schedule_parameter_test_ui(
                    lambda values=dict(parameters): self.build_parameter_test_rows(
                        values
                    )
                )
            except (ConnectionError, OSError, RuntimeError, ValueError) as exc:
                self._schedule_parameter_test_ui(
                    lambda message=str(exc): self._set_parameter_test_status(
                        f"Ошибка проверки: {message}"
                    )
                )
            finally:
                await vts.close()
                self._schedule_parameter_test_ui(
                    lambda thread=threading.current_thread():
                        self._finish_parameter_test_worker(thread)
                )

        asyncio.run(load())

    def run_parameter_test(self, vts_port):
        async def test():
            vts = VTSClient(f"ws://127.0.0.1:{vts_port}")
            connected = False
            try:
                await vts.connect(retries=3, retry_delay=0.5)
                connected = True
                parameters = await vts.get_live2d_parameters()
                if not parameters:
                    raise RuntimeError(
                        "Текущий Live2D-риг не вернул параметры."
                    )
                self._schedule_parameter_test_ui(
                    lambda values=dict(parameters): self.build_parameter_test_rows(
                        values
                    )
                )
                while not self.parameter_test_stop_event.is_set():
                    changed = False
                    while True:
                        try:
                            name, value = self.parameter_test_queue.get_nowait()
                        except queue.Empty:
                            break
                        if name == "__reset_all__":
                            with self.parameter_test_values_lock:
                                self.parameter_test_values = dict(value)
                            await vts.inject({
                                self.parameter_test_target_ids[source_name]:
                                source_value
                                for source_name, source_value in value.items()
                            }, face_found=True)
                            changed = False
                            continue
                        with self.parameter_test_values_lock:
                            self.parameter_test_values[name] = value
                        changed = True
                    if changed:
                        with self.parameter_test_values_lock:
                            values = dict(self.parameter_test_values)
                        await vts.inject({
                            self.parameter_test_target_ids[source_name]:
                            source_value
                            for source_name, source_value in values.items()
                        }, face_found=True)
                    await asyncio.sleep(1 / 30)
            except (ConnectionError, OSError, RuntimeError, ValueError) as exc:
                self._schedule_parameter_test_ui(
                    lambda message=str(exc): self._set_parameter_test_status(
                        f"Ошибка проверки: {message}"
                    )
                )
            finally:
                if connected:
                    try:
                        await vts.inject({
                            self.parameter_test_target_ids.get(name, name):
                            self.parameter_test_defaults.get(name, 0.0)
                            for name in self.parameter_test_defaults
                        }, face_found=False)
                    except (ConnectionError, OSError, RuntimeError):
                        pass
                await vts.close()
                self._schedule_parameter_test_ui(
                    lambda thread=threading.current_thread():
                        self._finish_parameter_test_worker(thread)
                )

        asyncio.run(test())

    def apply_parameter_test_overrides(self, outputs):
        with self.parameter_test_values_lock:
            overrides = dict(self.parameter_test_overrides)
            reset_values = dict(self.parameter_test_reset_values)
            self.parameter_test_reset_values.clear()
        for name in overrides:
            outputs.pop(name, None)
        for name in reset_values:
            outputs.pop(name, None)
        outputs.update({
            self.parameter_test_target_ids.get(name, name): value
            for name, value in overrides.items()
        })
        outputs.update({
            self.parameter_test_target_ids.get(name, name): value
            for name, value in reset_values.items()
        })
        return outputs

    def _schedule_parameter_test_ui(self, callback):
        self.ui_callbacks.put(callback)

    def _set_parameter_test_status(self, text):
        if (
            self.parameter_test_window is not None
            and hasattr(self, "parameter_test_status")
        ):
            self.parameter_test_status.configure(text=text)

    def _finish_parameter_test_worker(self, worker):
        if self.parameter_test_worker is worker:
            self.parameter_test_worker = None

    def close_parameter_test(self):
        self.parameter_test_stop_event.set()
        with self.parameter_test_values_lock:
            self.parameter_test_reset_values.update(self.parameter_test_defaults)
            self.parameter_test_overrides.clear()
        worker = self.parameter_test_worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2)
        if worker is not None and not worker.is_alive():
            self.parameter_test_worker = None
        if self.parameter_test_window is not None:
            self.parameter_test_window.destroy()
            self.parameter_test_window = None
        self.parameter_test_vars.clear()
        self.parameter_test_labels.clear()
        self.parameter_test_ranges.clear()
        self.parameter_test_defaults.clear()
        self.parameter_test_target_ids.clear()
        self.parameter_test_rows_frame = None
        with self.parameter_test_values_lock:
            self.parameter_test_overrides.clear()

    def store_parameter_values(self, values):
        with self.parameter_values_lock:
            self.latest_parameter_values = dict(values)

    def update_tracking_log_mode(self):
        with self.sensitivity_lock:
            self.tracking_log_mode = (
                "full" if self.full_tracking_log.get() else "errors"
            )
        self.persist_settings()

    def persist_settings(self):
        with self.sensitivity_lock:
            sensitivities = dict(self.sensitivities)
            parameter_sensitivities = dict(self.parameter_sensitivities)
            custom_parameters = [dict(item) for item in self.custom_parameters]
            tracking_log_mode = self.tracking_log_mode
        settings = {
            "source": self.source.get(),
            "camera": self.camera.get(),
            "vts_port": self.vts_port.get(),
            "fps": self.fps.get(),
            "openseeface_dir": self.openseeface_dir.get(),
            "openseeface_python": self.openseeface_python.get(),
            "preview": self.preview.get(),
            "sensitivities": sensitivities,
            "parameter_sensitivities": parameter_sensitivities,
            "custom_parameters": custom_parameters,
            "known_live2d_parameter_ids": list(self.known_vts_parameter_ids),
            "tracking_log_mode": tracking_log_mode,
        }
        try:
            save_settings(settings)
        except OSError as exc:
            print(f"Не удалось сохранить настройки MimicMap: {exc}")
            messagebox.showwarning(
                "MimicMap", f"Не удалось сохранить настройки:\n{exc}"
            )

    def start(self):
        if self.worker is not None:
            return
        if self.custom_parameter_window is not None:
            if not self.sync_custom_parameters_from_ui():
                self.status.configure(text="Исправь свои параметры перед запуском")
                return
        with self.sensitivity_lock:
            try:
                self.custom_parameters = normalize_custom_parameters(
                    [dict(item) for item in self.custom_parameters],
                    reserved_ids=self.profile_parameter_ids,
                )
            except ValueError as exc:
                self.status.configure(text=f"Свои параметры: {exc}")
                return

        try:
            camera = int(self.camera.get())
            vts_port = int(self.vts_port.get())
            fps = int(self.fps.get())
        except ValueError:
            self.status.configure(text="Камера, порт и FPS должны быть числами")
            return
        if not 1 <= fps <= 60:
            self.status.configure(text="Частота должна быть от 1 до 60 FPS")
            return

        try:
            if self.source.get() == "hybrid":
                if getattr(sys, "frozen", False):
                    openseeface_dir = None
                    python_path = None
                else:
                    openseeface_dir = Path(
                        self.openseeface_dir.get().strip()
                    ).expanduser()
                    if not (openseeface_dir / "facetracker.py").is_file():
                        self.status.configure(
                            text="Укажи папку OpenSeeFace, где лежит facetracker.py"
                        )
                        return
                    python_path = self.openseeface_python.get().strip() or None
                    if python_path:
                        python_path = Path(python_path).expanduser()
                        if not python_path.is_file():
                            self.status.configure(
                                text="Не найден указанный Python OpenSeeFace"
                            )
                            return
                        python_path = str(python_path.resolve())
                self.source_instance = HybridFusionSource(
                    camera=camera,
                    openseeface_dir=openseeface_dir,
                    openseeface_python=python_path,
                    tongue_threshold=self.sensitivities["tongue_threshold"] / 100.0,
                    tongue_min_duration=self.sensitivities["tongue_min_duration"] / 1000.0,
                )
            else:
                self.source_instance = MediaPipeSource(
                    camera=camera,
                    tongue_threshold=self.sensitivities["tongue_threshold"] / 100.0,
                    tongue_min_duration=self.sensitivities["tongue_min_duration"] / 1000.0,
                )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.status.configure(
                text=f"●  ОШИБКА ЗАПУСКА ИСТОЧНИКА: {exc}",
                style="StatusError.TLabel",
            )
            return

        self.stop_event.clear()
        self.tracking_started_at = time.monotonic()
        self.osf_last_online_at = None
        self.last_calibration_percent = None
        with self.tracker_status_lock:
            self.tracker_status_signature = None
            self.tracker_status_state = "starting"
        self.worker = threading.Thread(
            target=self.run_tracker,
            args=(vts_port, fps),
            daemon=True,
        )
        self.worker.start()

        self.status.configure(text="●  ТРЕКИНГ АКТИВЕН", style="StatusLive.TLabel")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.source_selector.configure(state="disabled")
        self.camera_selector.configure(state="disabled")
        if self.calibrate_button is not None:
            if self.calibrate_button is not None:
                self.calibrate_button.configure(
                    state="normal" if self.source.get() == "hybrid" else "disabled"
                )
        self.set_custom_parameter_structure_enabled(False)
        self.persist_settings()

    def stop(self):
        if self.worker is None:
            return
        self.stop_event.set()
        self.worker.join(timeout=2)
        self.worker = None
        self.status.configure(text="●  ОСТАНОВЛЕНО", style="Status.TLabel")
        with self.tracker_status_lock:
            self.tracker_status_signature = None
            self.tracker_status_state = "stopped"
            self.tracker_status_message = "●  ОСТАНОВЛЕНО"
            self.tracker_status_style = "Status.TLabel"
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.source_selector.configure(state="readonly")
        self.camera_selector.configure(state="readonly")
        if self.calibrate_button is not None:
            self.calibrate_button.configure(state="disabled")
        self.set_custom_parameter_structure_enabled(True)
        if hasattr(self, "source_instance"):
            self.source_instance.close()

    def calibrate(self):
        if self.source.get() != "hybrid":
            if self.fusion_calibration_hint is not None:
                self.fusion_calibration_hint.set(
                    "Калибровка потоков доступна при запуске режима Hybrid."
                )
            return
        if hasattr(self, "source_instance"):
            self.source_instance.reset_calibration()
            if self.fusion_calibration_hint is not None:
                self.fusion_calibration_hint.set(
                    "Смотри прямо, рот закрыт, щёки расслаблены; затем плавно двигай головой и взглядом."
                )
            self.status.configure(
                text="●  КАЛИБРОВКА — смотри в центр, рот закрыт; затем двигай головой и взглядом",
                style="StatusCalibrating.TLabel",
            )

    def run_tracker(self, vts_port, fps):
        async def tracker(tracking_logger):
            engine = Engine.from_file(ROOT / "profile.json")
            vts = VTSClient(f"ws://127.0.0.1:{vts_port}")
            await vts.connect(retries=30, retry_delay=1.0)
            existing_parameters = (
                DEFAULT_PARAMETER_IDS | await vts.get_existing_parameter_names()
            )
            live2d_parameter_ids = await vts.get_live2d_parameter_names()
            self.ui_callbacks.put(
                lambda names=tuple(live2d_parameter_ids):
                    self.update_known_vts_parameter_ids(names)
            )
            for rule in engine.rules:
                if rule.id in existing_parameters:
                    continue
                try:
                    await vts.create_param(rule.id, rule.out_range[0], rule.out_range[1])
                except RuntimeError as exc:
                    print(f"Не удалось создать параметр {rule.id}: {exc}")

            with self.sensitivity_lock:
                custom_parameters = [dict(item) for item in self.custom_parameters]
            for parameter in custom_parameters:
                if parameter["id"] in existing_parameters:
                    continue
                try:
                    await vts.create_param(parameter["id"], 0.0, 1.0)
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"Не удалось создать свой параметр {parameter['id']}: {exc}"
                    ) from exc

            voice = VoiceTracker()
            voice.start()
            voice_engine = Engine.from_file(ROOT / "profile.json")
            face_missing_since = None
            face_missing_logged = False
            last_source_error = None
            last_brow_diagnostic_signature = None
            last_brow_diagnostic_snapshot_at = time.monotonic()
            frame_index = 0
            try:
                while not self.stop_event.is_set():
                    frame_index += 1
                    with self.sensitivity_lock:
                        sensitivities = dict(self.sensitivities)
                        parameter_sensitivities = dict(self.parameter_sensitivities)
                        tracking_log_mode = self.tracking_log_mode
                    if hasattr(self.source_instance, "set_brow_filter_settings"):
                        self.source_instance.set_brow_filter_settings(
                            sensitivities["brow_deadzone"] / 100.0,
                            sensitivities["brow_smoothing"] / 100.0,
                            sensitivities["brow_right_gain"] / 100.0,
                            sensitivities["brow_left_gain"] / 100.0,
                        )
                    voice_signals = voice.read()
                    voice_values = voice_engine.run(
                        voice_signals,
                        parameter_sensitivities=parameter_sensitivities,
                    )
                    voice_outputs = {
                        name: voice_values[name]
                        for name in VOICE_PARAMETER_IDS
                        if name in voice_values
                    }
                    values = self.source_instance.read()
                    if values and "osf_brow_state" in values:
                        diagnostic_flow_metrics = (
                            getattr(self.source_instance, "flow_metrics", None) or {}
                        )
                        brow_diagnostic = {
                            "osf_brow_reject_reason": values.get("osf_brow_reject_reason"),
                            "osf_brow_raw_state": values.get("osf_brow_raw_state"),
                            "osf_brow_state": values.get("osf_brow_state"),
                            "osf_brow_hold_active": values.get("osf_brow_hold_active"),
                            "osf_brow_hold_age_ms": values.get("osf_brow_hold_age_ms"),
                            "osf_brow_fallback_active": values.get("osf_brow_fallback_active"),
                            "mp_brow_valid": values.get("mp_brow_valid"),
                            "osf_brow_recovery": values.get("osf_brow_recovery"),
                            "hybrid_openseeface_online": values.get("hybrid_openseeface_online"),
                            "hybrid_openseeface_confidence": values.get(
                                "hybrid_openseeface_confidence"
                            ),
                            "osf_head_roll": values.get("osf_head_roll"),
                            "packet_age_ms": (
                                diagnostic_flow_metrics.get("openseeface", {}).get("age_ms")
                            ),
                        }
                        diagnostic_signature = (
                            brow_diagnostic["osf_brow_reject_reason"],
                            brow_diagnostic["osf_brow_raw_state"],
                            brow_diagnostic["osf_brow_state"],
                            brow_diagnostic["osf_brow_hold_active"],
                            brow_diagnostic["osf_brow_fallback_active"],
                            brow_diagnostic["mp_brow_valid"],
                        )
                        if diagnostic_signature != last_brow_diagnostic_signature:
                            transition = {
                                "timestamp": time.time(),
                                "frame": frame_index,
                                "event": "osf_brow_transition",
                                **brow_diagnostic,
                            }
                            log_tracking_frame(tracking_logger, transition)
                            logging.getLogger("mimicmap.tracker").info(
                                "OSF brow transition state=%s reason=%s raw=%s",
                                brow_diagnostic["osf_brow_state"],
                                brow_diagnostic["osf_brow_reject_reason"],
                                brow_diagnostic["osf_brow_raw_state"],
                            )
                            last_brow_diagnostic_signature = diagnostic_signature

                        now = time.monotonic()
                        if now - last_brow_diagnostic_snapshot_at >= 1.0:
                            snapshot = {
                                "timestamp": time.time(),
                                "frame": frame_index,
                                "event": "osf_brow_snapshot",
                                **brow_diagnostic,
                            }
                            log_tracking_frame(tracking_logger, snapshot)
                            logging.getLogger("mimicmap.tracker").info(
                                "OSF brow snapshot state=%s reason=%s raw=%s",
                                brow_diagnostic["osf_brow_state"],
                                brow_diagnostic["osf_brow_reject_reason"],
                                brow_diagnostic["osf_brow_raw_state"],
                            )
                            last_brow_diagnostic_snapshot_at = now
                    flow_metrics = getattr(
                        self.source_instance, "flow_metrics", None
                    )
                    if flow_metrics is None:
                        flow_metrics = {
                            "mode": "single",
                            "calibration": {},
                        }
                    self.update_fusion_flow_metrics(flow_metrics)
                    source_error = (
                        values.get("hybrid_openseeface_error")
                        if values else None
                    )
                    if source_error:
                        if source_error != last_source_error:
                            logging.getLogger("mimicmap.tracker").error(
                                "Ошибка OpenSeeFace: %s", source_error
                            )
                            if tracking_log_mode == "errors":
                                log_tracking_frame(tracking_logger, {
                                    "timestamp": time.time(),
                                    "event": "source_error",
                                    "frame": frame_index,
                                    "source": type(self.source_instance).__name__,
                                    "message": source_error,
                                    "signals": values,
                                })
                    last_source_error = source_error or None
                    if values:
                        face_missing_since = None
                        face_missing_logged = False
                        with self.sensitivity_lock:
                            custom_parameters = [
                                dict(item) for item in self.custom_parameters
                            ]
                        outputs = engine.run(
                            values,
                            sensitivities,
                            parameter_sensitivities=parameter_sensitivities,
                        )
                        outputs.update(
                            compute_custom_outputs(values, custom_parameters)
                        )
                        outputs.update(voice_outputs)
                        if tracking_log_mode == "full":
                            log_tracking_frame(tracking_logger, {
                                "timestamp": time.time(),
                                "frame": frame_index,
                                "source": type(self.source_instance).__name__,
                                "fps": fps,
                                "face_found": True,
                                "signals": values,
                                "voice_signals": voice_signals,
                                "voice_outputs": voice_outputs,
                                "sensitivities": sensitivities,
                                "parameter_sensitivities": parameter_sensitivities,
                                "outputs": outputs,
                            })
                        await vts.inject(outputs, face_found=True)
                        self.store_parameter_values(outputs)
                        self.push_preview(values, outputs)
                    else:
                        if face_missing_since is None:
                            face_missing_since = time.monotonic()
                        else:
                            missing_duration = time.monotonic() - face_missing_since
                            if missing_duration >= 1.0:
                                self.queue_tracker_status(
                                    "face-missing",
                                    "●  ЛИЦО НЕ ОБНАРУЖЕНО — проверь камеру и освещение",
                                    "StatusWarning.TLabel",
                                )
                                if not face_missing_logged:
                                    logging.getLogger("mimicmap.tracker").warning(
                                        "Лицо не обнаружено более секунды"
                                    )
                                    if tracking_log_mode == "errors":
                                        log_tracking_frame(tracking_logger, {
                                            "timestamp": time.time(),
                                            "event": "face_missing",
                                            "frame": frame_index,
                                            "source": type(self.source_instance).__name__,
                                            "duration_seconds": missing_duration,
                                            "voice_signals": voice_signals,
                                        })
                                    face_missing_logged = True
                        reset_outputs = dict(voice_outputs)
                        with self.sensitivity_lock:
                            reset_outputs.update({
                                item["id"]: 0.0 for item in self.custom_parameters
                            })
                        if tracking_log_mode == "full":
                            log_tracking_frame(tracking_logger, {
                                "timestamp": time.time(),
                                "frame": frame_index,
                                "source": type(self.source_instance).__name__,
                                "fps": fps,
                                "face_found": False,
                                "signals": values or {},
                                "voice_signals": voice_signals,
                                "voice_outputs": voice_outputs,
                                "sensitivities": sensitivities,
                                "parameter_sensitivities": parameter_sensitivities,
                                "outputs": reset_outputs,
                            })
                        await vts.inject(reset_outputs, face_found=False)
                        self.store_parameter_values(reset_outputs)
                    await asyncio.sleep(1 / fps)
                final_voice = {name: 0.0 for name in VOICE_PARAMETER_IDS}
                with self.sensitivity_lock:
                    final_voice.update({
                        item["id"]: 0.0 for item in self.custom_parameters
                    })
                await vts.inject(final_voice, face_found=False)
                self.store_parameter_values(final_voice)
            finally:
                voice.close()

        try:
            tracking_logger = configure_tracking_logging()
            asyncio.run(tracker(tracking_logger))
        except Exception as exc:
            if not self.stop_event.is_set():
                logging.getLogger("mimicmap.tracker").exception(
                    "Ошибка во время работы трекера"
                )
                self.root.after(0, lambda message=str(exc): self.worker_failed(message))

    def worker_failed(self, message):
        self.stop_event.set()
        self.worker = None
        if hasattr(self, "source_instance"):
            self.source_instance.close()
        self.status.configure(
            text=f"●  ОШИБКА: {message}",
            style="StatusError.TLabel",
        )
        with self.tracker_status_lock:
            self.tracker_status_signature = None
            self.tracker_status_state = "error"
            self.tracker_status_message = f"●  ОШИБКА: {message}"
            self.tracker_status_style = "StatusError.TLabel"
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.source_selector.configure(state="readonly")
        self.camera_selector.configure(state="readonly")
        if self.calibrate_button is not None:
            self.calibrate_button.configure(state="disabled")
        self.set_custom_parameter_structure_enabled(True)

    def queue_tracker_status(self, state, message, style):
        signature = (state, message, style)
        with self.tracker_status_lock:
            if signature == self.tracker_status_signature:
                return
            self.tracker_status_signature = signature
            self.tracker_status_state = state
            self.tracker_status_message = message
            self.tracker_status_style = style
        self.ui_callbacks.put(
            lambda status_signature=signature:
                self.apply_tracker_status(status_signature)
        )

    def apply_tracker_status(self, signature):
        with self.tracker_status_lock:
            if signature != self.tracker_status_signature:
                return
            message = self.tracker_status_message
            style = self.tracker_status_style
        if not self.stop_event.is_set():
            self.status.configure(text=message, style=style)

    def update_tracker_health(self, values):
        if "hybrid_openseeface_online" not in values:
            state = "healthy"
            message = "●  ТРЕКИНГ АКТИВЕН"
            style = "StatusLive.TLabel"
        elif values.get("hybrid_openseeface_error"):
            state = "osf-error"
            message = (
                "●  OpenSeeFace ОШИБКА — брови нейтральны; "
                "останови/запусти трекинг, см. openseeface.log"
            )
            style = "StatusError.TLabel"
        elif values.get("hybrid_brows_openseeface"):
            self.osf_last_online_at = time.monotonic()
            state = "healthy"
            message = "●  ТРЕКИНГ АКТИВЕН · брови: OpenSeeFace"
            style = "StatusLive.TLabel"
        elif values.get("hybrid_openseeface_online"):
            self.osf_last_online_at = time.monotonic()
            state = "osf-low-confidence"
            message = (
                "●  Слабый сигнал OpenSeeFace — брови временно нейтральны"
            )
            style = "StatusWarning.TLabel"
        else:
            reference_time = self.osf_last_online_at or self.tracking_started_at
            timed_out = (
                reference_time is not None
                and time.monotonic() - reference_time >= 2.0
            )
            if timed_out:
                state = "osf-offline"
                message = (
                    "●  OpenSeeFace НЕ ОТВЕЧАЕТ — брови нейтральны; "
                    "перезапусти трекинг, см. openseeface.log"
                )
                style = "StatusError.TLabel"
            else:
                state = "osf-starting"
                message = "●  OpenSeeFace запускается — ожидание данных"
                style = "StatusWarning.TLabel"
        self.queue_tracker_status(state, message, style)
        return state

    def show_calibration_status(self, percent):
        with self.tracker_status_lock:
            if self.tracker_status_state != "healthy":
                return
        if not self.stop_event.is_set():
            self.status.configure(
                text=f"●  КАЛИБРОВКА ЩЁК: {percent}%",
                style="StatusCalibrating.TLabel",
            )

    def restore_tracker_status(self):
        with self.tracker_status_lock:
            if self.tracker_status_state != "healthy":
                return
            message = self.tracker_status_message
            style = self.tracker_status_style
        if (
            not self.stop_event.is_set()
            and self.status.cget("text").startswith("●  КАЛИБРОВКА ЩЁК")
        ):
            self.status.configure(text=message, style=style)

    def push_preview(self, values, outputs):
        health_state = self.update_tracker_health(values)
        progress = getattr(self.source_instance, "calibration_progress", 1.0)
        if progress < 1.0:
            percent = int(progress * 100)
            if health_state == "healthy" and percent != self.last_calibration_percent:
                self.last_calibration_percent = percent
                self.ui_callbacks.put(
                    lambda value=percent: self.show_calibration_status(value)
                )
        elif self.last_calibration_percent is not None:
            self.last_calibration_percent = None
            self.ui_callbacks.put(self.restore_tracker_status)
        if not self.preview.get() and not self.diagnostics_open:
            return
        try:
            self.preview_updates.put_nowait((values.copy(), outputs.copy()))
        except queue.Full:
            pass

    def _draw_preview_metrics(self, values=None, outputs=None, canvas=None):
        if canvas is None:
            canvas = self.canvas
        canvas.delete("all")
        canvas.create_text(
            22, 20,
            anchor="nw",
            text="ДИАГНОСТИКА ТРЕКИНГА",
            fill=COLORS["accent"],
            font=("Segoe UI", 13, "bold"),
        )
        canvas.create_text(
            22, 48,
            anchor="nw",
            text="Видео с камеры скрыто — отображаются только параметры",
            fill=COLORS["muted"],
            font=("Segoe UI", 10),
        )
        canvas.create_line(
            22, 76, 618, 76, fill=COLORS["border"], width=1
        )

        if values is None or outputs is None:
            rows = ["Ожидание данных трекинга…"]
        else:
            tongue_source = (
                "Mouth ROI" if values.get("tongueTrackerLoaded", 0.0) else "offline"
            )
            rows = [
                f"Cheek input: {values.get('cheekPuff', 0.0):.2f}"
                f"  → MM_CheekPuff: {outputs.get('MM_CheekPuff', 0.0):.2f}",
                f"Tongue: {tongue_source}"
                f" {values.get('tongueOut', 0.0):.0f}"
                f" (score={values.get('tongueConfidence', 0.0):.2f})",
                f"Jaw open: {values.get('jawOpen', 0.0):.2f}"
                f"  →  MouthOpen: {outputs.get('MouthOpen', 0.0):.2f}",
            ]
            if "hybrid_openseeface_online" in values:
                brow_source = (
                    "OpenSeeFace"
                    if values.get("hybrid_brows_openseeface", 0.0)
                    else "waiting for OpenSeeFace"
                )
                rows.append(
                    f"Brows: {brow_source}"
                    f" raw L {values.get('osf_brow_left_raw', 0.0):+.2f}"
                    f" / R {values.get('osf_brow_right_raw', 0.0):+.2f}"
                    f" → filtered L {values.get('osf_brow_left', 0.0):+.2f}"
                    f" / R {values.get('osf_brow_right', 0.0):+.2f}"
                )
                error = values.get("hybrid_openseeface_error")
                if error:
                    rows.append(f"OpenSeeFace error: {error[:75]}")
                else:
                    rows.extend((
                        f"OpenSeeFace: "
                        f"{'online' if values['hybrid_openseeface_online'] else 'waiting'}"
                        f"     Confidence: "
                        f"{values.get('hybrid_openseeface_confidence', 0.0):.2f}"
                        f"     Lag: {values.get('fusion_osf_latency_ms', 0.0):.0f} ms",
                        "Fusion verified yaw/pitch/roll/gaze X/Y: "
                        f"{int(values.get('fusion_verified_yaw', 0.0))}/"
                        f"{int(values.get('fusion_verified_pitch', 0.0))}/"
                        f"{int(values.get('fusion_verified_roll', 0.0))}/"
                        f"{int(values.get('fusion_verified_gaze', 0.0))}/"
                        f"{int(values.get('fusion_verified_gaze_y', 0.0))}",
                        f"Head Y/P/R: {values.get('headYaw', 0.0):.1f}/"
                        f"{values.get('headPitch', 0.0):.1f}/"
                        f"{values.get('headRoll', 0.0):.1f}°"
                        f"     Gaze X/Y: {values.get('gazeX', 0.0):.2f}/"
                        f"{values.get('gazeY', 0.0):.2f}",
                        f"OSF pupil X/Y: {values.get('openseeface_gaze_x', 0.0):.2f}/"
                        f"{values.get('openseeface_gaze_y', 0.0):.2f}"
                        f"  quality: {values.get('openseeface_gaze_quality', 0.0):.2f}"
                        f"  Fusion: "
                        f"{'active' if values.get('fusion_osf_gaze_active_x') else 'calibrating'}/"
                        f"{'active' if values.get('fusion_osf_gaze_active_y') else 'calibrating'}",
                    ))
                    geo_jaw = values.get("geometryJawOpen")
                    geo_cheek = values.get("geometryCheekPuff")
                    geometry = (
                        f"{geo_jaw:.2f}/{geo_cheek:.2f}"
                        if geo_jaw is not None and geo_cheek is not None
                        else "calibrating"
                    )
                    rows.append(
                        f"Geometry jaw/cheek: {geometry}"
                    )

        for index, row in enumerate(rows):
            canvas.create_text(
                24,
                96 + index * 30,
                anchor="nw",
                text=row,
                fill=COLORS["text"],
                font=("Consolas", 10),
            )

    def update_preview(self):
        self._poll_camera_device_scan()
        while True:
            try:
                callback = self.ui_callbacks.get_nowait()
            except queue.Empty:
                break
            callback()

        try:
            values, outputs = self.preview_updates.get_nowait()
        except queue.Empty:
            self.root.after(30, self.update_preview)
            return

        self.latest_preview = (values.copy(), outputs.copy())
        self._draw_preview_metrics(values, outputs)
        if self.diagnostics_canvas is not None:
            self._draw_preview_metrics(
                values, outputs, canvas=self.diagnostics_canvas
            )
        self.root.after(30, self.update_preview)

    def close(self):
        self.camera_scan_stop.set()
        self.persist_settings()
        self.close_parameter_test()
        self.stop()
        self.close_diagnostics()
        self.close_fusion_flow()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    try:
        logging.getLogger("mimicmap").info("Запуск MimicMap")
        Launcher().run()
    except Exception as exc:
        logging.getLogger("mimicmap").exception("Не удалось запустить MimicMap")
        messagebox.showerror(
            "Ошибка MimicMap",
            f"{exc}\n\nПодробный лог:\n{LOG_PATH}",
        )
        raise
