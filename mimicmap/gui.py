import asyncio
import hashlib
import logging
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from mimicmap.logging_setup import configure_logging, log_callback_exception
from mimicmap.runtime_paths import resource_path

LOG_PATH = configure_logging()

import cv2
from PIL import Image, ImageTk

from mimicmap.engine import Engine
from mimicmap.custom_parameters import (
    CUSTOM_SIGNAL_NAMES,
    compute_custom_outputs,
    normalize_custom_parameters,
)
from mimicmap.gui_settings import load_settings, save_settings
from mimicmap.hybrid import HybridFusionSource
from mimicmap.sources import PcTrackerSource, VoiceTracker, VOICE_PARAMETER_IDS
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


def _saved_level(settings, name, default=50):
    if not isinstance(settings, dict):
        return default
    try:
        value = round(float(settings.get(name, default)))
    except (TypeError, ValueError):
        return default
    return max(0, min(100, value))


class Launcher:
    def __init__(self):
        try:
            settings = load_settings()
        except (OSError, ValueError) as exc:
            print(f"Не удалось загрузить настройки MimicMap: {exc}")
            settings = {}

        self.worker = None
        self.stop_event = threading.Event()
        self.frames = queue.Queue(maxsize=2)
        self.ui_callbacks = queue.Queue()
        self.sensitivity_lock = threading.Lock()
        saved_sensitivities = settings.get("sensitivities")
        self.sensitivities = {
            name: _saved_level(saved_sensitivities, name)
            for name in ("blink", "eye_open", "mouth_open", "smile", "brows")
        }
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
        self.root.title("MimicMap")
        self.root.resizable(True, True)
        self.root.report_callback_exception = log_callback_exception
        self.configure_theme()
        self.root.geometry("1020x940")
        self.root.minsize(840, 760)

        source = _saved_text(settings, "source", "pc-tracker")
        if source not in ("pc-tracker", "hybrid"):
            source = "pc-tracker"
        self.source = tk.StringVar(value=source)
        self.camera = tk.StringVar(value=_saved_text(settings, "camera", "0"))
        self.vts_port = tk.StringVar(value=_saved_text(settings, "vts_port", "8001"))
        self.fps = tk.StringVar(value=_saved_text(settings, "fps", "30"))
        self.model = tk.StringVar(value=_saved_text(
            settings, "model", str(resource_path("pc-tracker/models.joblib"))
        ))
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

        frame = ttk.Frame(self.root, padding=(22, 18))
        frame.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(2, weight=0)

        header = ttk.Frame(frame)
        header.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 14))
        ttk.Label(header, text="MIMICMAP", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="FACE TRACKING  /  LIVE2D CONTROL",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        self.canvas = tk.Canvas(
            frame,
            width=640,
            height=360,
            background=COLORS["preview"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
        )
        self.canvas.grid(row=1, column=0, columnspan=3, sticky="nsew", pady=(0, 14))

        sensitivity_frame = ttk.LabelFrame(
            frame, text="  ЧУВСТВИТЕЛЬНОСТЬ  ", padding=(14, 12)
        )
        sensitivity_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(0, 12))
        sensitivity_frame.columnconfigure(1, weight=1)
        ttk.Button(
            sensitivity_frame,
            text="Сбросить",
            style="Secondary.TButton",
            command=self.reset_sensitivities,
        ).grid(row=0, column=2, sticky="e", pady=(0, 6))
        ttk.Button(
            sensitivity_frame,
            text="Параметры модели",
            style="Secondary.TButton",
            command=self.open_parameter_sensitivities,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        slider_names = (
            ("blink", "Чувствительность моргания"),
            ("eye_open", "Чувствительность открытия глаз"),
            ("mouth_open", "Чувствительность открытия рта"),
            ("smile", "Чувствительность улыбки"),
            ("brows", "Чувствительность движения бровей"),
        )
        for row, (key, label) in enumerate(slider_names, start=1):
            ttk.Label(sensitivity_frame, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 14), pady=4
            )
            level = self.sensitivities[key]
            value = tk.DoubleVar(value=level)
            self.sensitivity_vars[key] = value
            ttk.Scale(
                sensitivity_frame,
                from_=0,
                to=100,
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
            frame, text="  ИСТОЧНИКИ И ПОДКЛЮЧЕНИЕ  ", padding=(14, 10)
        )
        settings_frame.grid(row=3, column=0, columnspan=3, sticky="ew")
        settings_frame.columnconfigure(1, weight=1)
        ttk.Label(settings_frame, text="Режим").grid(row=0, column=0, sticky="w", pady=5)
        self.source_selector = ttk.Combobox(
            settings_frame,
            textvariable=self.source,
            values=("pc-tracker", "hybrid"),
            state="readonly",
        )
        self.source_selector.grid(row=0, column=1, columnspan=2, sticky="ew", pady=5)

        ttk.Label(settings_frame, text="Камера").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Entry(settings_frame, textvariable=self.camera, width=10).grid(
            row=1, column=1, sticky="w", pady=5
        )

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

        ttk.Label(settings_frame, text="Модель pc-tracker").grid(
            row=4, column=0, sticky="w", pady=5
        )
        ttk.Entry(settings_frame, textvariable=self.model).grid(
            row=4, column=1, sticky="ew", pady=5
        )
        ttk.Button(
            settings_frame, text="Обзор", style="Secondary.TButton",
            command=self.choose_model
        ).grid(row=4, column=2, padx=(8, 0), pady=5)

        ttk.Label(settings_frame, text="Папка OpenSeeFace").grid(
            row=5, column=0, sticky="w", pady=5
        )
        ttk.Entry(settings_frame, textvariable=self.openseeface_dir).grid(
            row=5, column=1, sticky="ew", pady=5
        )
        ttk.Button(
            settings_frame, text="Обзор", style="Secondary.TButton",
            command=self.choose_openseeface_dir
        ).grid(row=5, column=2, padx=(8, 0), pady=5)

        ttk.Label(settings_frame, text="Python OpenSeeFace").grid(
            row=6, column=0, sticky="w", pady=5
        )
        ttk.Entry(settings_frame, textvariable=self.openseeface_python).grid(
            row=6, column=1, sticky="ew", pady=5
        )
        ttk.Button(
            settings_frame, text="Обзор", style="Secondary.TButton",
            command=self.choose_openseeface_python
        ).grid(row=6, column=2, padx=(8, 0), pady=5)

        ttk.Checkbutton(
            settings_frame,
            text="Показывать предпросмотр камеры",
            variable=self.preview,
        ).grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(7, 3)
        )

        self.status = ttk.Label(
            frame, text="●  ОСТАНОВЛЕНО", style="Status.TLabel"
        )
        self.status.grid(row=4, column=0, columnspan=3, sticky="w", pady=(13, 5))

        action_frame = ttk.Frame(frame)
        action_frame.grid(row=5, column=0, columnspan=3, sticky="ew")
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

        self.calibrate_button = ttk.Button(
            frame, text="Перекалибровать источники",
            style="Secondary.TButton", command=self.calibrate, state="disabled"
        )
        self.calibrate_button.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(4, 0))

        frame.rowconfigure(1, weight=1)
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

    def choose_model(self):
        path = filedialog.askopenfilename(
            title="Выбери models.joblib",
            filetypes=(("Модель pc-tracker", "models.joblib"), ("Все файлы", "*.*")),
        )
        if path:
            self.model.set(path)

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
        level = max(0, min(100, round(float(value))))
        with self.sensitivity_lock:
            self.sensitivities[name] = level
        self.sensitivity_labels[name].set(str(level))

    def reset_sensitivities(self):
        with self.sensitivity_lock:
            for name in self.sensitivities:
                self.sensitivities[name] = 50
        for name, variable in self.sensitivity_vars.items():
            variable.set(50)
            self.sensitivity_labels[name].set("50")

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

    def persist_settings(self):
        with self.sensitivity_lock:
            sensitivities = dict(self.sensitivities)
            parameter_sensitivities = dict(self.parameter_sensitivities)
            custom_parameters = [dict(item) for item in self.custom_parameters]
        settings = {
            "source": self.source.get(),
            "camera": self.camera.get(),
            "vts_port": self.vts_port.get(),
            "fps": self.fps.get(),
            "model": self.model.get(),
            "openseeface_dir": self.openseeface_dir.get(),
            "openseeface_python": self.openseeface_python.get(),
            "preview": self.preview.get(),
            "sensitivities": sensitivities,
            "parameter_sensitivities": parameter_sensitivities,
            "custom_parameters": custom_parameters,
            "known_live2d_parameter_ids": list(self.known_vts_parameter_ids),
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
                openseeface_dir = Path(self.openseeface_dir.get().strip()).expanduser()
                if not (openseeface_dir / "facetracker.py").is_file():
                    self.status.configure(
                        text="Укажи папку OpenSeeFace, где лежит facetracker.py"
                    )
                    return
                python_path = self.openseeface_python.get().strip() or None
                if python_path:
                    python_path = Path(python_path).expanduser()
                    if not python_path.is_file():
                        self.status.configure(text="Не найден указанный Python OpenSeeFace")
                        return
                    python_path = str(python_path.resolve())
                self.source_instance = HybridFusionSource(
                    camera=camera,
                    openseeface_dir=openseeface_dir,
                    openseeface_python=python_path,
                    pc_tracker_model=self.model.get(),
                )
            else:
                self.source_instance = PcTrackerSource(
                    camera=camera,
                    model_path=self.model.get(),
                )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.status.configure(text=f"Ошибка запуска источника: {exc}")
            return

        self.stop_event.clear()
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
        self.calibrate_button.configure(state="normal")
        self.set_custom_parameter_structure_enabled(False)
        self.persist_settings()

    def stop(self):
        if self.worker is None:
            return
        self.stop_event.set()
        self.worker.join(timeout=2)
        self.worker = None
        self.status.configure(text="●  ОСТАНОВЛЕНО", style="Status.TLabel")
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.source_selector.configure(state="readonly")
        self.calibrate_button.configure(state="disabled")
        self.set_custom_parameter_structure_enabled(True)
        if hasattr(self, "source_instance"):
            self.source_instance.close()

    def calibrate(self):
        if hasattr(self, "source_instance"):
            self.source_instance.reset_calibration()
            self.status.configure(
                text="●  КАЛИБРОВКА — смотри прямо, лицо расслаблено",
                style="StatusCalibrating.TLabel",
            )

    def run_tracker(self, vts_port, fps):
        async def tracker():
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
            try:
                while not self.stop_event.is_set():
                    with self.sensitivity_lock:
                        parameter_sensitivities = dict(self.parameter_sensitivities)
                    voice_values = voice_engine.run(
                        voice.read(),
                        parameter_sensitivities=parameter_sensitivities,
                    )
                    voice_outputs = {
                        name: voice_values[name]
                        for name in VOICE_PARAMETER_IDS
                        if name in voice_values
                    }
                    values = self.source_instance.read()
                    if values:
                        with self.sensitivity_lock:
                            sensitivities = dict(self.sensitivities)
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
                        outputs = self.apply_parameter_test_overrides(outputs)
                        await vts.inject(outputs, face_found=True)
                        self.store_parameter_values(outputs)
                        self.push_preview(values, outputs)
                    else:
                        reset_outputs = dict(voice_outputs)
                        with self.sensitivity_lock:
                            reset_outputs.update({
                                item["id"]: 0.0 for item in self.custom_parameters
                            })
                        await vts.inject(reset_outputs, face_found=False)
                        self.store_parameter_values(reset_outputs)
                    await asyncio.sleep(1 / fps)
                final_voice = {name: 0.0 for name in VOICE_PARAMETER_IDS}
                with self.sensitivity_lock:
                    final_voice.update({
                        item["id"]: 0.0 for item in self.custom_parameters
                    })
                with self.parameter_test_values_lock:
                    final_voice.update(dict(self.parameter_test_reset_values))
                    self.parameter_test_reset_values.clear()
                await vts.inject(final_voice, face_found=False)
                self.store_parameter_values(final_voice)
            finally:
                voice.close()

        try:
            asyncio.run(tracker())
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
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.source_selector.configure(state="readonly")
        self.calibrate_button.configure(state="disabled")
        self.set_custom_parameter_structure_enabled(True)

    def push_preview(self, values, outputs):
        progress = getattr(self.source_instance, "calibration_progress", 1.0)
        if progress < 1.0:
            self.root.after(
                0,
                lambda: self.status.configure(
                    text=f"Калибровка щёк: {int(progress * 100)}%"
                ),
            )
        elif self.status.cget("text").startswith("Калибровка щёк"):
            self.root.after(0, lambda: self.status.configure(text="Работает"))
        if not self.preview.get():
            return
        frame = getattr(self.source_instance, "frame", None)
        landmarks = getattr(self.source_instance, "landmarks", None)
        if frame is None:
            return
        try:
            self.frames.put_nowait((frame.copy(), landmarks, values, outputs))
        except queue.Full:
            pass

    def update_preview(self):
        while True:
            try:
                callback = self.ui_callbacks.get_nowait()
            except queue.Empty:
                break
            callback()

        try:
            frame, landmarks, values, outputs = self.frames.get_nowait()
        except queue.Empty:
            self.root.after(30, self.update_preview)
            return

        frame = cv2.resize(frame, (640, 360))
        if landmarks:
            height, width = frame.shape[:2]
            for x, y, _ in landmarks:
                cv2.circle(frame, (int(x * width), int(y * height)), 1, (0, 255, 0), -1)

        cheek = values.get("cheekPuff", 0.0)
        tongue = values.get("tongueOut", 0.0)
        cv2.putText(
            frame,
            f"Cheek: {cheek:.2f}  Tongue: {tongue:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"jawOpen {values.get('jawOpen', 0.0):.2f} -> MouthOpen {outputs.get('MouthOpen', 0.0):.2f}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        if "hybrid_openseeface_online" in values:
            if values.get("hybrid_openseeface_error"):
                message = values["hybrid_openseeface_error"][:75]
                cv2.putText(
                    frame, f"OpenSeeFace error: {message}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1,
                )
            else:
                cv2.putText(
                    frame,
                    f"OpenSeeFace: {'online' if values['hybrid_openseeface_online'] else 'waiting'} "
                    f"conf {values.get('hybrid_openseeface_confidence', 0.0):.2f} "
                    f"lag {values.get('fusion_osf_latency_ms', 0.0):.0f}ms",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1,
                )
                cv2.putText(
                    frame,
                    f"Fusion verified yaw/pitch/roll/gaze: "
                    f"{int(values.get('fusion_verified_yaw', 0.0))}/"
                    f"{int(values.get('fusion_verified_pitch', 0.0))}/"
                    f"{int(values.get('fusion_verified_roll', 0.0))}/"
                    f"{int(values.get('fusion_verified_gaze', 0.0))}",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1,
                )
                cv2.putText(
                    frame,
                    f"Head Y/P/R: {values.get('headYaw', 0.0):.1f}/"
                    f"{values.get('headPitch', 0.0):.1f}/"
                    f"{values.get('headRoll', 0.0):.1f} deg",
                    (10, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 160), 1,
                )
                cv2.putText(
                    frame,
                    f"Fused gaze X/Y: {values.get('gazeX', 0.0):.2f}/"
                    f"{values.get('gazeY', 0.0):.2f}",
                    (10, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 160), 1,
                )
                geo_jaw = values.get("geometryJawOpen")
                geo_cheek = values.get("geometryCheekPuff")
                geometry_text = (
                    f"{geo_jaw:.2f}/{geo_cheek:.2f}"
                    if geo_jaw is not None and geo_cheek is not None
                    else "calibrating"
                )
                cv2.putText(
                    frame,
                    f"Geometry jaw/cheek: {geometry_text} | ML cheek: "
                    f"{values.get('pcTrackerCheekPuff', 0.0):.2f}",
                    (10, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 160), 1,
                )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=image)
        self.canvas.image = image
        self.root.after(30, self.update_preview)

    def close(self):
        self.persist_settings()
        self.close_parameter_test()
        self.stop()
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
