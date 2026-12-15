import argparse
import asyncio
from mimicmap.engine import Engine
from mimicmap.vts import DEFAULT_PARAMETER_IDS, VTSClient
from mimicmap.sources import MediaPipeSource, PcTrackerSource, UdpJsonSource
from mimicmap.preview import TrackerThread
from mimicmap.hybrid import HybridDiagnosticSource

COMBINED_PARAMETER_IDS = {"CheekPuff": "MM_CheekPuff", "TongueOut": "MM_TongueOut"}


def combine_inputs(camera_inputs, vts_inputs):
    inputs = dict(camera_inputs)
    inputs["tongueOut"] = vts_inputs.get("TongueOut", inputs.get("tongueOut", 0.0))
    return inputs


def combined_outputs(values):
    return {COMBINED_PARAMETER_IDS.get(key, key): value for key, value in values.items()}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="profile.json")
    ap.add_argument("--source", choices=["webcam", "udp", "vts", "combined", "pc-tracker", "hybrid"],
                    default="webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--port", type=int, default=49983, help="UDP-порт для приёма с телефона")
    ap.add_argument("--dump", action="store_true", help="один раз напечатать доступные входы VTS")
    ap.add_argument("--vts-url", help="полный адрес WebSocket API VTube Studio")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--vts-port", type=int, default=8001, help="порт WebSocket API VTube Studio")
    ap.add_argument("--no-preview", action="store_true", help="без окна с камерой")
    ap.add_argument("--pc-tracker-model", help="путь к models.joblib из папки pc-tracker")
    ap.add_argument("--jaw-threshold", type=float, default=0.08,
                    help="порог jawOpen для распознавания языка")
    ap.add_argument("--openseeface-dir", help="путь к распакованному репозиторию OpenSeeFace")
    ap.add_argument("--openseeface-python", help="Python-интерпретатор окружения OpenSeeFace")
    ap.add_argument("--openseeface-model", type=int, default=3, choices=[-3, -2, -1, 0, 1, 2, 3, 4])
    a = ap.parse_args()

    engine = Engine.from_file(a.profile)
    vts_url = a.vts_url or f"ws://127.0.0.1:{a.vts_port}"
    vts = VTSClient(vts_url)
    try:
        await vts.connect()
    except ConnectionError as exc:
        raise SystemExit(str(exc)) from exc
    for r in engine.rules:
        output_id = COMBINED_PARAMETER_IDS.get(r.id, r.id) if a.source == "combined" else r.id
        if output_id in DEFAULT_PARAMETER_IDS:
            continue
        try:
            await vts.create_param(output_id, r.out_range[0], r.out_range[1])
        except Exception as exc:
            print(f"  параметр {output_id}: создание пропущено ({exc})")

    if a.source == "vts":
        print("Читаю трекинг из VTube Studio. Ctrl+C для выхода.")
        first = True
        while True:
            inputs = await vts.get_input_params()
            if first and a.dump:
                print("Доступные входы:", ", ".join(sorted(inputs)))
            first = False
            await vts.inject(engine.run(inputs))
            await asyncio.sleep(1 / a.fps)

    if a.source == "pc-tracker":
        src = PcTrackerSource(a.camera, a.pc_tracker_model, a.jaw_threshold)
    elif a.source == "hybrid":
        src = HybridDiagnosticSource(a.camera, a.openseeface_dir, a.openseeface_python, a.openseeface_model)
    elif a.source in {"webcam", "combined"}:
        src = MediaPipeSource(a.camera)
    else:
        src = UdpJsonSource(a.port)

    tracker = TrackerThread(src, preview=not a.no_preview)
    tracker.start()
    print("Работает. В окне камеры нажмите q для выхода (или Ctrl+C).")

    first = True
    while not tracker.stop:
        inputs = tracker.latest
        if inputs:
            if a.source == "combined":
                vts_inputs = await vts.get_input_params()
                if first and a.dump:
                    print("Доступные входы:", ", ".join(sorted(vts_inputs)))
                inputs = combine_inputs(inputs, vts_inputs)
            first = False
            tracker.debug_inputs = inputs
            out = engine.run(inputs)
            if a.source == "combined":
                out = combined_outputs(out)
            tracker.outputs = out
            await vts.inject(out)
        await asyncio.sleep(1 / a.fps)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
