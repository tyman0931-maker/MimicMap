"""Клиент публичного API VTube Studio (WebSocket)."""
import asyncio
import json
import os
import websockets

API = {"apiName": "VTubeStudioPublicAPI", "apiVersion": "1.0"}
TOKEN_FILE = os.path.expanduser("~/.mimicmap_vts_token")
DEFAULT_PARAMETER_IDS = {
    "FaceAngleX", "FaceAngleY", "FaceAngleZ",
    "EyeOpenLeft", "EyeOpenRight",
    "EyeLeftX", "EyeLeftY", "EyeRightX", "EyeRightY",
    "MouthOpen", "MouthSmile", "MouthX",
    "BrowLeftY", "BrowRightY",
}


class VTSClient:
    def __init__(self, url="ws://localhost:8001", plugin="MimicMap", developer="MimicMap"):
        self.url, self.plugin, self.developer = url, plugin, developer
        self.ws = None
        self._n = 0
        self._pending = {}
        self._receiver_task = None

    async def _receive(self):
        try:
            async for raw_response in self.ws:
                response = json.loads(raw_response)
                request_id = response.get("requestID")
                future = self._pending.pop(request_id, None)
                if future is None or future.done():
                    continue
                future.set_result(response)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(exc)
            self._pending.clear()

    async def _call(self, msg_type, data=None):
        ws = self.ws
        if ws is None:
            raise RuntimeError("VTube Studio connection is not established")
        self._n += 1
        request_id = f"r{self._n}"
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        msg = {
            **API,
            "requestID": request_id,
            "messageType": msg_type,
            "data": data or {},
        }
        await ws.send(json.dumps(msg))
        resp = await future
        if resp.get("messageType") == "APIError":
            raise RuntimeError(resp["data"].get("message", "VTS API error"))
        return resp["data"]

    async def connect(self, retries=10, retry_delay=1.0):
        for attempt in range(retries):
            try:
                self.ws = await websockets.connect(self.url)
                self._receiver_task = asyncio.create_task(self._receive())
                break
            except OSError as exc:
                if attempt == retries - 1:
                    raise ConnectionError(
                        f"VTube Studio не доступна по адресу {self.url}. "
                        "Открой VTube Studio, включи API в настройках и проверь порт."
                    ) from exc
                await asyncio.sleep(retry_delay)
        token = open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else None
        if token and await self._auth(token):
            return
        print("В VTube Studio появится окно: разрешите плагину доступ.")
        data = await self._call("AuthenticationTokenRequest",
                                {"pluginName": self.plugin, "pluginDeveloper": self.developer})
        token = data["authenticationToken"]
        if not await self._auth(token):
            raise RuntimeError("VTube Studio отклонил авторизацию")
        with open(TOKEN_FILE, "w") as f:
            f.write(token)

    async def close(self):
        if self.ws is not None:
            ws, self.ws = self.ws, None
            if self._receiver_task is not None:
                self._receiver_task.cancel()
                await asyncio.gather(self._receiver_task, return_exceptions=True)
                self._receiver_task = None
            await ws.close()

    async def _auth(self, token):
        data = await self._call("AuthenticationRequest", {
            "pluginName": self.plugin, "pluginDeveloper": self.developer,
            "authenticationToken": token})
        return bool(data.get("authenticated"))

    async def create_param(self, name, lo=0.0, hi=1.0, default=0.0):
        await self._call("ParameterCreationRequest", {
            "parameterName": name, "explanation": "MimicMap output",
            "min": lo, "max": hi, "defaultValue": default})

    async def inject(self, values: dict, face_found=True):
        await self._call("InjectParameterDataRequest", {
            "faceFound": face_found, "mode": "set",
            "parameterValues": [{"id": k, "value": float(v)} for k, v in values.items()]})

    async def get_input_params(self):
        """Return current built-in VTube Studio tracking parameter values."""
        data = await self._call("InputParameterListRequest")
        parameters = data.get("defaultParameters", []) + data.get("customParameters", [])
        return {p["name"]: p["value"] for p in parameters}

    async def get_existing_parameter_names(self):
        data = await self._call("InputParameterListRequest")
        parameters = data.get("defaultParameters", []) + data.get("customParameters", [])
        return {parameter["name"] for parameter in parameters if parameter.get("name")}

    async def get_live2d_parameters(self):
        data = await self._call("Live2DParameterListRequest")
        parameters = data.get("parameters", [])
        result = {}
        for parameter in parameters:
            name = parameter.get("name")
            if not name:
                continue
            min_value = parameter.get("min", parameter.get("minValue", 0.0))
            max_value = parameter.get("max", parameter.get("maxValue", 1.0))
            default_value = parameter.get(
                "defaultValue",
                parameter.get("default", parameter.get("value", 0.0)),
            )
            try:
                min_value = float(min_value)
                max_value = float(max_value)
                default_value = float(default_value)
            except (TypeError, ValueError):
                min_value, max_value, default_value = 0.0, 1.0, 0.0
            if min_value > max_value:
                min_value, max_value = max_value, min_value
            result[name] = {
                "min": min_value,
                "max": max_value,
                "default": max(min_value, min(max_value, default_value)),
                "value": float(parameter.get("value", default_value)),
            }
        return result

    async def get_live2d_parameter_names(self):
        return set(await self.get_live2d_parameters())
