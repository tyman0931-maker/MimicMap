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

    async def _call(self, msg_type, data=None):
        ws = self.ws
        if ws is None:
            raise RuntimeError("VTube Studio connection is not established")
        self._n += 1
        msg = {**API, "requestID": f"r{self._n}", "messageType": msg_type, "data": data or {}}
        await ws.send(json.dumps(msg))
        resp = json.loads(await ws.recv())
        if resp.get("messageType") == "APIError":
            raise RuntimeError(resp["data"].get("message", "VTS API error"))
        return resp["data"]

    async def connect(self, retries=10, retry_delay=1.0):
        for attempt in range(retries):
            try:
                self.ws = await websockets.connect(self.url)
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

    async def get_live2d_parameter_names(self):
        data = await self._call("Live2DParameterListRequest")
        parameters = data.get("parameters", [])
        return {parameter["name"] for parameter in parameters if parameter.get("name")}
