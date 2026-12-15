import asyncio
import json

from gui import parameter_test_id
from mimicmap.vts import DEFAULT_PARAMETER_IDS, VTSClient


class StubVTSClient(VTSClient):
    async def _call(self, message_type, data=None):
        self.last_message = message_type, data
        if message_type == "InputParameterListRequest":
            return {
                "defaultParameters": [{"name": "FaceAngleX", "value": 0.0}],
                "customParameters": [{"name": "jawOpen", "value": 0.0}],
            }
        if message_type == "Live2DParameterListRequest":
            return {
                "parameters": [
                    {
                        "name": "ParamCheekPuffL",
                        "value": 0.2,
                        "min": -1.0,
                        "max": 1.0,
                        "defaultValue": 0.0,
                    },
                    {
                        "name": "ParamCheekPuffR",
                        "value": 0.3,
                        "min": -1.0,
                        "max": 1.0,
                        "defaultValue": 0.0,
                    },
                ]
            }
        return {}


client = StubVTSClient()
existing = asyncio.run(client.get_existing_parameter_names())
assert existing == {"FaceAngleX", "jawOpen"}
assert "BodyAngleX" not in DEFAULT_PARAMETER_IDS
assert "BodyPositionX" not in DEFAULT_PARAMETER_IDS

model_parameters = asyncio.run(client.get_live2d_parameter_names())
assert model_parameters == {"ParamCheekPuffL", "ParamCheekPuffR"}
live2d_parameters = asyncio.run(client.get_live2d_parameters())
assert live2d_parameters["ParamCheekPuffL"] == {
    "min": -1.0,
    "max": 1.0,
    "default": 0.0,
    "value": 0.2,
}

inputs = asyncio.run(client.get_input_params())
assert inputs == {"FaceAngleX": 0.0, "jawOpen": 0.0}

asyncio.run(client.inject({"mouthSmileLeft": 0.4, "VoiceVolume": 0.7}))
message_type, payload = client.last_message
assert message_type == "InjectParameterDataRequest"
assert {item["id"] for item in payload["parameterValues"]} == {
    "mouthSmileLeft", "VoiceVolume",
}


class ConcurrentWebSocket:
    def __init__(self):
        self.sent = []
        self.responses = asyncio.Queue()

    async def send(self, raw_message):
        message = json.loads(raw_message)
        self.sent.append(message)
        asyncio.get_running_loop().call_soon(
            self.responses.put_nowait,
            json.dumps({
                "apiName": "VTubeStudioPublicAPI",
                "apiVersion": "1.0",
                "requestID": message["requestID"],
                "messageType": "InputParameterListResponse",
                "data": {
                    "defaultParameters": [{
                        "name": message["requestID"],
                        "value": 1.0,
                    }],
                    "customParameters": [],
                },
            }),
        )

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.responses.get()

    async def close(self):
        pass


def test_concurrent_calls_match_request_ids():
    async def run():
        client = VTSClient()
        client.ws = ConcurrentWebSocket()
        client._receiver_task = asyncio.create_task(client._receive())
        first, second = await asyncio.gather(
            client.get_input_params(),
            client.get_input_params(),
        )
        assert first == {"r1": 1.0}
        assert second == {"r2": 1.0}
        await client.close()

    asyncio.run(run())


def test_parameter_test_ids_are_vts_compatible():
    identifiers = {
        parameter_test_id("ParamBrowLY"),
        parameter_test_id("ParamBrowRY"),
        parameter_test_id("Param_Angle_Rotation_1_ArtMesh36"),
    }
    assert len(identifiers) == 3
    assert all(4 <= len(name) <= 32 for name in identifiers)
    assert all(name.isalnum() for name in identifiers)
