import asyncio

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
                    {"name": "ParamCheekPuffL", "value": 0.0},
                    {"name": "ParamCheekPuffR", "value": 0.0},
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

inputs = asyncio.run(client.get_input_params())
assert inputs == {"FaceAngleX": 0.0, "jawOpen": 0.0}

asyncio.run(client.inject({"mouthSmileLeft": 0.4, "VoiceVolume": 0.7}))
message_type, payload = client.last_message
assert message_type == "InjectParameterDataRequest"
assert {item["id"] for item in payload["parameterValues"]} == {
    "mouthSmileLeft", "VoiceVolume",
}
