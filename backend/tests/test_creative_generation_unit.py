"""Teste unitário da geração de criativos, sem chamadas externas de IA."""
import asyncio
import base64
import os

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017")
os.environ.setdefault("DB_NAME", "legalflow_test")

import server


class FakeCollection:
    def __init__(self, find_result=None):
        self.find_result = find_result
        self.inserted = []

    async def find_one(self, *_args, **_kwargs):
        return self.find_result

    async def insert_one(self, document):
        self.inserted.append(document)


class FakeDatabase:
    def __init__(self):
        self.app_settings = FakeCollection(find_result={})
        self.creatives = FakeCollection()


class FakeLlmChat:
    last_prompt = None

    def __init__(self, **_kwargs):
        pass

    def with_model(self, *_args):
        return self

    async def send_message(self, message):
        FakeLlmChat.last_prompt = message.text
        return "Legenda gerada a partir do tema"


class FakeImageGeneration:
    def __init__(self, **_kwargs):
        pass

    async def generate_images(self, **_kwargs):
        return [b"imagem-de-teste"]


def test_generate_creative_uses_topic_for_caption_and_image(monkeypatch):
    from emergentintegrations.llm.openai import image_generation

    fake_db = FakeDatabase()
    monkeypatch.setattr(server, "db", fake_db)
    monkeypatch.setattr(server, "LlmChat", FakeLlmChat)
    monkeypatch.setattr(image_generation, "OpenAIImageGeneration", FakeImageGeneration)

    payload = server.CreativeGenerate(
        title="Direitos do trabalhador",
        network="instagram",
        format="post",
        topic="Demissão sem justa causa",
        tone="profissional",
        case_type="Trabalhista",
    )

    result = asyncio.run(
        server.generate_creative(payload, current_user={"id": "user-test"})
    )

    assert "Demissão sem justa causa" in FakeLlmChat.last_prompt
    assert result["caption"] == "Legenda gerada a partir do tema"
    assert base64.b64decode(result["image_b64"]) == b"imagem-de-teste"
    assert fake_db.creatives.inserted[0]["topic"] == "Demissão sem justa causa"
    assert fake_db.creatives.inserted[0]["owner_id"] == "user-test"
