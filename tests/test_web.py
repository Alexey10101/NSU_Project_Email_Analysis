"""
проверяет разбор картинок и загрузку писем через веб-интерфейс.
"""

import io
import sys
import unittest
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
from PIL import Image, ImageOps


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))
from app import app
from parser import EmailParser


def make_email(with_images=False):
    message = EmailMessage()
    message["Subject"] = "Проверка письма"
    message.set_content("Please check the meeting schedule and share any corrections.")
    if with_images:
        code = cv2.QRCodeEncoder_create().encode("https://example.invalid/example")
        picture = ImageOps.expand(Image.fromarray(code), border=4, fill=255)
        picture = picture.resize((240, 240), Image.Resampling.NEAREST)
        raw = io.BytesIO()
        picture.save(raw, format="PNG")
        message.add_alternative('<img src="cid:qr"><img src="https://example.invalid/banner.png">', subtype="html")
        message.get_payload()[-1].add_related(raw.getvalue(), maintype="image", subtype="png",
                                              cid="<qr>", filename="code.png", disposition="inline")
        message.add_attachment(b"broken png", maintype="image", subtype="png", filename="broken.png")
    return message.as_bytes()


class WebTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_single_with_images(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        with patch.object(EmailParser, "parse_from_bytes", autospec=True, side_effect=EmailParser.parse_from_bytes) as parse:
            response = self.client.post("/api/analyze", data={"files": (io.BytesIO(make_email(True)), "one.eml")})
        parse.assert_called_once()
        self.assertEqual(response.status_code, 200)
        result = response.json["results"][0]
        self.assertNotIn("body_preview", result)
        images = result["images"]
        self.assertEqual(images["external_images_count"], 1)
        self.assertEqual(images["unresolved_cid_count"], 0)
        self.assertEqual(images["image_ai_status"], "partial")
        code, broken = images["images"]
        self.assertEqual(code["source"], "embedded")
        self.assertEqual(code["qr_codes"][0]["text"], "https://example.invalid/example")
        self.assertEqual(broken["image_ai_status"], "image_error")
        self.assertEqual(result["overall"]["method"], "weighted_catboost_image")

    def test_preview_keeps_plain_text_and_reads_html(self):
        plain = EmailMessage()
        plain["Subject"] = "Обычное письмо"
        plain.set_content("Проверка расписания.\n\n> Строка из переписки.")
        html = EmailMessage()
        html["Subject"] = "Письмо с HTML"
        html.set_content("<p>Первый абзац</p><script>hidden()</script><p>Второй абзац</p>", subtype="html")
        response = self.client.post("/api/analyze?include_body=1", data={"files": [
            (io.BytesIO(plain.as_bytes()), "one.eml"), (io.BytesIO(html.as_bytes()), "two.eml")]})
        self.assertEqual(response.status_code, 200)
        first, second = response.json["results"]
        self.assertEqual(first["body_preview"], {"text": "Проверка расписания.\n\n> Строка из переписки.", "truncated": False})
        self.assertEqual(second["body_preview"]["text"], "Первый абзац\nВторой абзац")

    def test_batch_continues_after_error(self):
        response = self.client.post("/api/analyze", data={"files": [
            (io.BytesIO(b"broken"), "same.eml"), (io.BytesIO(make_email()), "same.eml")]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["analyzed"], 1)
        self.assertEqual(response.json["errors"], 1)
        self.assertEqual(response.json["results"][1]["overall"]["method"], "catboost")

    def test_nested_archive_with_extensionless_email(self):
        inner, outer = io.BytesIO(), io.BytesIO()
        with ZipFile(inner, "w") as archive:
            archive.writestr("samples/001", make_email())
            archive.writestr("bad.eml", "broken")
        with ZipFile(outer, "w") as archive:
            archive.writestr("data/mail.zip", inner.getvalue())
            archive.writestr("data/readme.txt", "instructions")
        outer.seek(0)
        response = self.client.post("/api/analyze", data={"files": (outer, "case.zip")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["total"], 2)
        self.assertEqual(response.json["analyzed"], 1)
        self.assertEqual(response.json["results"][0]["file"], "data/mail.zip/samples/001")


if __name__ == "__main__":
    unittest.main()
