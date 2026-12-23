import io

from PIL import Image


def img_bytes(size=(800, 600), fmt="JPEG", color=(120, 80, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return buf.getvalue()


def post(client, data, name="a.jpg", ctype="image/jpeg"):
    return client.post("/api/analysis/predict", files={"file": (name, data, ctype)})
