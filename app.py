import sys
from threading import Lock
from time import perf_counter

from flask import Flask, jsonify, render_template, request

from data import clean
from models import NAMES, WEIGHTS, Scratch, load, torch, INPUT
from models import reply as generate

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 65536
lock = Lock()


@app.get("/")
def home():
    return render_template("index.html", names=NAMES)


@app.post("/reply")
def reply():
    data = request.get_json()
    if not isinstance(data, dict):
        return jsonify(error="Enter a question."), 400
    text = data.get("text")
    name = data.get("model")
    if (
        name not in NAMES
        or not isinstance(text, str)
        or not 1 <= len(text.strip()) <= 2000
    ):
        return jsonify(error="Select a model and enter 1–2,000 characters."), 400
    if not (WEIGHTS / (name + ".pt")).exists():
        return jsonify(error="Training incomplete. Run python train.py first."), 503
    with lock:
        start = perf_counter()
        question = clean(text)
        tok = load(name)[1]
        limit = INPUT if name == "MT0" else INPUT - 1
        shortened = len(tok.encode(question)) > limit
        answer = generate(name, [question])[0]
        return jsonify(
            answer=answer, seconds=round(perf_counter() - start, 2), shortened=shortened
        )


def check_app():
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.post("/reply", json={"text": " ", "model": "GRU"}).status_code == 400
    assert (
        client.post("/reply", json={"text": "Hello", "model": "invalid"}).status_code
        == 400
    )
    model = Scratch(20).eval()
    x = torch.tensor([[4, 5, 2]])
    y = torch.tensor([[1, 6, 7, 8]])
    assert torch.allclose(model(x, y)[:, :2], model(x, y[:, :2]), atol=1e-5)
    print("Form, validation and causal masking passed", flush=True)
    for name in NAMES:
        for question in [
            "I need a cheap hotel.",
            "Je cherche un restaurant dans le centre.",
        ]:
            response = client.post("/reply", json=dict(text=question, model=name))
            assert response.status_code == 200, response.data
            assert response.json["answer"] == generate(name, [question])[0]
            assert response.json["answer"].strip()
            print(name, response.json["answer"], flush=True)
        print(name, "passed")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_app()
    else:
        app.run(port=5050)
