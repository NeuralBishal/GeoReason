from app import create_app
from pathlib import Path
from unittest.mock import Mock
import pytest

@pytest.fixture(scope="module")
def app():
    a = create_app()
    a.config.update(TESTING=True)
    return a

def pair(name="building"):
    return {k: (Path("static/samples") / f"{name}_{k}.png").open("rb") for k in ("before","after")}

@pytest.mark.parametrize("name", ["building", "residential", "urban", "unchanged"])
def test_pdf(app, name):
    c = app.test_client()
    r = c.post("/api/analyze", data=pair(name))
    assert r.status_code == 200
    aid = r.json["analysis_id"]
    url = f"/api/report/{aid}/pdf"
    assert app.test_client().get(url).status_code == 404
    assert c.get(url).data.startswith(b"%PDF-")
    assert c.delete("/api/analysis/"+aid).status_code == 200
    assert c.get(url).status_code == 404

def test_optional(app,monkeypatch):
    monkeypatch.setattr("core.optional_models.find_spec",lambda _:None)
    c = app.test_client()
    for model in ("bit", "siamese"):
        assert c.post("/api/analyze", data=dict(pair(), detector=model)).status_code == 503
    models=c.post("/api/compare-models",data=pair()).json["models"]
    assert models["rf"]["overlay"].startswith("data:image/png")
    assert not models["bit"]["success"] and not models["siamese"]["success"]

def test_cloud(app,monkeypatch):
    c=app.test_client()
    mock=Mock()
    monkeypatch.setitem(app.config,"ENABLE_VQA",True)
    monkeypatch.setattr(app.extensions["vqa_service"],"get_vlm",mock)
    aid=c.post("/api/analyze",data=pair()).json["analysis_id"]
    url="/api/chat/caption"
    payload={"analysis_id":aid}
    assert c.post(url,json=payload).status_code==403
    assert c.post(url,json=dict(payload,allow_external="false")).status_code==400
    mock.assert_not_called()
    mock.return_value.generate_caption.return_value=dict(success=True,answer="A building appeared.",model="mock",finish_reason="stop",response_time_ms=10,total_tokens=20)
    payload["allow_external"]=True
    assert app.test_client().post(url,json=payload).status_code==404
    assert c.post(url,json=payload).json["caption"]["visual_description"]=="A building appeared."
    assert c.get(f"/api/report/{aid}/pdf").data.startswith(b"%PDF-")

def test_cache_and_consent(app, monkeypatch):
    c = app.test_client()
    service = Mock()
    monkeypatch.setitem(app.config, "ENABLE_VQA", True)
    monkeypatch.setattr(app.extensions["vqa_service"], "get_vlm", lambda: service)
    service.generate_structured_analysis.return_value = dict(
        success=True, knowledge={"summary":"New roof visible."}, model="mock")
    data = c.post("/api/analyze", data=dict(pair(), allow_external="true")).json
    aid = data["analysis_id"]
    service.generate_structured_analysis.assert_called_once()
    r = c.post("/api/chat", json={"analysis_id":aid, "question":"What has changed?"})
    assert r.json["api_used"] is False and "New roof" in r.json["answer"]
    r = c.post("/api/chat", json={"analysis_id":aid, "question":"Is there a car?"})
    assert r.status_code == 403
    service.ask_followup.assert_not_called()
    assert c.get(f"/api/report/{aid}/pdf").data.startswith(b"%PDF-")
