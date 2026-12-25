import os
import threading
import time

import pytest

from backend import app as web


def test_defaults():
    sid, args = web.art_arguments({"sample_id": "0"})
    assert sid == "000000"
    flags = dict(zip(args[::2], args[1::2]))
    assert float(flags["--eps-pixel"]) == 12.75
    assert float(flags["--step-pixel"]) == pytest.approx(2.55)
    assert flags["--steps"] == "10"


@pytest.mark.parametrize("payload", [
    {"sample_id": "../0"},
    {"sample_id": "0", "batch_size": 201},
    {"sample_id": "0", "attack_method": "FGSM"},
    {"sample_id": "0", "attack_params": {"steps": 0}},
    {"sample_id": "0", "defense_params": {"kernel_size": 4}},
])
def test_reject_invalid(payload):
    assert web.app.test_client().post("/api/experiment/run", json=payload).status_code == 400


def test_failure_has_no_simulated_result(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(web.subprocess, "run", fail)
    web.run_art(tmp_path, "000000", [])
    assert not (tmp_path / "result.json").exists()
    assert "GPU unavailable" in (tmp_path / "progress.json").read_text(encoding="utf-8")


@pytest.mark.skipif(os.getenv("ART_HTTP_TEST") != "1", reason="requires local CUDA and KITTI")
def test_art_http():
    import requests
    from werkzeug.serving import make_server

    with make_server("127.0.0.1", 0, web.app) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"

        def get(path):
            response = requests.get(url + path, timeout=15)
            response.raise_for_status()
            return response.json()

        try:
            assert "000013" in get("/api/samples")["samples"]
            assert get("/api/samples/000013/preview")["point_count"] > 0
            payload = {
                "batch_size": 2, "sample_id": "000013", "attack_method": "PGD", "defense_method": "SOR",
                "attack_params": {"epsilon": 0.2, "perturb_ratio": 0.15, "steps": 4,
                                  "epsilon_image": 0.04, "step_size": 0.008},
                "defense_params": {"k": 16, "std_ratio": 1.5, "kernel_size": 7, "sigma": 1.2},
            }
            response = requests.post(url + "/api/experiment/run", json=payload, timeout=15)
            eid = response.json()["experiment_id"]
            base = "/api/experiment/" + eid
            for _ in range(90):
                status = get(base + "/progress")
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(2)
            assert status["status"] == "completed", status
            result = get(base + "/result")
            assert get("/api/history/" + eid) == result
            assert result in get("/api/history")["experiments"]
            report = get("/outputs/" + eid + "/report.json")
            raw = get("/outputs/" + eid + "/000013/result.json")
            assert raw["attack"]["image"]["grad_norm"] > 0
            assert raw["attack"]["image"]["steps"] == 4
            assert raw["attack"]["image"]["eps_pixel"] == pytest.approx(10.2)
            assert raw["defense"]["image"]["kernel_size"] == 7
            assert result["predictions"]["attacked"]["confidence"] == max(raw["confidences"]["adversarial"])
            ap = result["official_kitti_metric"]
            assert ap == report["official_kitti_metric"]
            assert ap["samples"] == ["000013", "000014"]
            assert set(ap["stages"]) == {"clean", "adversarial", "baseline", "defended"}
            assert "KITTI/Overall_3D_AP40_moderate" in ap["stages"]["defended"]
            assert result["mode"] == "real"
            for path in [*result["images"].values(), *result["bevs"].values()]:
                assert requests.get(url + "/files/" + path, timeout=15).content.startswith(b"\x89PNG")
        finally:
            server.shutdown()


def test_scan_repair_preserves_input():
    import numpy as np
    from backend.experiment_core import defend_scan
    points = np.zeros((101, 4), dtype=np.float32)
    points[:, 0] = 8
    points[:, 1] = np.arange(len(points)) * 0.02
    points[:, 3] = np.arange(len(points))
    points[50, :3] += 0.3
    filtered, stats = defend_scan(points)
    assert stats["scan_repaired"] >= 1
    assert points[50, 0] > 8.2
    np.testing.assert_allclose(filtered[filtered[:, 3] == 50, :3], [[8, 1, 0]], atol=1e-5)


@pytest.mark.skipif(os.getenv("ART_HTTP_TEST") != "1", reason="requires MMDetection3D")
def test_perfect_and_missed_3d(tmp_path):
    import numpy as np
    from scripts.attack import _mm_bootstrap  # noqa: F401
    from scripts.attack.kitti_ap import read_labels, score
    path = tmp_path / "labels.txt"
    path.write_text("Car 0 0 0 100 100 200 200 1.5 1.8 4 0 1.5 20 0.7")
    label = read_labels(path)
    np.testing.assert_allclose(label["dimensions"], [[4, 1.5, 1.8]])
    detection = dict(label, score=np.ones(1))
    perfect = score([label] * 41, [detection] * 41)
    assert perfect["KITTI/Car_3D_AP40_moderate_strict"] == pytest.approx(100)
    assert perfect["KITTI/Overall_BEV_AP40_easy"] == pytest.approx(100 / 3)
    detection["location"] = label["location"] + [0, 4, 0]
    missed = score([label] * 41, [detection] * 41)
    assert missed["KITTI/Car_3D_AP40_moderate_strict"] == 0
    assert missed["KITTI/Car_BEV_AP40_moderate_strict"] == pytest.approx(100)
