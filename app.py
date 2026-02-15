"""
Room Mapper - Hlavní aplikace
Kombinuje vizuální odometrii + depth estimation + Wi-Fi/BLE fingerprinting
pro vytvoření 3D modelu místnosti.

Spuštění: python app.py
Otevři: http://localhost:5000
"""

import json
import time
import base64
import threading
import numpy as np
import cv2
from pathlib import Path
from flask import Flask, render_template, Response, jsonify, request

from wifi_scanner import scan, wifi_fingerprint, estimate_position_change
from depth_estimator import DepthEstimator, CaptureManager
from visual_odometry import VisualOdometry

# Optional: Bluetooth scanner
try:
    from bluetooth_scanner import ble_scan_sync, ble_fingerprint
    BLE_AVAILABLE = True
    print("[App] Bluetooth modul nalezen")
except ImportError:
    BLE_AVAILABLE = False
    print("[App] Bluetooth modul nenalezen (volitelné)")

# Optional: ICP registration via Open3D
try:
    import open3d as o3d
    ICP_AVAILABLE = True
    print("[App] Open3D nalezen — ICP registrace dostupna")
except ImportError:
    ICP_AVAILABLE = False
    print("[App] Open3D nenalezen — ICP registrace nedostupna (volitelné)")

# ─── Konfigurace ───────────────────────────────────────────────
APP_HOST = "127.0.0.1"
APP_PORT = 5000
CAMERA_ID = 0
MODEL_TYPE = "MiDaS_small"  # "MiDaS_small", "DPT_Hybrid", "DepthAnything_small"
MAX_DEPTH_M = 5.0           # maximální hloubka v metrech
DOWNSAMPLE = 4              # faktor downsamplingu point cloudu
BILATERAL_FILTER = True     # bilateral filter na depth mapě
OUTLIER_REMOVAL = True      # statistical outlier removal na point cloudu
USE_ICP = True              # ICP refinement (vyžaduje open3d)
USE_BLUETOOTH = True        # BLE sken při capture

# ─── Globální stav ─────────────────────────────────────────────
app = Flask(__name__)

# Lazy inicializace (model se načte až při prvním použití)
depth_estimator = None
capture_mgr = None
visual_odometry = None
captures_data = []           # uložené captures
accumulated_cloud = None     # kumulativní point cloud pro ICP
accumulated_colors = None
lock = threading.Lock()
model_loaded = False
model_loading = False

# Wi-Fi AP calibration data (pro trilateraci)
ap_positions = {}  # {bssid: [x, y, z]}


def get_estimator():
    """Lazy načtení depth modelu."""
    global depth_estimator, model_loaded, model_loading
    if depth_estimator is None and not model_loading:
        model_loading = True
        print("[App] Nacitam depth model (prvni spusteni, muze trvat ~30s)...")
        depth_estimator = DepthEstimator(MODEL_TYPE)
        model_loaded = True
        model_loading = False
    return depth_estimator


def get_camera():
    """Lazy otevření kamery."""
    global capture_mgr
    if capture_mgr is None:
        capture_mgr = CaptureManager(CAMERA_ID)
        capture_mgr.open_camera()
    return capture_mgr


def get_visual_odometry():
    """Lazy inicializace vizuální odometrie."""
    global visual_odometry
    if visual_odometry is None:
        visual_odometry = VisualOdometry()
    return visual_odometry


def icp_refine(new_points, existing_points, initial_transform):
    """
    ICP registrace nového point cloudu proti existujícímu.
    Vrací upravenou transformační matici.
    """
    if not ICP_AVAILABLE or not USE_ICP:
        return initial_transform

    if len(existing_points) < 100 or len(new_points) < 100:
        return initial_transform

    try:
        # Vytvoření Open3D point cloudů
        source = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(new_points.astype(np.float64))

        target = o3d.geometry.PointCloud()
        target.points = o3d.utility.Vector3dVector(existing_points.astype(np.float64))

        # Downsample pro rychlost
        voxel_size = 0.05
        source_down = source.voxel_down_sample(voxel_size)
        target_down = target.voxel_down_sample(voxel_size)

        # Estimate normals
        source_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
        )
        target_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
        )

        # ICP point-to-plane
        threshold = voxel_size * 3
        result = o3d.pipelines.registration.registration_icp(
            source_down, target_down,
            threshold,
            initial_transform.astype(np.float64),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=50
            )
        )

        fitness = result.fitness
        rmse = result.inlier_rmse

        print(f"[ICP] Fitness: {fitness:.3f}, RMSE: {rmse:.4f}")

        # Pouze pokud je ICP dostatečně dobrý
        if fitness > 0.3:
            print(f"[ICP] Pouzivam ICP refined transform")
            return result.transformation.astype(np.float64)
        else:
            print(f"[ICP] Nizky fitness ({fitness:.3f}), pouzivam VO transform")
            return initial_transform

    except Exception as e:
        print(f"[ICP] Chyba: {e}")
        return initial_transform


# ─── Routy ─────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Vrátí stav aplikace."""
    vo = get_visual_odometry() if visual_odometry else None
    return jsonify({
        "model_loaded": model_loaded,
        "model_loading": model_loading,
        "camera_open": capture_mgr is not None and capture_mgr.cap is not None,
        "captures_count": len(captures_data),
        "total_points": sum(c.get("num_points", 0) for c in captures_data),
        "vo_active": vo is not None,
        "icp_available": ICP_AVAILABLE,
        "ble_available": BLE_AVAILABLE,
    })


@app.route("/api/init", methods=["POST"])
def api_init():
    """Inicializace modelu a kamery."""
    def init_worker():
        get_estimator()
    threading.Thread(target=init_worker, daemon=True).start()
    get_camera()
    get_visual_odometry()  # Inicializace VO
    return jsonify({"status": "initializing"})


def gen_video_feed():
    """Generátor pro video stream (MJPEG)."""
    cam = get_camera()
    while True:
        frame_bytes = cam.get_frame_as_jpeg()
        if frame_bytes is None:
            time.sleep(0.1)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
        time.sleep(0.033)  # ~30 FPS


@app.route("/video_feed")
def video_feed():
    """MJPEG stream z webkamery."""
    return Response(
        gen_video_feed(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/wifi_scan")
def api_wifi_scan():
    """Provede Wi-Fi sken a vrátí výsledky."""
    networks = scan()
    fp = wifi_fingerprint(networks)
    return jsonify({
        "networks_count": len(networks),
        "networks": [
            {
                "ssid": n.ssid,
                "bssid": n.bssid,
                "rssi": n.rssi,
                "channel": n.channel
            }
            for n in sorted(networks, key=lambda x: x.rssi, reverse=True)
        ],
        "fingerprint": fp
    })


@app.route("/api/ble_scan")
def api_ble_scan():
    """Provede BLE sken a vrátí výsledky."""
    if not BLE_AVAILABLE:
        return jsonify({"error": "Bluetooth modul nenalezen", "devices": []}), 404

    try:
        devices = ble_scan_sync(timeout=4.0)
        return jsonify({
            "devices_count": len(devices),
            "devices": [
                {
                    "name": d.name,
                    "address": d.address,
                    "rssi": d.rssi,
                    "distance_m": d.distance_m,
                }
                for d in sorted(devices, key=lambda x: x.rssi, reverse=True)
            ]
        })
    except Exception as e:
        print(f"[BLE] Chyba pri skenovani: {e}")
        return jsonify({"error": str(e), "devices": []}), 500


@app.route("/api/capture", methods=["POST"])
def api_capture():
    """
    Zachytí snímek, spočítá depth mapu, vytvoří point cloud,
    aplikuje vizuální odometrii pro zarovnání,
    a přidá Wi-Fi + BLE fingerprint.
    """
    global accumulated_cloud, accumulated_colors

    estimator = get_estimator()
    if estimator is None:
        return jsonify({"error": "Model se stale nacita, pockej..."}), 503

    cam = get_camera()
    frame = cam.get_frame()
    if frame is None:
        return jsonify({"error": "Nepodarilo se zachytit snimek"}), 500

    vo = get_visual_odometry()

    # ── Visual Odometry ──────────────────────────────────
    t_vo_start = time.time()
    vo_result = vo.process_frame(frame)
    t_vo = time.time() - t_vo_start

    vo_transform = vo_result['transform']
    vo_confidence = vo_result['confidence']
    vo_method = vo_result['method']

    print(f"[App] VO: method={vo_method}, confidence={vo_confidence}, "
          f"matches={vo_result['num_matches']}, inliers={vo_result['num_inliers']}")

    # ── Depth estimation ─────────────────────────────────
    t0 = time.time()
    depth_map = estimator.estimate(frame)
    t_depth = time.time() - t0

    # ── Point cloud ──────────────────────────────────────
    points, colors = estimator.depth_to_pointcloud(
        frame, depth_map,
        max_depth=MAX_DEPTH_M,
        downsample=DOWNSAMPLE,
        bilateral_filter=BILATERAL_FILTER,
        outlier_removal=OUTLIER_REMOVAL,
    )

    # ── Transformace point cloudu pomocí VO ──────────────
    if len(points) > 0:
        # ICP refinement pokud máme existující cloud
        if accumulated_cloud is not None and len(accumulated_cloud) > 0:
            refined_transform = icp_refine(points, accumulated_cloud, vo_transform)
        else:
            refined_transform = vo_transform

        # Transformace bodů do globálního souřadnicového systému
        points_transformed = vo.transform_pointcloud(points, refined_transform)

        # Akumulace point cloudu pro budoucí ICP
        if accumulated_cloud is None:
            accumulated_cloud = points_transformed.copy()
            accumulated_colors = colors.copy()
        else:
            accumulated_cloud = np.vstack([accumulated_cloud, points_transformed])
            accumulated_colors = np.vstack([accumulated_colors, colors])

            # Limit velikosti akumulovaného cloudu (pro výkon)
            max_accumulated = 500000
            if len(accumulated_cloud) > max_accumulated:
                # Náhodný subsample
                indices = np.random.choice(
                    len(accumulated_cloud), max_accumulated, replace=False
                )
                accumulated_cloud = accumulated_cloud[indices]
                accumulated_colors = accumulated_colors[indices]
    else:
        points_transformed = points

    # ── Wi-Fi fingerprint ────────────────────────────────
    t1 = time.time()
    networks = scan()
    fp = wifi_fingerprint(networks)
    t_wifi = time.time() - t1

    # Wi-Fi change (pro zobrazení v UI)
    wifi_change = 0.0
    if captures_data:
        prev_fp = captures_data[-1].get("wifi_fingerprint", {})
        wifi_change = estimate_position_change(prev_fp, fp)

    # ── BLE fingerprint (volitelné) ──────────────────────
    ble_devices_count = 0
    ble_data = []
    if BLE_AVAILABLE and USE_BLUETOOTH:
        try:
            from bluetooth_scanner import ble_scan_sync
            devices = ble_scan_sync(timeout=3.0)
            ble_devices_count = len(devices)
            ble_data = [
                {"name": d.name, "address": d.address, "rssi": d.rssi}
                for d in devices[:10]  # max 10 pro úsporu místa
            ]
        except Exception as e:
            print(f"[App] BLE sken selhal: {e}")

    # ── Depth mapa jako base64 obrázek pro preview ───────
    depth_color = estimator.depth_to_colormap(depth_map)
    _, depth_jpg = cv2.imencode(".jpg", depth_color, [cv2.IMWRITE_JPEG_QUALITY, 75])
    depth_b64 = base64.b64encode(depth_jpg).decode("utf-8")

    # Thumbnail
    _, thumb_jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    thumb_b64 = base64.b64encode(thumb_jpg).decode("utf-8")

    capture_id = len(captures_data)

    with lock:
        capture_entry = {
            "id": capture_id,
            "timestamp": time.time(),
            "num_points": len(points),
            "wifi_networks": len(networks),
            "wifi_change": wifi_change,
            "wifi_fingerprint": fp,
            "ble_devices": ble_devices_count,
            "vo_method": vo_method,
            "vo_confidence": vo_confidence,
            "vo_matches": vo_result['num_matches'],
            "vo_inliers": vo_result['num_inliers'],
            "depth_time": round(t_depth, 2),
            "vo_time": round(t_vo, 3),
            "wifi_time": round(time.time() - t1, 2),
            # Point cloud data (pro 3D vizualizaci)
            "points": points_transformed.tolist(),
            "colors": colors.tolist(),
        }
        captures_data.append(capture_entry)

    return jsonify({
        "id": capture_id,
        "num_points": len(points),
        "wifi_networks": len(networks),
        "wifi_change": round(wifi_change, 3),
        "ble_devices": ble_devices_count,
        "vo_method": vo_method,
        "vo_confidence": round(vo_confidence, 3),
        "vo_matches": vo_result['num_matches'],
        "vo_inliers": vo_result['num_inliers'],
        "depth_time": round(t_depth, 2),
        "vo_time": round(t_vo, 3),
        "depth_preview": f"data:image/jpeg;base64,{depth_b64}",
        "thumbnail": f"data:image/jpeg;base64,{thumb_b64}",
    })


@app.route("/api/pointcloud")
def api_pointcloud():
    """Vrátí kompletní point cloud ze všech captures."""
    if not captures_data:
        return jsonify({"points": [], "colors": [], "count": 0})

    all_points = []
    all_colors = []

    for cap in captures_data:
        all_points.extend(cap["points"])
        all_colors.extend(cap["colors"])

    return jsonify({
        "count": len(all_points),
        "captures": len(captures_data),
        "points": all_points,
        "colors": all_colors,
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Smaže všechny captures a resetuje VO."""
    global captures_data, accumulated_cloud, accumulated_colors

    with lock:
        captures_data = []
        accumulated_cloud = None
        accumulated_colors = None

    # Reset vizuální odometrie
    if visual_odometry is not None:
        visual_odometry.reset()

    return jsonify({"status": "reset", "captures": 0})


@app.route("/api/settings", methods=["GET"])
def api_settings_get():
    """Vrátí aktuální konfiguraci."""
    return jsonify({
        "model_type": MODEL_TYPE,
        "max_depth": MAX_DEPTH_M,
        "downsample": DOWNSAMPLE,
        "camera_id": CAMERA_ID,
        "bilateral_filter": BILATERAL_FILTER,
        "outlier_removal": OUTLIER_REMOVAL,
        "use_icp": USE_ICP and ICP_AVAILABLE,
        "icp_available": ICP_AVAILABLE,
        "use_bluetooth": USE_BLUETOOTH and BLE_AVAILABLE,
        "ble_available": BLE_AVAILABLE,
    })


@app.route("/api/settings", methods=["POST"])
def api_settings_post():
    """Aktualizuje konfiguraci."""
    global MODEL_TYPE, MAX_DEPTH_M, DOWNSAMPLE, BILATERAL_FILTER
    global OUTLIER_REMOVAL, USE_ICP, USE_BLUETOOTH, depth_estimator

    data = request.get_json()
    requires_reinit = False

    valid_models = ("MiDaS_small", "DPT_Hybrid", "DepthAnything_small")
    if "model_type" in data and data["model_type"] in valid_models:
        if data["model_type"] != MODEL_TYPE:
            MODEL_TYPE = data["model_type"]
            requires_reinit = True
            # Reset estimator so it gets re-created with new model
            depth_estimator = None
            print(f"[App] Model zmenen na: {MODEL_TYPE}")

    if "max_depth" in data:
        val = float(data["max_depth"])
        if 1.0 <= val <= 20.0:
            MAX_DEPTH_M = val
            print(f"[App] Max hloubka zmenena na: {MAX_DEPTH_M}m")

    if "downsample" in data:
        val = int(data["downsample"])
        if 1 <= val <= 8:
            DOWNSAMPLE = val
            print(f"[App] Downsample zmenen na: {DOWNSAMPLE}")

    if "bilateral_filter" in data:
        BILATERAL_FILTER = bool(data["bilateral_filter"])
        print(f"[App] Bilateral filter: {BILATERAL_FILTER}")

    if "outlier_removal" in data:
        OUTLIER_REMOVAL = bool(data["outlier_removal"])
        print(f"[App] Outlier removal: {OUTLIER_REMOVAL}")

    if "use_icp" in data:
        USE_ICP = bool(data["use_icp"]) and ICP_AVAILABLE
        print(f"[App] ICP: {USE_ICP}")

    if "use_bluetooth" in data:
        USE_BLUETOOTH = bool(data["use_bluetooth"]) and BLE_AVAILABLE
        print(f"[App] Bluetooth: {USE_BLUETOOTH}")

    return jsonify({
        "status": "ok",
        "requires_reinit": requires_reinit,
        "model_type": MODEL_TYPE,
        "max_depth": MAX_DEPTH_M,
        "downsample": DOWNSAMPLE,
        "bilateral_filter": BILATERAL_FILTER,
        "outlier_removal": OUTLIER_REMOVAL,
        "use_icp": USE_ICP,
        "use_bluetooth": USE_BLUETOOTH,
    })


@app.route("/api/wifi_calibrate", methods=["POST"])
def api_wifi_calibrate():
    """
    Uloží pozice Wi-Fi AP pro trilateraci.
    Očekává JSON: { "ap_positions": { "aa:bb:cc:dd:ee:ff": [x, y, z], ... } }
    """
    global ap_positions
    data = request.get_json()

    if "ap_positions" in data:
        ap_positions = data["ap_positions"]
        print(f"[App] Wi-Fi kalibrace: {len(ap_positions)} AP")
        return jsonify({
            "status": "ok",
            "calibrated_aps": len(ap_positions),
        })

    return jsonify({"error": "Chybi pole ap_positions"}), 400


@app.route("/api/vo_trajectory")
def api_vo_trajectory():
    """Vrátí trajektorii kamery z vizuální odometrie."""
    if visual_odometry is None:
        return jsonify({"positions": [], "count": 0})

    trajectory = visual_odometry.get_trajectory()
    return jsonify({
        "positions": trajectory.tolist(),
        "count": len(trajectory),
    })


@app.route("/api/export_ply")
def api_export_ply():
    """Exportuje point cloud jako PLY soubor."""
    if not captures_data:
        return jsonify({"error": "Zadna data k exportu"}), 400

    all_points = []
    all_colors = []
    for cap in captures_data:
        all_points.extend(cap["points"])
        all_colors.extend(cap["colors"])

    # PLY formát
    header = f"""ply
format ascii 1.0
element vertex {len(all_points)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
    lines = [header]
    for pt, col in zip(all_points, all_colors):
        r, g, b = int(col[0] * 255), int(col[1] * 255), int(col[2] * 255)
        lines.append(f"{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f} {r} {g} {b}")

    ply_content = "\n".join(lines)

    return Response(
        ply_content,
        mimetype="text/plain",
        headers={"Content-Disposition": "attachment; filename=room_scan.ply"}
    )


# ─── Spuštění ──────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  [App] Room Mapper - 3D skenovani mistnosti")
    print("  Visual Odometry + Depth Estimation + Wi-Fi/BLE")
    print("=" * 60)
    print(f"\n  Otevri prohlizec: http://{APP_HOST}:{APP_PORT}\n")
    print("  Postup:")
    print("  1. Klikni 'Inicializovat' pro nacteni modelu (~30s)")
    print("  2. Namir notebook na ruzne casti mistnosti")
    print("  3. Klikni 'Zachytit' pro kazdy uhel")
    print("  4. Sleduj jak se stavi 3D model v realnem case")
    print(f"\n  Moduly: ICP={'ANO' if ICP_AVAILABLE else 'NE'} | "
          f"BLE={'ANO' if BLE_AVAILABLE else 'NE'}")
    print("=" * 60)

    app.run(host=APP_HOST, port=APP_PORT, debug=False, threaded=True)
