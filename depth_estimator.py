"""
Depth Estimator Module
Monokulární odhad hloubky z webkamery pomocí MiDaS / Depth Anything v2 (PyTorch).
Generuje depth mapy a konvertuje je na 3D point cloudy.
Obsahuje filtrování (bilateral, outlier removal).
"""

import cv2
import numpy as np
import torch
import time
from pathlib import Path
from typing import Tuple, Optional


class DepthEstimator:
    """Odhad hloubky pomocí MiDaS nebo Depth Anything v2 modelu."""

    def __init__(self, model_type: str = "MiDaS_small"):
        """
        Inicializace depth modelu.
        model_type:
            "MiDaS_small" — rychlý, CPU-friendly (výchozí)
            "DPT_Hybrid" — lepší kvalita, pomalejší
            "DepthAnything_small" — Depth Anything v2 (nejlepší poměr kvalita/rychlost)
        """
        print(f"[Depth] Načítám model {model_type}...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        print(f"[Depth] Zařízení: {self.device}")

        if model_type == "DepthAnything_small":
            self._load_depth_anything()
        else:
            self._load_midas(model_type)

        print("[Depth] Model načten.")

    def _load_midas(self, model_type: str):
        """Načte MiDaS model přes torch hub."""
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.model.to(self.device)
        self.model.eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if model_type in ["DPT_Large", "DPT_Hybrid"]:
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

        self._inference_fn = self._estimate_midas

    def _load_depth_anything(self):
        """Načte Depth Anything v2 model."""
        try:
            from transformers import pipeline
            print("[Depth] Načítám Depth Anything v2 (small)...")
            self._da_pipe = pipeline(
                task="depth-estimation",
                model="depth-anything/Depth-Anything-V2-Small-hf",
                device=0 if self.device.type == "cuda" else -1,
            )
            self._inference_fn = self._estimate_depth_anything
            print("[Depth] Depth Anything v2 načten.")
        except ImportError:
            print("[Depth] VAROVÁNÍ: transformers není nainstalován, "
                  "padám zpět na MiDaS_small")
            self.model_type = "MiDaS_small"
            self._load_midas("MiDaS_small")
        except Exception as e:
            print(f"[Depth] VAROVÁNÍ: Depth Anything se nepodařilo načíst ({e}), "
                  "padám zpět na MiDaS_small")
            self.model_type = "MiDaS_small"
            self._load_midas("MiDaS_small")

    def estimate(self, image: np.ndarray) -> np.ndarray:
        """
        Odhadne hloubkovou mapu z BGR obrázku.
        Vrací normalizovanou depth mapu (0-1, kde 1 = nejblíže).
        """
        return self._inference_fn(image)

    def _estimate_midas(self, image: np.ndarray) -> np.ndarray:
        """MiDaS inference."""
        input_batch = self.transform(image).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth_map = prediction.cpu().numpy()

        # Normalizace do 0-1
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        if depth_max - depth_min > 0:
            depth_map = (depth_map - depth_min) / (depth_max - depth_min)
        else:
            depth_map = np.zeros_like(depth_map)

        return depth_map

    def _estimate_depth_anything(self, image: np.ndarray) -> np.ndarray:
        """Depth Anything v2 inference."""
        from PIL import Image

        # Konverze BGR → RGB → PIL
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        result = self._da_pipe(pil_img)
        depth_map = np.array(result["depth"])

        # Resize na originální velikost pokud se liší
        if depth_map.shape != image.shape[:2]:
            depth_map = cv2.resize(
                depth_map, (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_CUBIC
            )

        # Normalizace do 0-1 (Depth Anything: vyšší = bližší)
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        if depth_max - depth_min > 0:
            depth_map = (depth_map - depth_min) / (depth_max - depth_min)
        else:
            depth_map = np.zeros_like(depth_map)

        return depth_map.astype(np.float32)

    def depth_to_colormap(self, depth_map: np.ndarray) -> np.ndarray:
        """Převede depth mapu na barevnou vizualizaci."""
        depth_uint8 = (depth_map * 255).astype(np.uint8)
        return cv2.applyColorMap(depth_uint8, cv2.COLORMAP_MAGMA)

    def depth_to_pointcloud(
        self,
        image: np.ndarray,
        depth_map: np.ndarray,
        fov_h: float = 60.0,
        max_depth: float = 5.0,
        downsample: int = 4,
        bilateral_filter: bool = True,
        outlier_removal: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Převede RGB obrázek + depth mapu na 3D point cloud.

        Args:
            image: BGR obrázek (H, W, 3)
            depth_map: normalizovaná depth mapa (H, W), 0-1
            fov_h: horizontální FOV kamery ve stupních
            max_depth: maximální hloubka v metrech
            downsample: faktor downsamplingu (4 = každý 4. pixel)
            bilateral_filter: aplikovat bilateral filter na depth mapu
            outlier_removal: aplikovat statistical outlier removal

        Returns:
            points: (N, 3) pole 3D bodů [x, y, z]
            colors: (N, 3) pole barev [r, g, b] normalizované 0-1
        """
        h, w = depth_map.shape

        # Bilateral filter — vyhlazuje šum při zachování hran
        if bilateral_filter:
            depth_uint8 = (depth_map * 255).astype(np.uint8)
            depth_filtered = cv2.bilateralFilter(depth_uint8, d=5, sigmaColor=75, sigmaSpace=75)
            depth_map = depth_filtered.astype(np.float32) / 255.0

        # Intrinsické parametry kamery (odhad z FOV)
        fx = w / (2 * np.tan(np.radians(fov_h / 2)))
        fy = fx  # předpokládáme čtvercové pixely
        cx, cy = w / 2, h / 2

        # Vytvoření mřížky pixelů (s downsamplingem)
        u = np.arange(0, w, downsample)
        v = np.arange(0, h, downsample)
        u, v = np.meshgrid(u, v)

        # Depth hodnoty (inverzní hloubka, 1 = blízko)
        z = depth_map[v, u]

        # Převod na metrické hloubky (hrubý odhad)
        z_metric = (1.0 - z) * max_depth + 0.1  # invertujeme, min 0.1m

        # Filtr: odstraníme příliš vzdálené body
        valid = z_metric < max_depth * 0.95

        # Back-projection do 3D
        x_3d = (u - cx) * z_metric / fx
        y_3d = (v - cy) * z_metric / fy
        z_3d = z_metric

        # Sestavení point cloudu
        points = np.stack([x_3d[valid], -y_3d[valid], -z_3d[valid]], axis=-1)

        # Barvy z obrázku
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.shape[-1] == 3 else image
        img_ds = img_rgb[::downsample, ::downsample]
        colors = img_ds[valid] / 255.0

        points = points.astype(np.float32)
        colors = colors.astype(np.float32)

        # Statistical Outlier Removal
        if outlier_removal and len(points) > 50:
            points, colors = self.filter_outliers(points, colors)

        return points, colors

    @staticmethod
    def filter_outliers(
        points: np.ndarray,
        colors: np.ndarray,
        k: int = 20,
        std_ratio: float = 2.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Odstraní statistické outliery z point cloudu.

        Pro každý bod spočítá průměrnou vzdálenost k k-nejbližším sousedům.
        Body s průměrnou vzdáleností > mean + std_ratio * std se odstraní.

        Args:
            points: (N, 3) pole 3D bodů
            colors: (N, 3) pole barev
            k: počet nejbližších sousedů
            std_ratio: koeficient pro práh (2.0 = 95% konfidenční interval)

        Returns:
            filtrované points a colors
        """
        try:
            from scipy.spatial import cKDTree

            if len(points) < k + 1:
                return points, colors

            tree = cKDTree(points)
            distances, _ = tree.query(points, k=k + 1)  # +1 protože bod sám je nejbližší
            mean_dist = distances[:, 1:].mean(axis=1)  # skip self

            threshold = mean_dist.mean() + std_ratio * mean_dist.std()
            mask = mean_dist < threshold

            n_removed = len(points) - mask.sum()
            if n_removed > 0:
                print(f"[Depth] Outlier removal: odstraněno {n_removed} bodů "
                      f"({n_removed / len(points) * 100:.1f}%)")

            return points[mask], colors[mask]

        except ImportError:
            print("[Depth] VAROVÁNÍ: scipy není nainstalován, přeskakuji outlier removal")
            return points, colors


class CaptureManager:
    """Správa webcam snímků a jejich zpracování."""

    def __init__(self, camera_id: int = 0):
        self.camera_id = camera_id
        self.cap = None
        self.captures = []

    def open_camera(self) -> bool:
        """Otevře webkameru."""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print("[Camera] Nepodařilo se otevřít kameru!")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[Camera] Kamera otevřena.")
        return True

    def get_frame(self) -> Optional[np.ndarray]:
        """Zachytí jeden snímek z kamery."""
        if self.cap is None or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        """Uvolní kameru."""
        if self.cap:
            self.cap.release()
            print("[Camera] Kamera uvolněna.")

    def get_frame_as_jpeg(self) -> Optional[bytes]:
        """Zachytí snímek a vrátí jako JPEG bytes."""
        frame = self.get_frame()
        if frame is None:
            return None
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes()


if __name__ == "__main__":
    print("Test depth estimation...")
    estimator = DepthEstimator("MiDaS_small")

    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"Snímek: {frame.shape}")
            depth = estimator.estimate(frame)
            print(f"Depth mapa: {depth.shape}, min={depth.min():.3f}, max={depth.max():.3f}")

            points, colors = estimator.depth_to_pointcloud(
                frame, depth, bilateral_filter=True, outlier_removal=True
            )
            print(f"Point cloud: {points.shape[0]} bodů")

            depth_color = estimator.depth_to_colormap(depth)
            cv2.imshow("Frame", frame)
            cv2.imshow("Depth", depth_color)
            cv2.waitKey(0)
        cap.release()
    cv2.destroyAllWindows()
