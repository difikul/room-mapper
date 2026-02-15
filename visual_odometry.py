"""
Visual Odometry modul pro Room Mapper.

Používá ORB feature matching mezi po sobě jdoucími snímky
pro odhad relativního pohybu kamery (rotace + translace).
Stavět kumulativní pose chain pro zarovnání point cloudů.
"""

import cv2
import numpy as np
from typing import Optional, Tuple


class VisualOdometry:
    """
    Vizuální odometrie pomocí ORB feature matchingu.

    Sleduje pohyb kamery mezi po sobě jdoucími snímky
    a udržuje kumulativní transformační matici (pose chain).
    """

    def __init__(self, num_features: int = 2000, match_ratio: float = 0.75):
        """
        Args:
            num_features: počet ORB features k detekci
            match_ratio: Lowe's ratio test threshold (nižší = přísnější)
        """
        self.orb = cv2.ORB_create(num_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.match_ratio = match_ratio

        # Stav
        self.prev_frame_gray = None
        self.prev_keypoints = None
        self.prev_descriptors = None

        # Kumulativní pose (4x4 matice, identity = počáteční pozice)
        self.cumulative_pose = np.eye(4)

        # Historie poses pro každý capture
        self.pose_history = [np.eye(4).copy()]

        # Camera intrinsics (nastaví se při prvním volání)
        self.camera_matrix = None

        print("[VO] Visual Odometry inicializována")

    def set_camera_intrinsics(self, width: int, height: int, fov_h: float = 60.0):
        """
        Nastaví camera intrinsics z rozlišení a FOV.

        Args:
            width: šířka snímku v pixelech
            height: výška snímku v pixelech
            fov_h: horizontální FOV ve stupních
        """
        fx = width / (2 * np.tan(np.radians(fov_h / 2)))
        fy = fx
        cx = width / 2
        cy = height / 2

        self.camera_matrix = np.array([
            [fx,  0, cx],
            [ 0, fy, cy],
            [ 0,  0,  1]
        ], dtype=np.float64)

        print(f"[VO] Camera intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Zpracuje nový snímek a odhadne relativní pohyb kamery.

        Args:
            frame: BGR snímek z kamery (H, W, 3)

        Returns:
            dict s klíči:
                - 'transform': 4x4 kumulativní transformační matice
                - 'relative_transform': 4x4 relativní transformace oproti předchozímu
                - 'num_matches': počet matchnutých features
                - 'num_inliers': počet inlierů po RANSAC
                - 'confidence': skóre důvěry 0-1
                - 'method': použitá metoda ('visual_odometry' nebo 'fallback')
        """
        # Konverze na grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Nastavení camera intrinsics pokud ještě nejsou
        if self.camera_matrix is None:
            h, w = gray.shape
            self.set_camera_intrinsics(w, h)

        # Detekce ORB features
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        # První snímek — jen uložíme
        if self.prev_frame_gray is None or self.prev_descriptors is None:
            self.prev_frame_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return {
                'transform': self.cumulative_pose.copy(),
                'relative_transform': np.eye(4),
                'num_matches': 0,
                'num_inliers': 0,
                'confidence': 1.0,
                'method': 'first_frame',
            }

        # Nedostatek features
        if descriptors is None or len(keypoints) < 10:
            print(f"[VO] Nedostatek features v novém snímku ({len(keypoints) if keypoints else 0})")
            result = self._fallback_result()
            self.prev_frame_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return result

        if self.prev_descriptors is None or len(self.prev_keypoints) < 10:
            print("[VO] Nedostatek features v předchozím snímku")
            result = self._fallback_result()
            self.prev_frame_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return result

        # Feature matching s Lowe's ratio test
        try:
            raw_matches = self.bf.knnMatch(self.prev_descriptors, descriptors, k=2)
        except cv2.error as e:
            print(f"[VO] Chyba při matchování: {e}")
            result = self._fallback_result()
            self.prev_frame_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return result

        # Lowe's ratio test
        good_matches = []
        for match_pair in raw_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.match_ratio * n.distance:
                    good_matches.append(m)

        num_matches = len(good_matches)
        print(f"[VO] Features: {len(self.prev_keypoints)} / {len(keypoints)}, "
              f"Matches: {num_matches}")

        # Minimálně 8 matchů pro Essential Matrix
        if num_matches < 8:
            print(f"[VO] Příliš málo matchů ({num_matches}), používám fallback")
            result = self._fallback_result()
            self.prev_frame_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return result

        # Extrakce matchnutých bodů
        pts_prev = np.float32([
            self.prev_keypoints[m.queryIdx].pt for m in good_matches
        ])
        pts_curr = np.float32([
            keypoints[m.trainIdx].pt for m in good_matches
        ])

        # Odhad Essential Matrix pomocí RANSAC
        E, mask = cv2.findEssentialMat(
            pts_prev, pts_curr,
            self.camera_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )

        if E is None or mask is None:
            print("[VO] Nelze odhadnout Essential Matrix")
            result = self._fallback_result()
            self.prev_frame_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return result

        num_inliers = int(mask.sum())
        inlier_ratio = num_inliers / num_matches

        print(f"[VO] Essential Matrix: {num_inliers} inlierů "
              f"({inlier_ratio:.1%} z {num_matches} matchů)")

        # Recovery rotace a translace z Essential Matrix
        _, R, t, pose_mask = cv2.recoverPose(
            E, pts_prev, pts_curr,
            self.camera_matrix, mask=mask
        )

        # Kontrola kvality — rotace by neměla být příliš velká
        rotation_angle = np.arccos(
            np.clip((np.trace(R) - 1) / 2, -1, 1)
        )
        rotation_degrees = np.degrees(rotation_angle)

        print(f"[VO] Rotace: {rotation_degrees:.1f}°, "
              f"Translace: [{t[0,0]:.3f}, {t[1,0]:.3f}, {t[2,0]:.3f}]")

        # Příliš velká rotace nebo příliš málo inlierů = nespolehlivý odhad
        confidence = min(1.0, inlier_ratio * 2.0) * min(1.0, num_inliers / 20.0)

        if rotation_degrees > 45 or confidence < 0.2:
            print(f"[VO] Nízká důvěra ({confidence:.2f}), rotace {rotation_degrees:.1f}° — fallback")
            result = self._fallback_result()
            self.prev_frame_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return result

        # Sestavení 4x4 transformační matice
        # Škálování translace — MiDaS dává relativní hloubku,
        # takže používáme fixní scale factor
        scale = 1.0  # Bude upřesněno pomocí ICP pokud je dostupný
        relative_transform = np.eye(4)
        relative_transform[:3, :3] = R
        relative_transform[:3, 3] = (t * scale).flatten()

        # Aktualizace kumulativní pose
        self.cumulative_pose = self.cumulative_pose @ relative_transform

        # Uložení do historie
        self.pose_history.append(self.cumulative_pose.copy())

        # Update předchozího snímku
        self.prev_frame_gray = gray
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors

        return {
            'transform': self.cumulative_pose.copy(),
            'relative_transform': relative_transform,
            'num_matches': num_matches,
            'num_inliers': num_inliers,
            'confidence': round(confidence, 3),
            'method': 'visual_odometry',
        }

    def _fallback_result(self) -> dict:
        """Vrátí výsledek s identitní transformací (žádný pohyb)."""
        # Přidáme kopii aktuální pose (bez změny)
        self.pose_history.append(self.cumulative_pose.copy())

        return {
            'transform': self.cumulative_pose.copy(),
            'relative_transform': np.eye(4),
            'num_matches': 0,
            'num_inliers': 0,
            'confidence': 0.0,
            'method': 'fallback',
        }

    def transform_pointcloud(
        self,
        points: np.ndarray,
        transform: np.ndarray
    ) -> np.ndarray:
        """
        Aplikuje 4x4 transformační matici na point cloud.

        Args:
            points: (N, 3) pole 3D bodů
            transform: 4x4 transformační matice

        Returns:
            (N, 3) transformované body
        """
        if points.shape[0] == 0:
            return points

        # Konverze na homogenní souřadnice (N, 4)
        ones = np.ones((points.shape[0], 1), dtype=points.dtype)
        points_h = np.hstack([points, ones])

        # Aplikace transformace
        transformed = (transform @ points_h.T).T

        return transformed[:, :3].astype(np.float32)

    def reset(self):
        """Resetuje stav odometrie."""
        self.prev_frame_gray = None
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.cumulative_pose = np.eye(4)
        self.pose_history = [np.eye(4).copy()]
        print("[VO] Visual Odometry resetována")

    def get_trajectory(self) -> np.ndarray:
        """
        Vrátí trajektorii kamery jako pole pozic.

        Returns:
            (N, 3) pole pozic kamery v prostoru
        """
        positions = []
        for pose in self.pose_history:
            pos = pose[:3, 3]
            positions.append(pos)
        return np.array(positions)


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":
    vo = VisualOdometry()
    print("[VO] Test: modul načten úspěšně")
    print(f"[VO] Počáteční pose:\n{vo.cumulative_pose}")
