"""
Wi-Fi Scanner Module
Skenuje okolní Wi-Fi sítě a jejich sílu signálu (RSSI).
Funguje na Windows (netsh) i Linuxu (nmcli/iwlist).
"""

import subprocess
import platform
import re
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Optional


@dataclass
class WifiNetwork:
    ssid: str
    bssid: str  # MAC adresa AP
    rssi: int   # síla signálu v dBm
    channel: Optional[int] = None


def scan_windows() -> List[WifiNetwork]:
    """Skenuje Wi-Fi sítě na Windows pomocí netsh."""
    try:
        result = subprocess.run(
            ["netsh", "wlan", "show", "networks", "mode=bssid"],
            capture_output=True, text=True, encoding="cp852", errors="replace",
            timeout=10
        )
        networks = []
        current_ssid = ""
        current_bssid = ""
        current_rssi = 0
        current_channel = 0

        for line in result.stdout.split("\n"):
            line = line.strip()
            if "SSID" in line and "BSSID" not in line:
                match = re.search(r"SSID\s*\d*\s*:\s*(.+)", line)
                if match:
                    current_ssid = match.group(1).strip()
            elif "BSSID" in line:
                match = re.search(r"BSSID\s*\d*\s*:\s*(.+)", line)
                if match:
                    current_bssid = match.group(1).strip()
            elif "Signal" in line or "Signál" in line or "Sign" in line:
                match = re.search(r"(\d+)%", line)
                if match:
                    # Převod procent na přibližné dBm
                    pct = int(match.group(1))
                    current_rssi = int((pct / 2) - 100)
            elif "Channel" in line or "Kanál" in line:
                match = re.search(r":\s*(\d+)", line)
                if match:
                    current_channel = int(match.group(1))
                    # Máme kompletní záznam
                    if current_bssid:
                        networks.append(WifiNetwork(
                            ssid=current_ssid or "(skrytá)",
                            bssid=current_bssid,
                            rssi=current_rssi,
                            channel=current_channel
                        ))
                    current_bssid = ""

        return networks
    except Exception as e:
        print(f"[WiFi] Chyba při skenování (Windows): {e}")
        return []


def scan_linux() -> List[WifiNetwork]:
    """Skenuje Wi-Fi sítě na Linuxu pomocí nmcli nebo iwlist."""
    networks = []

    # Zkusíme nmcli
    try:
        result = subprocess.run(
            ["nmcli", "-t", "-f", "SSID,BSSID,SIGNAL,CHAN", "dev", "wifi", "list", "--rescan", "yes"],
            capture_output=True, text=True, timeout=15
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                if not line:
                    continue
                parts = line.split(":")
                if len(parts) >= 4:
                    ssid = parts[0] or "(skrytá)"
                    # BSSID má dvojtečky, takže ho musíme složit
                    bssid = ":".join(parts[1:7])
                    try:
                        signal_pct = int(parts[7]) if len(parts) > 7 else 0
                        channel = int(parts[8]) if len(parts) > 8 else 0
                    except (ValueError, IndexError):
                        signal_pct = 0
                        channel = 0
                    rssi = int((signal_pct / 2) - 100)
                    networks.append(WifiNetwork(
                        ssid=ssid, bssid=bssid, rssi=rssi, channel=channel
                    ))
            return networks
    except FileNotFoundError:
        pass

    # Fallback: iwlist
    try:
        result = subprocess.run(
            ["sudo", "iwlist", "scan"],
            capture_output=True, text=True, timeout=15
        )
        current_bssid = ""
        current_ssid = ""
        current_rssi = 0
        current_channel = 0

        for line in result.stdout.split("\n"):
            line = line.strip()
            if "Cell" in line and "Address:" in line:
                if current_bssid:
                    networks.append(WifiNetwork(
                        ssid=current_ssid or "(skrytá)",
                        bssid=current_bssid,
                        rssi=current_rssi,
                        channel=current_channel
                    ))
                match = re.search(r"Address:\s*(.+)", line)
                current_bssid = match.group(1).strip() if match else ""
                current_ssid = ""
                current_rssi = 0
                current_channel = 0
            elif "ESSID:" in line:
                match = re.search(r'ESSID:"(.+)"', line)
                current_ssid = match.group(1) if match else ""
            elif "Signal level" in line:
                match = re.search(r"Signal level[=:]?\s*(-?\d+)", line)
                if match:
                    current_rssi = int(match.group(1))
            elif "Channel:" in line:
                match = re.search(r"Channel:\s*(\d+)", line)
                if match:
                    current_channel = int(match.group(1))

        if current_bssid:
            networks.append(WifiNetwork(
                ssid=current_ssid or "(skrytá)",
                bssid=current_bssid,
                rssi=current_rssi,
                channel=current_channel
            ))
        return networks
    except Exception as e:
        print(f"[WiFi] Chyba při skenování (Linux): {e}")
        return []


def scan() -> List[WifiNetwork]:
    """Cross-platform Wi-Fi sken."""
    system = platform.system()
    if system == "Windows":
        return scan_windows()
    elif system == "Linux":
        return scan_linux()
    else:
        print(f"[WiFi] Nepodporovaný OS: {system}")
        return []


def estimate_distance(rssi: int, tx_power: int = -40) -> float:
    """
    Odhad vzdálenosti od AP na základě RSSI.
    Používá log-distance path loss model.
    tx_power: referenční RSSI na 1 metr (typicky -40 až -30 dBm)
    """
    if rssi >= 0:
        return 0.0
    n = 2.5  # path loss exponent (2-4, interiér ~2.5-3)
    distance = 10 ** ((tx_power - rssi) / (10 * n))
    return round(distance, 2)


def wifi_fingerprint(networks: List[WifiNetwork]) -> dict:
    """
    Vytvoří Wi-Fi fingerprint z nalezených sítí.
    Vrací slovník {bssid: rssi} seřazený podle síly signálu.
    """
    fp = {}
    for net in sorted(networks, key=lambda x: x.rssi, reverse=True):
        fp[net.bssid] = {
            "ssid": net.ssid,
            "rssi": net.rssi,
            "distance_m": estimate_distance(net.rssi)
        }
    return fp


def trilaterate(ap_positions: dict, fingerprint: dict) -> Optional[list]:
    """
    Odhadne pozici na základě trilaterace z Wi-Fi RSSI.

    Používá Weighted Least Squares — váhy jsou inverzní k odhadované vzdálenosti.
    Vyžaduje alespoň 3 AP se známou pozicí.

    Args:
        ap_positions: {bssid: [x, y, z]} — známé pozice AP
        fingerprint: {bssid: {ssid, rssi, distance_m}} — aktuální Wi-Fi fingerprint

    Returns:
        [x, y, z] odhadovaná pozice, nebo None pokud nelze spočítat
    """
    try:
        import numpy as np
    except ImportError:
        print("[WiFi] numpy neni nainstalovan")
        return None

    # Najdeme AP které jsou v obou: fingerprint i ap_positions
    common = set(ap_positions.keys()) & set(fingerprint.keys())
    if len(common) < 3:
        print(f"[WiFi] Trilaterace: nedostatek spolecnych AP ({len(common)}/3)")
        return None

    positions = []
    distances = []
    weights = []

    for bssid in common:
        pos = ap_positions[bssid]
        dist = fingerprint[bssid].get("distance_m", 5.0)
        rssi = fingerprint[bssid].get("rssi", -80)

        positions.append(pos)
        distances.append(dist)
        # Váha: silnější signál = vyšší váha (spolehlivější odhad)
        weights.append(max(0.1, 1.0 / max(dist, 0.5)))

    positions = np.array(positions, dtype=np.float64)
    distances = np.array(distances, dtype=np.float64)
    weights = np.array(weights, dtype=np.float64)

    n = len(positions)

    # Weighted Least Squares linearizace trilaterace
    # Rovnice: (x - xi)^2 + (y - yi)^2 + (z - zi)^2 = di^2
    # Linearizujeme odečtením rovnice posledního bodu od ostatních

    ref = positions[-1]
    d_ref = distances[-1]

    A = np.zeros((n - 1, 3))
    b = np.zeros(n - 1)
    W = np.zeros((n - 1, n - 1))

    for i in range(n - 1):
        A[i] = 2 * (positions[i] - ref)
        b[i] = (distances[-1] ** 2 - distances[i] ** 2
                + np.sum(positions[i] ** 2) - np.sum(ref ** 2))
        W[i, i] = weights[i]

    try:
        # Weighted least squares: (A^T W A)^-1 A^T W b
        AtWA = A.T @ W @ A
        AtWb = A.T @ W @ b
        position = np.linalg.solve(AtWA, AtWb)
        print(f"[WiFi] Trilaterace: pozice = [{position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f}]")
        return position.tolist()
    except np.linalg.LinAlgError:
        print("[WiFi] Trilaterace: singularni matice, nelze resit")
        return None


def estimate_position_change(fp1: dict, fp2: dict) -> float:
    """
    Odhadne relativní změnu pozice mezi dvěma Wi-Fi fingerprinty.
    Vrací skóre 0-1, kde 0 = stejné místo, 1 = úplně jiné místo.
    """
    if not fp1 or not fp2:
        return 0.5

    common_bssids = set(fp1.keys()) & set(fp2.keys())
    if not common_bssids:
        return 1.0

    total_diff = 0
    for bssid in common_bssids:
        rssi1 = fp1[bssid]["rssi"]
        rssi2 = fp2[bssid]["rssi"]
        total_diff += abs(rssi1 - rssi2)

    # Normalizace: max realistický rozdíl ~40 dBm na AP
    avg_diff = total_diff / len(common_bssids)
    score = min(avg_diff / 40.0, 1.0)

    # Penalizace za AP které vidí jen jeden fingerprint
    all_bssids = set(fp1.keys()) | set(fp2.keys())
    overlap_ratio = len(common_bssids) / len(all_bssids)
    score = score * 0.7 + (1 - overlap_ratio) * 0.3

    return round(score, 3)


if __name__ == "__main__":
    print("Skenuji Wi-Fi sítě...")
    networks = scan()
    print(f"Nalezeno {len(networks)} sítí:")
    for net in networks:
        dist = estimate_distance(net.rssi)
        print(f"  {net.ssid:30s} | {net.bssid} | {net.rssi:4d} dBm | ~{dist:.1f}m | Ch.{net.channel}")

    fp = wifi_fingerprint(networks)
    print(f"\nFingerprint ({len(fp)} AP):")
    print(json.dumps(fp, indent=2, ensure_ascii=False))
